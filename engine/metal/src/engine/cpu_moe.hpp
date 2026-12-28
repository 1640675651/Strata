// metal/src/engine/cpu_moe.hpp - the routed experts of a window on the CPU, for a Mac whose GPU has its own small memory (an Intel Mac's
// Radeon).  The GPU's part of a layer ends with the routing: the host takes the FFN input, the picked experts and their weights, computes
// sum_k w_k * expert_k(x) straight from the mapped model file, and the GPU adds the shared expert (which it computes meanwhile).
// The split and the order are the PC engine's (CPU pool beside the card); here every expert is a CPU one.
#pragma once
#include "strata/kernels/cpu/native_expert.hpp"

#include <algorithm>
#include <atomic>
#include <functional>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace strata::metal_engine {

// N workers (the caller is one).  They spin between the layers of a window - a wake costs more than the ~2 ms gap - and sleep when no
// window has run for 20 ms.
class SpinPool {
public:
    explicit SpinPool(int n) : n_(std::max(1, n)) {
        for (int i = 1; i < n_; ++i) th_.emplace_back([this, i] { work(i); });
    }
    ~SpinPool() {
        stop_ = true;
        { std::lock_guard<std::mutex> lk(mu_); gen_.fetch_add(1); }
        cv_.notify_all();
        for (auto& t : th_) t.join();
    }
    int size() const { return n_; }
    template <class F> void run(F&& f) {
        fn_ = [](void* u, int i) { (*(std::remove_reference_t<F>*) u)(i); };
        user_ = (void*) &f;
        left_.store(n_ - 1, std::memory_order_relaxed);
        { std::lock_guard<std::mutex> lk(mu_); gen_.fetch_add(1, std::memory_order_release); }
        if (asleep_.load() > 0) cv_.notify_all();
        f(0);
        while (left_.load(std::memory_order_acquire) > 0) pause();
    }
private:
    static void pause() {
#if defined(__x86_64__)
        __builtin_ia32_pause();
#endif
    }
    void work(int id) {
        uint64_t seen = 0;
        for (;;) {
            auto t0 = std::chrono::steady_clock::now();
            int k = 0;
            while (gen_.load(std::memory_order_acquire) == seen) {
                pause();
                if ((++k & 1023) == 0 && std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(20)) {
                    std::unique_lock<std::mutex> lk(mu_);
                    ++asleep_;
                    cv_.wait(lk, [&] { return gen_.load() != seen; });
                    --asleep_;
                }
            }
            ++seen;
            if (stop_) return;
            fn_(user_, id);
            left_.fetch_sub(1, std::memory_order_release);
        }
    }
    int n_;
    std::vector<std::thread> th_;
    std::atomic<uint64_t> gen_{0};
    std::atomic<int> left_{0}, asleep_{0};
    std::atomic<bool> stop_{false};
    std::mutex mu_;
    std::condition_variable cv_;
    void (*fn_)(void*, int) = nullptr;
    void* user_ = nullptr;
};

class CpuMoe {
public:
    struct Layer { const uint8_t *gate = nullptr, *up = nullptr, *down = nullptr; kernels::cpu::NativeFmt f; size_t gs = 0, ds = 0; };   // gs, ds: bytes of a gate (= an up), a down
    // every layer has formats of its own (add()); the activations' are the same in all
    bool add(int gu_type, int d_type, int n_embd, int n_ff, const uint8_t* gate, const uint8_t* up, const uint8_t* down, std::string& err) {
        Layer L{gate, up, down, {}, 0, 0};
        if (!kernels::cpu::native_fmt(gu_type, d_type, n_embd, n_ff, L.f, err)) return false;
        if (!layers.empty() && (L.f.gu_act != layers[0].f.gu_act || L.f.d_act != layers[0].f.d_act)) { err = "the layers' experts read their input in different formats"; return false; }
        L.gs = L.f.gu_row * (size_t) n_ff;
        L.ds = L.f.d_row * (size_t) n_embd;
        blob_ = std::max(blob_, 2 * L.gs + L.ds);
        layers.push_back(L);
        return true;
    }
    void init(int n_embd, int n_ff, int topk, int max_tok, int threads) {   // after the last add()
        f_ = layers[0].f;
        N_ = n_embd; F_ = n_ff; K_ = topk;
        pool_ = std::make_unique<SpinPool>(threads);
        act_.resize((size_t) max_tok * astride());
        y_.resize((size_t) max_tok * K_ * N_);
        h_.resize((size_t) max_tok * K_ * F_);
        hq_.resize((size_t) max_tok * K_ * hstride());
        gdone_ = std::vector<std::atomic<int>>((size_t) max_tok * K_);
    }
    std::vector<Layer> layers;
    int threads() const { return pool_ ? pool_->size() : 0; }
    size_t blob() const { return blob_; }   // the largest layer's expert
    template <class F> void parallel(F&& f) { pool_->run(f); }
    // out[t] = sum_k w[t][k] * expert ids[t][k] (x[t])
    // halfway: called once, by the thread that takes the middle range of gate and up
    // held: the layer's slot table (expert_slots.hpp) or null; a pick with a slot is the GPU's and left out of the sum
    void run(int l, int T, const float* x, const int32_t* ids, const float* w, float* out, const int32_t* held = nullptr, const std::function<void()>* halfway = nullptr) {
        struct Ent { int e, i; };   // expert, entry (token * K + pick)
        Ent ents[64 * 16];
        int n = 0;
        for (int i = 0; i < T * K_; ++i) if (held == nullptr || held[ids[i]] < 0) ents[n++] = {ids[i], i};
        std::stable_sort(ents, ents + n, [](const Ent& a, const Ent& b) { return a.e < b.e; });
        int g0[64 * 16 + 1], ng = 0;
        for (int i = 0; i < n; ++i) if (i == 0 || ents[i].e != ents[i - 1].e) g0[ng++] = i;
        g0[ng] = n;
        const Layer& L = layers[(size_t) l];
        // Few experts (the GPU holds the others): each is cut into row ranges, so that no thread is left without work.  The rows' bits do
        // not depend on the cut.
        const int nth = pool_->size(), cut = ng == 0 || ng >= 4 * nth ? 1 : std::min(8, (3 * nth + ng - 1) / ng), units = ng * cut;
        const auto lo = [cut](int rows, int c) { return (int) ((long) rows * c / cut) / 32 * 32; };
        std::atomic<int> nq{0}, nx{0}, ny{0}, qdone{0}, ydone{0};
        for (int g = 0; g < ng; ++g) gdone_[(size_t) g].store(0, std::memory_order_relaxed);
        pool_->run([&](int id) {
            for (int t; (t = nq++) < T;) { kernels::cpu::native_quant_act(f_, x + (size_t) t * N_, act_.data() + (size_t) t * astride()); qdone.fetch_add(1, std::memory_order_release); }
            while (qdone.load(std::memory_order_acquire) < T) {}
            const auto expert = [&](int g, kernels::cpu::NativeFmt& f) {
                const int e = ents[g0[g]].e;
                const uint8_t* blob = L.gate + (size_t) e * L.gs;
                f = L.f;     // the file keeps gate, up and down apart: the offsets from this expert's gate
                f.up_off = (size_t) (L.up + (size_t) e * L.gs - blob);
                f.down_off = (size_t) (L.down + (size_t) e * L.ds - blob);
                return blob;
            };
            kernels::cpu::NativeFmt f;
            for (int i; (i = nx++) < units;) {
                if (i == units / 2 && halfway != nullptr) (*halfway)();   // a third of the work is done: the bytes of gate and up are 2/3
                const int g = i / cut, c = i % cut, a = g0[g], nt = g0[g + 1] - a;
                const uint8_t* blob = expert(g, f);
                const void* ap[64];
                float* hf[64];
                for (int k = 0; k < nt; ++k) {
                    ap[k] = act_.data() + (size_t) (ents[a + k].i / K_) * astride();
                    hf[k] = h_.data() + (size_t) (a + k) * F_;
                }
                kernels::cpu::native_gu_rows_invariant(f, blob, ap, nt, hf, lo(F_, c), c + 1 == cut ? F_ : lo(F_, c + 1));
                if (gdone_[(size_t) g].fetch_add(1, std::memory_order_acq_rel) + 1 == cut) {   // the expert's last range: its h is whole
                    for (int k = 0; k < nt; ++k) kernels::cpu::native_quant_h(f, hf[k], (void*) (hq_.data() + (size_t) (a + k) * hstride()));
                    gdone_[(size_t) g].store(cut + 1, std::memory_order_release);
                }
            }
            for (int i; (i = ny++) < units;) {
                const int g = i / cut, c = i % cut, a = g0[g], nt = g0[g + 1] - a;
                const uint8_t* blob = expert(g, f);
                const void* hp[64];
                float* yf[64];
                for (int k = 0; k < nt; ++k) {
                    hp[k] = hq_.data() + (size_t) (a + k) * hstride();
                    yf[k] = y_.data() + (size_t) ents[a + k].i * N_;
                }
                while (gdone_[(size_t) g].load(std::memory_order_acquire) <= cut) {}
                kernels::cpu::native_down_rows_invariant(f, blob, hp, nt, yf, lo(N_, c), c + 1 == cut ? N_ : lo(N_, c + 1));
                ydone.fetch_add(1, std::memory_order_release);
            }
            while (ydone.load(std::memory_order_acquire) < units) {}
            // the weighted sums, each thread a slice of the columns, the picks always in their own order: the same bits on every run
            const int c0 = (int) ((long) N_ * id / pool_->size()) / 16 * 16, c1 = id + 1 == pool_->size() ? N_ : (int) ((long) N_ * (id + 1) / pool_->size()) / 16 * 16;
            for (int t = 0; t < T; ++t) {
                float* o = out + (size_t) t * N_;
                std::memset(o + c0, 0, sizeof(float) * (size_t) (c1 - c0));
                for (int k = 0; k < K_; ++k) {
                    if (held != nullptr && held[ids[t * K_ + k]] >= 0) continue;
                    const float wk = w[t * K_ + k];
                    const float* y = y_.data() + (size_t) (t * K_ + k) * N_;
                    for (int c = c0; c < c1; ++c) o[c] += wk * y[c];
                }
            }
        });
    }
    // every page of the experts mapped once, by all threads: a first touch in the decode costs a fault each (18 GB: 4.4 million)
    void touch() {
        std::atomic<size_t> nx{0};
        std::atomic<unsigned> sink{0};
        const size_t parts = layers.size() * 3 * 16;
        pool_->run([&](int) {
            unsigned x = 0;
            for (size_t i; (i = nx++) < parts;) {
                const Layer& L = layers[i / 48];
                const size_t per = (i / 16 % 3 == 2 ? L.ds : L.gs) * 256 / 16;
                const uint8_t* b = (i / 16 % 3 == 0 ? L.gate : i / 16 % 3 == 1 ? L.up : L.down) + (i % 16) * per;
                for (size_t o = 0; o < per; o += 4096) x += *(const volatile uint8_t*) (b + o);
            }
            sink += x;
        });
    }
private:
    size_t astride() const { return (f_.act_bytes + 127) / 64 * 64; }
    size_t hstride() const { return (f_.h_bytes + 127) / 64 * 64; }
    kernels::cpu::NativeFmt f_;
    int N_ = 0, F_ = 0, K_ = 0;
    size_t blob_ = 0;
    std::unique_ptr<SpinPool> pool_;
    std::vector<uint8_t> act_;
    std::vector<float> y_;   // every pick's output
    std::vector<float> h_;   // ... and its hidden row, raw and as the down rows read it
    std::vector<uint8_t> hq_;
    std::vector<std::atomic<int>> gdone_;   // per expert of the window: the gate/up ranges done, cut + 1 = h is ready
};

}  // namespace strata::metal_engine
