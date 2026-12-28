// metal/src/engine/cpu_gemm.hpp - one layer's routed experts for a large group of prompt tokens on the CPU (an Intel Mac): Q4_K, Q5_K, Q6_K and
// IQ4_XS experts, AVX2, each layer in its own formats.
// Most tokens are multiplied 8 at a time (their values side by side, the weights broadcast); what is left over one at a time by 8 rows, interleaved
// into L1.  Both give the same bits.  An expert's weights are read from RAM once a group.
#pragma once
#include "strata/kernels/cpu/native_expert.hpp"

#include <atomic>
#include <cstdint>
#include <vector>

namespace strata::metal_engine {

class CpuGemm {
public:
    struct Layer { const uint8_t *gate = nullptr, *up = nullptr, *down = nullptr; const kernels::cpu::NativeFmt* f = nullptr; };
    static bool supported(int gu_type, int d_type, int n_embd, int n_ff);
    void init(const kernels::cpu::NativeFmt& f, int topk, int max_tok);
    int max_tok() const { return M_; }
    // out[t] = sum_k w[t][k] * expert ids[t][k] (x[t]), x and out in 16-bit floats: begin() on one thread, then work(id) on each of nth threads.  ids < 0:
    // left out
    void begin(const Layer& L, int T, const uint16_t* x, const int32_t* ids, const float* w, uint16_t* out, int nth);
    void work(int id);
private:
    struct Unit { int g, lo, hi, cut; };
    void barrier();
    kernels::cpu::NativeFmt f_;
    int N_ = 0, F_ = 0, K_ = 0, M_ = 0, nba_ = 0, nbh_ = 0;
    size_t gs_ = 0, ds_ = 0;
    std::vector<uint8_t> act_, hq_;       // the prepared activations: x of every token, h of every pick
    std::vector<uint8_t> a6_, h6_;        // the same in 16 bits, for the formats that read those
    std::vector<uint8_t> hm_;             // h again, 8 picks of an expert side by side; expert g's from slot sl_[g] on
    std::vector<int> sl_;
    std::vector<float> h_;
    Layer L_;
    int T_ = 0, nth_ = 1;
    const uint16_t* x_ = nullptr;
    const float* w_ = nullptr;
    const int32_t* ids_ = nullptr;
    uint16_t* out_ = nullptr;
    std::vector<int> ent_, start_, exp_;  // the picks by expert: ent_[start_[g] .. start_[g + 1]) = token * K + pick of expert exp_[g]
    std::vector<Unit> un_;
    std::vector<std::atomic<int>> left_;  // ranges of an expert's gate/up still open
    std::atomic<int> qa_{0}, qu_{0}, qd_{0}, bc_{0}, bg_{0};
};

}  // namespace strata::metal_engine
