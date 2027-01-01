// see cpu_window.hpp
//
// One team of threads (a physical core each) goes through the layers together: a step is cut into pieces that the threads take in turn, and a
// barrier ends it.  Work per token in a prompt, and where its time goes:
//   dense matrices   1.8 G multiplications (4 residual streams mixed twice a layer, the recurrent and attention projections, the shared expert):
//                    cpu_simd.hpp's 16-bit kernel, groups of tokens chosen so that what is read again stays in the caches
//   experts          1.0 G: cpu_gemm.hpp
//   recurrence, attention   the state as matrix products over 16 tokens; attention in chunks of 256 cells, keys and values as they are stored (8 bits)
// A single token is bound by the memory the weights come from (3 GB), so there every matrix is read once, in order, by all threads.
#include "cpu_window.hpp"

#include <cstdio>
#include <cstdlib>

#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
#include "cpu_gemm.hpp"
#include "cpu_moe.hpp"
#include "cpu_simd.hpp"
#include "geo.h"
#include "gguf_lite.h"
#include "ple_conv_kw.h"
#include "ref_quant.h"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/token_mask.hpp"
#include "strata/gpu/runtime.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/cpu/hadamard.hpp"
#include "strata/kernels/rope.hpp"
#include "strata/kernels/rope_scaling.hpp"

#include <sys/mman.h>
#include <sys/sysctl.h>

#include <atomic>
#include <chrono>
#include <map>
#include <vector>

namespace strata::gpu { void* host_view(const void* device_pointer); }

namespace strata::metal_engine {
namespace {
using namespace simd;
namespace geo = strata_metal::geo;
namespace gguf = ::gguf;
using geo::HC; using geo::HCD; using geo::LR; using geo::N; using geo::NEXP; using geo::NFF; using geo::NL; using geo::TOPK;
constexpr int HK = geo::HK, HV = geo::HV, CONV = geo::CONV, ZV = geo::ZV, NGDN = geo::NGDN, NQSA = geo::NQSA, QI = geo::QI;
constexpr int QH = geo::QH, QKV = geo::QKV, QD = geo::QD, IH = geo::IH, ID = geo::ID, BUD = geo::BUD, HPG = QH / QKV, QROT = 64;
constexpr float EPS = 1e-6f;
constexpr int CC = 256;      // cells of an attention chunk
constexpr int TQ = 16;       // tokens of an attention group
constexpr int NH = kernels::NG_HIST;
constexpr int SMALL = 8;     // up to this many tokens: rows straight from the file, no packing
constexpr int WMAX = 64;     // the longest window
static_assert(NR == 16 && GS == geo::SS && HV % HK == 0 && QD == 256);
static_assert((HC * N) % KC == 0 && N % KC == 0);

double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
SIMD_INL size_t kv_row(uint32_t cell, int g) { return (size_t) (cell & ~3u) * QKV + (size_t) g * 4 + (cell & 3u); }

// zeroed memory (4 KB pages: with 2 MB ones nothing ran faster, and macOS took over a minute to find them)
struct Mem {
    void* p = nullptr; size_t n = 0;
    Mem() = default;
    Mem(const Mem&) = delete; Mem& operator=(const Mem&) = delete;
    ~Mem() { if (p) munmap(p, n); }
    void get(size_t bytes) {
        if (p) munmap(p, n);
        n = (bytes + 4095) / 4096 * 4096;
        p = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
        if (p == MAP_FAILED) { std::fprintf(stderr, "strata cpu: no memory for %zu MB\n", n >> 20); std::exit(6); }
    }
};
template <class T> struct Arr {
    Mem m;
    void get(size_t n) { m.get(n * sizeof(T)); }
    T* p() const { return (T*) m.p; }
    operator T*() const { return (T*) m.p; }
};

class Team {
public:
    explicit Team(int n) : n_(n), pool_(n) {}
    int size() const { return n_; }
    template <class F> void run(F&& f) { ctr_ = 0; pool_.run(f); }   // f(thread) on every thread
    void barrier() {
        const unsigned g = gen_.load(std::memory_order_relaxed);
        if (in_.fetch_add(1, std::memory_order_acq_rel) == n_ - 1) {
            in_.store(0, std::memory_order_relaxed); ctr_.store(0, std::memory_order_relaxed);
            gen_.store(g + 1, std::memory_order_release);
        } else while (gen_.load(std::memory_order_acquire) == g) __builtin_ia32_pause();
    }
    template <class F> void each(int n, F&& f) { for (int i; (i = ctr_.fetch_add(1, std::memory_order_relaxed)) < n;) f(i); barrier(); }   // f(0 .. n - 1), shared out
private:
    int n_;
    alignas(64) std::atomic<int> ctr_{0};
    alignas(64) std::atomic<int> in_{0};
    alignas(64) std::atomic<unsigned> gen_{0};
    SpinPool pool_;
};

enum Kind { K_EMBED, K_PLE, K_MIX, K_GDNM, K_GDN, K_QSAM, K_ATT, K_SHARED, K_EXP, K_HEAD, K_N };
const char* const kind_name[K_N] = {"embeddings, table rows", "n-gram block", "stream mixing", "recurrent: matrices", "recurrent: state", "attention: matrices",
                                    "attention: keys, values", "router, shared expert", "experts", "output head"};
struct Prof { double ms[K_N] = {}, mac[K_N] = {}; int64_t tok = 0; double wall = 0; };

struct Hc { Mat dn, inj, up; const float* norm = nullptr; };
struct Gdn { Mat qkv, z, beta, alpha, out; const float *dt = nullptr, *a = nullptr, *gamma = nullptr; std::vector<float> conv; };   // conv[4][channel]
struct Qsa { Mat q, k, v, out, iq, ik; const float *qn = nullptr, *kn = nullptr, *iqn = nullptr, *ikn = nullptr; };
struct Ffn { Mat router, sg, gate, up, down; };
}  // namespace

struct CpuWindow::Impl {
    core::SessionState* ss = nullptr;
    gguf::File f;
    std::unique_ptr<Team> team;
    bool up = false, ple_on = false;
    int64_t cells = 0, n_vocab = 0;
    int TM = 2048, TG = 252, TS = 252;   // tokens of a prompt group; of a recurrent or attention step; of a router and shared-expert step
    int nexp = NEXP;
    std::vector<Hc> hca, hcf; Hc hco;
    std::vector<Gdn> gdn; std::vector<Qsa> qsa; std::vector<Ffn> ffn;
    Mat embd, head, pkey, pval;
    const float *pnk = nullptr, *pnq = nullptr, *pnc = nullptr;
    std::vector<float> pconv;            // [4][channel]
    CpuMoe moe;                          // (the experts' places and formats; its own threads are not used)
    CpuGemm gemm;
    // state
    Arr<float> S, Ssnap;                 // [layer][value head][j][i]
    std::vector<float> ghist, gsnap;     // [layer][3][channel], oldest first
    std::vector<std::unique_ptr<Mem>> kv;
    struct Cache { int8_t *k, *v; uint16_t *ks, *vs, *pooled; float *tail, *dead; };
    std::vector<Cache> kc;
    std::vector<float> phist;            // [9][channel], oldest first
    std::vector<float> cs;               // [position][32][2]
    const int32_t* mrope = nullptr;
    // work
    Arr<float> R, x, bo, inj, A0, A1, A2, acts, lm;
    Arr<int32_t> acti;
    Arr<int16_t> wpk; Arr<float> wrs;
    Arr<uint16_t> hx, hy;
    std::vector<Mem> scr;                // a thread's own
    std::vector<float> rw; std::vector<int32_t> ri;
    std::vector<float> emb;
    std::vector<float> decay, beta;
    // the last window
    int lastT = 0, headT = 0;
    std::vector<int32_t> lastTok;
    std::vector<float> lastNorm, rec;    // rec: what a recurrence took in, for a window that is kept in part
    bool keep_rec = false;
    // sampling
    bool samp_on = false; kernels::SamplerParams sp; const int32_t* hist = nullptr; int hist_len = 0;
    const uint32_t* mask = nullptr; int64_t mask_words = 0; int mask_rows = 0;
    Prof pf[2]; Prof* pr = pf; double tl = 0;

    // thread 0 books the time since the last mark
    void mark(int id, Kind k, double mac = 0) { if (id == 0) { const double t = now_ms(); pr->ms[k] += t - tl; pr->mac[k] += mac; tl = t; } }
    template <class F> void single(int id, F&& fn) { if (id == 0) fn(); team->barrier(); }
    float* fs(int id) const { return (float*) scr[(size_t) id].p; }

    const gguf::Tensor* T(const std::string& n) const { return f.find(n); }
    bool mat(const std::string& n, int K, int M, Mat& m, std::string& err) const {
        const gguf::Tensor* t = T(n);
        if (!t) { err = "cpu window: the model has no " + n; return false; }
        const int64_t k = (int64_t) t->shape[0], r = t->shape.size() > 1 ? (int64_t) t->shape[1] : 1;
        if (k != K || r != M) { err = "cpu window: " + n + " has an unexpected shape"; return false; }
        m = {(const uint8_t*) f.map + t->offset, t->type, K, M, ref::row_bytes(t->type, (uint64_t) K)};
        if (t->type != T_F32 && t->type != T_F16 && t->type != T_BF16 && t->type != T_Q8_0 && (K % 256 != 0)) { err = "cpu window: " + n + "'s type is not supported"; return false; }
        return true;
    }
    bool vec(const std::string& n, int K, const float*& p, std::string& err) const {
        const gguf::Tensor* t = T(n);
        if (!t || t->type != T_F32 || t->bytes != 4 * (size_t) K) { err = "cpu window: " + n + " is missing or not " + std::to_string(K) + " floats"; return false; }
        p = (const float*) ((const uint8_t*) f.map + t->offset);
        return true;
    }
    bool init(const core::ModelGeometry& g, core::SessionState& s, const std::string& shard1, int64_t max_cells, std::string& err);

    // ---------------------------------------------------------------- dense products
    // small T: y[t][0 .. M) = A x[t] for the rows of one piece; qx: the tokens as 16-bit integers (Q8_0 rows), else the floats
    static constexpr int PIECE = 32;
    void rows(const Mat& A, int r0, int r1, int T, const float* xf, size_t xs, const int16_t* qx, const float* qs, size_t qstride, float* y, size_t ys) const {
        if (A.type == T_Q8_0) {
            for (int r = r0; r < r1; ++r) for (int t = 0; t < T; ++t) y[(size_t) t * ys + r] = qs[t] * dot_q8(A.row(r), qx + (size_t) t * qstride, A.K / 32);
        } else if (A.type == T_F32 || A.type == T_F16 || A.type == T_BF16) {
            for (int r = r0; r < r1; ++r) for (int t = 0; t < T; ++t) y[(size_t) t * ys + r] = dot_f(A.row(r), A.type, xf + (size_t) t * xs, A.K);
        } else {
            alignas(32) float w[HCD];
            for (int r = r0; r < r1; ++r) { ref::dequant(A.type, A.row(r), w, (uint64_t) A.K); for (int t = 0; t < T; ++t) y[(size_t) t * ys + r] = dot_f((const uint8_t*) w, T_F32, xf + (size_t) t * xs, A.K); }
        }
    }
    struct Job { const Mat* A; float* y; size_t ys; };
    // y = A x for a few matrices that read the same x[T][xs]; large T: in panels of 16 rows, the tokens packed once
    void dense(const Job* j, int nj, int T, const float* xf, size_t xs) {
        const int K = j[0].A->K;
        int P = 0;
        if (T <= SMALL) {
            int16_t* q = (int16_t*) acti.p(); float* qs = acts;
            team->each(T, [&](int t) { qs[t] = vec16(xf + (size_t) t * xs, K, q + (size_t) t * HCD); });
            for (int i = 0; i < nj; ++i) P += (j[i].A->M + PIECE - 1) / PIECE;
            team->each(P, [&](int p) {
                int i = 0;
                for (int n; p >= (n = (j[i].A->M + PIECE - 1) / PIECE); p -= n) ++i;
                rows(*j[i].A, p * PIECE, std::min(j[i].A->M, (p + 1) * PIECE), T, xf, xs, q, qs, HCD, j[i].y, j[i].ys);
            });
            return;
        }
        const Act a{acti, acts, T, K};
        team->each(a.tiles(), [&](int i) { a.tile(i, xf, xs); });
        const int PR = 16 * PG;
        for (int i = 0; i < nj; ++i) P += (j[i].A->M + PR - 1) / PR;
        team->each(P, [&](int p) {
            int i = 0;
            for (int n; p >= (n = (j[i].A->M + PR - 1) / PR); p -= n) ++i;
            panels_to(*j[i].A, p * PR, a, j[i].y, j[i].ys);
        });
    }
    static constexpr int PG = 2, TB = 24;   // panels of a piece; tokens that go through the stream mixing together
    // rows r0 .. r0 + 16 PG of A times the packed tokens, into y
    void panels_to(const Mat& A, int r0, const Act& a, float* y, size_t ys) const {
        alignas(64) int16_t w[16 * KC];
        float* buf = fs(thread_slot());
        const int n = std::min(16 * PG, A.M - r0), np = (n + 15) / 16;
        panel_gemm(A, r0, np, a, buf, 16 * (size_t) np, w);
        for (int t = 0; t < a.T; ++t) std::memcpy(y + (size_t) t * ys + r0, buf + (size_t) t * 16 * np, 4 * (size_t) n);
    }

    // ---------------------------------------------------------------- the residual streams
    // R += g(inj) * bo (when pend); x[t] = the streams mixed for the next block; inj = its weights
    void mix(int id, const Hc& h, int T, bool pend, float* out, bool want_inj) {
        const int NI = want_inj ? HC : 0;
        const double mac = (double) T * HCD * (2.0 * LR + NI);
        if (T <= SMALL) {
            float* xn = A0; float* lo = A1; float* g = A2;
            team->each(T * HC, [&](int i) {
                const int t = i / HC, c = i % HC;
                float* r = R + (size_t) t * HCD + (size_t) c * N;
                norm_stream(r, pend ? bo + (size_t) t * N : nullptr, inj[t * HC + c], h.norm + c * N, xn + (size_t) t * HCD + (size_t) c * N);
            });
            Job j[2] = {{&h.dn, lo, (size_t) LR + 16}, {&h.inj, inj, (size_t) HC}};
            dense(j, want_inj ? 2 : 1, T, xn, HCD);
            single(id, [&] {
                for (int t = 0; t < T; ++t) {
                    float* l = lo + (size_t) t * (LR + 16);
                    for (int i = 0; i < LR; i += 8) _mm256_storeu_ps(l + i, vsilu(_mm256_mul_ps(_mm256_loadu_ps(l + i), _mm256_set1_ps(1.0f / HC))));
                    if (want_inj) for (int c = 0; c < HC; ++c) inj[t * HC + c] *= 1.0f / HC;
                }
            });
            Job ju{&h.up, g, (size_t) HCD};
            dense(&ju, 1, T, lo, (size_t) LR + 16);
            team->each(T * 8, [&](int i) {
                const int t = i / 8, d0 = i % 8 * (N / 8);
                mix_cols(xn + (size_t) t * HCD, g + (size_t) t * HCD, d0, d0 + N / 8, out + (size_t) t * N);
            });
            mark(id, K_MIX, mac);
            return;
        }
        // the weights packed once for all tokens (they fit the last-level cache); then 24 tokens at a time go through the whole step
        constexpr int nbk = HCD / KC, PD = LR / 16, PU = HCD / 16, TBX = TB, DR = 64;
        static_assert(LR % 16 == 0 && LR <= KC);
        int16_t* wd = wpk; int16_t* wu = wd + (size_t) (PD + 1) * HCD * 16; float* rd = wrs; float* ru = rd + (PD + 1) * nbk * 16;
        team->each((PD + 1) * nbk, [&](int i) { const int p = i / nbk, b = i % nbk; if (p < PD) pack_panel(h.dn, 16 * p, b * KC, KC, wd + (size_t) i * KC * 16, rd + i * 16); else if (want_inj) pack_panel(h.inj, 0, b * KC, KC, wd + (size_t) i * KC * 16, rd + i * 16); });
        team->each(PU / 4, [&](int q) { for (int p = 4 * q; p < 4 * q + 4; ++p) pack_panel(h.up, 16 * p, 0, LR, wu + (size_t) p * LR * 16, ru + p * 16); });
        const int np = PD + (want_inj ? 1 : 0);
        team->each((T + TB - 1) / TB, [&](int q) {
            const int t0 = q * TB, nt = std::min(TB, T - t0), nti = (nt + MR - 1) / MR;
            alignas(64) int32_t a[TBX / MR][KC / 2 * AS];
            alignas(64) float ts[TBX / MR][AS], lo[TBX][LR + 16], sc[TBX][HC], xb[MR][KC], g[HC][TBX][DR];
            std::memset(lo, 0, sizeof lo);
            for (int t = 0; t < nt; ++t)
                for (int c = 0; c < HC; ++c) {
                    float* r = R + (size_t) (t0 + t) * HCD + (size_t) c * N;
                    const float s = pend ? add_ssq(r, bo + (size_t) (t0 + t) * N, inj[(t0 + t) * HC + c]) : ssq(r, N);
                    sc[t][c] = 1.0f / std::sqrt(s / (float) N + EPS);
                }
            const float* xr[MR];
            for (int m = 0; m < MR; ++m) xr[m] = xb[m];
            for (int b = 0; b < nbk; ++b) {
                const int c = b * KC / N;
                for (int i = 0; i < nti; ++i) {
                    const int M = std::min(MR, nt - i * MR);
                    for (int m = 0; m < M; ++m) {
                        const float* r = R + (size_t) (t0 + i * MR + m) * HCD + (size_t) b * KC; const float* w = h.norm + b * KC;
                        const __m256 s = _mm256_set1_ps(sc[i * MR + m][c]);
                        for (int k = 0; k < KC; k += 8) _mm256_store_ps(xb[m] + k, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(r + k), s), _mm256_loadu_ps(w + k)));
                    }
                    pack_act(xr, M, KC, 2047, a[i], ts[i]);
                }
                for (int p = 0; p < np; ++p) {
                    const int16_t* w = wd + (size_t) (p * nbk + b) * KC * 16;
                    for (int i = 0; i < nti; ++i) ahead((p + 1 < np ? wd + (size_t) ((p + 1) * nbk + b) * KC * 16 : wd + (size_t) (b + 1) * KC * 16), 32 * KC, i, nti), kern(std::min(MR, nt - i * MR), w, a[i], KC / 2, rd + (p * nbk + b) * 16, ts[i], lo[i * MR] + p * 16, LR + 16);
                }
            }
            for (int t = 0; t < nt; ++t) {
                for (int i = 0; i < LR; i += 8) _mm256_store_ps(lo[t] + i, vsilu(_mm256_mul_ps(_mm256_load_ps(lo[t] + i), _mm256_set1_ps(1.0f / HC))));
                if (want_inj) for (int c = 0; c < HC; ++c) inj[(t0 + t) * HC + c] = lo[t][LR + c] * (1.0f / HC);
            }
            for (int i = 0; i < nti; ++i) {
                const float* lr[MR];
                const int M = std::min(MR, nt - i * MR);
                for (int m = 0; m < M; ++m) lr[m] = lo[i * MR + m];
                pack_act(lr, M, LR, 2047, a[i], ts[i]);
            }
            for (int d = 0; d < N; d += DR) {
                for (int c = 0; c < HC; ++c) for (int t = 0; t < nt; ++t) std::memset(g[c][t], 0, 4 * DR);
                for (int c = 0; c < HC; ++c)
                    for (int e = 0; e < DR; e += 16) {
                        const int p = (c * N + d + e) / 16;
                        for (int i = 0; i < nti; ++i) kern(std::min(MR, nt - i * MR), wu + (size_t) p * LR * 16, a[i], LR / 2, ru + p * 16, ts[i], g[c][i * MR] + e, DR);
                    }
                for (int t = 0; t < nt; ++t) {   // (the streams come from the last-level cache or RAM, a few lines of each: fetched a little ahead)
                    const float* rt = R + (size_t) (t0 + t) * HCD + d;
                    for (int c = 0; c < HC; ++c) for (int e = 0; e < DR; e += 16) _mm_prefetch((const char*) (rt + 2 * (size_t) HCD + c * N + e), _MM_HINT_T0);
                    __m256 sc4[HC]; for (int c = 0; c < HC; ++c) sc4[c] = _mm256_set1_ps(sc[t][c] * (1.0f / HC));
                    for (int e = 0; e < DR; e += 8) {
                        __m256 y = _mm256_setzero_ps();
                        for (int c = 0; c < HC; ++c) y = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(rt + c * N + e), sc4[c]), _mm256_loadu_ps(h.norm + c * N + d + e)), vsigmoid(_mm256_load_ps(g[c][t] + e)), y);
                        _mm256_storeu_ps(out + (size_t) (t0 + t) * N + d + e, y);
                    }
                }
            }
        });
        mark(id, K_MIX, mac);
    }
    // part i of n of the next weights, from the last-level cache
    SIMD_INL void ahead(const int16_t* w, size_t bytes, int i, int n) { for (size_t a = bytes / 64 * (size_t) i / (size_t) n; a < bytes / 64 * (size_t) (i + 1) / (size_t) n; ++a) _mm_prefetch((const char*) w + 64 * a, _MM_HINT_T1); }
    static float add_ssq(float* r, const float* b, float in) {   // r += b * 2 sigmoid(in); the sum of squares
        const __m256 g = _mm256_set1_ps(2.0f / (1.0f + std::exp(-in)));
        __m256 a = _mm256_setzero_ps(), c = a, d = a, e = a;
        for (int i = 0; i < N; i += 32) {
            const __m256 p = _mm256_fmadd_ps(_mm256_loadu_ps(b + i), g, _mm256_loadu_ps(r + i)), q = _mm256_fmadd_ps(_mm256_loadu_ps(b + i + 8), g, _mm256_loadu_ps(r + i + 8));
            const __m256 u = _mm256_fmadd_ps(_mm256_loadu_ps(b + i + 16), g, _mm256_loadu_ps(r + i + 16)), v = _mm256_fmadd_ps(_mm256_loadu_ps(b + i + 24), g, _mm256_loadu_ps(r + i + 24));
            _mm256_storeu_ps(r + i, p); _mm256_storeu_ps(r + i + 8, q); _mm256_storeu_ps(r + i + 16, u); _mm256_storeu_ps(r + i + 24, v);
            a = _mm256_fmadd_ps(p, p, a); c = _mm256_fmadd_ps(q, q, c); d = _mm256_fmadd_ps(u, u, d); e = _mm256_fmadd_ps(v, v, e);
        }
        return hsum(_mm256_add_ps(_mm256_add_ps(a, c), _mm256_add_ps(d, e)));
    }
    static void norm_stream(float* r, const float* b, float in, const float* w, float* xn) {
        const __m256 s = _mm256_set1_ps(1.0f / std::sqrt((b ? add_ssq(r, b, in) : ssq(r, N)) / (float) N + EPS));
        for (int i = 0; i < N; i += 8) _mm256_storeu_ps(xn + i, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(r + i), s), _mm256_loadu_ps(w + i)));
    }
    static void mix_cols(const float* xn, const float* g, int d0, int d1, float* out) {
        for (int d = d0; d < d1; d += 8) {
            __m256 y = _mm256_setzero_ps();
            for (int c = 0; c < HC; ++c) y = _mm256_fmadd_ps(_mm256_loadu_ps(xn + c * N + d), vsigmoid(_mm256_loadu_ps(g + c * N + d)), y);
            _mm256_storeu_ps(out + d, _mm256_mul_ps(y, _mm256_set1_ps(1.0f / HC)));
        }
    }
    void flush_R(int T) {   // the pending write on its own (before the n-gram block)
        team->each(T * HC, [&](int i) { const int t = i / HC, c = i % HC; add_ssq(R + (size_t) t * HCD + (size_t) c * N, bo + (size_t) t * N, inj[t * HC + c]); });
    }

    // ---------------------------------------------------------------- the recurrent layers
    // what[t][0 .. 128) = silu(conv) of channels ch ..: in[t + 3][128] with the history first
    static void conv_silu(const float* in, size_t is, int T, const std::vector<float>& w, int ch, float* o, size_t os) {
        const float *w0 = w.data() + ch, *w1 = w0 + CONV, *w2 = w1 + CONV, *w3 = w2 + CONV;
        for (int t = T; t-- > 0;) {   // (downwards: o may be in's own fourth row on)
            const float *a = in + (size_t) t * is, *b = a + is, *c = b + is, *d = c + is; float* y = o + (size_t) t * os;
            for (int i = 0; i < GS; i += 8) {
                __m256 s = _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(w0 + i));
                s = _mm256_fmadd_ps(_mm256_loadu_ps(b + i), _mm256_loadu_ps(w1 + i), s);
                s = _mm256_fmadd_ps(_mm256_loadu_ps(c + i), _mm256_loadu_ps(w2 + i), s);
                s = _mm256_fmadd_ps(_mm256_loadu_ps(d + i), _mm256_loadu_ps(w3 + i), s);
                _mm256_storeu_ps(y + i, vsilu(s));
            }
        }
    }
    static void l2(float* v) {
        const float s = 1.0f / std::sqrt(ssq(v, GS) / (float) GS + EPS / (float) GS) * (1.0f / std::sqrt((float) GS));
        for (int i = 0; i < GS; i += 8) _mm256_storeu_ps(v + i, _mm256_mul_ps(_mm256_loadu_ps(v + i), _mm256_set1_ps(s)));
    }
    static void gate_out(const float* o, const float* gamma, const float* z, float* y) {
        const __m256 s = _mm256_set1_ps(1.0f / std::sqrt(ssq(o, GS) / (float) GS + EPS));
        for (int i = 0; i < GS; i += 8) _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_mul_ps(_mm256_mul_ps(s, _mm256_loadu_ps(o + i)), _mm256_loadu_ps(gamma + i)), vsigmoid(_mm256_loadu_ps(z + i))));
    }
    void decays(const Gdn& L, int h, int T, const float* al, const float* be) {   // al, be [T][HV] -> decay, beta [h][T]
        for (int t = 0; t < T; ++t) {
                const float v = al[t * HV + h] + L.dt[h], sp1 = v > 20.0f ? v : std::log1p(std::exp(v));
                decay[(size_t) h * TM + t] = std::exp(sp1 * L.a[h]);
                beta[(size_t) h * TM + t] = 1.0f / (1.0f + std::exp(-be[t * HV + h]));
        }
    }
    // the recurrence of a window kept in part, once more for its first n tokens
    void gdn_again(int g, int n) {
        float* in = rec.data() + (size_t) g * (WMAX + 3) * (CONV + 2 * HV);
        team->each(HV, [&](int h) { gdn_small(g, h, n, in, CONV, in + (size_t) (WMAX + 3) * CONV, nullptr, nullptr); });
        team->each(1, [&](int) { std::memcpy(ghist.data() + (size_t) g * 3 * CONV, in + (size_t) n * CONV, 4 * 3 * (size_t) CONV); });
    }
    // one value head over T tokens: in[3 + T][channel]; db[T][2 HV]: decay, beta
    void gdn_small(int g, int h, int T, const float* in, size_t is, const float* db, const float* z, float* y) {
        const Gdn& L = gdn[(size_t) g];
        const int hk = h % HK;
        alignas(32) float q[GS], k[GS], v[GS], o[GS];
        float* M = S + ((size_t) g * HV + h) * GS * GS;
        for (int t = 0; t < T; ++t) {
            conv_silu(in + (size_t) t * is + hk * GS, is, 1, L.conv, hk * GS, q, GS); l2(q);
            conv_silu(in + (size_t) t * is + (HK + hk) * GS, is, 1, L.conv, (HK + hk) * GS, k, GS); l2(k);
            conv_silu(in + (size_t) t * is + (2 * HK + h) * GS, is, 1, L.conv, (2 * HK + h) * GS, v, GS);
            gdn_head1(M, db[t * 2 * HV + h], db[t * 2 * HV + HV + h], q, k, v, o);
            if (y) gate_out(o, L.gamma, z + (size_t) t * ZV + h * GS, y + (size_t) t * ZV + h * GS);
        }
    }
    void gdn_layer(int id, int g, int T, const float* in, float* out) {
        const Gdn& L = gdn[(size_t) g];
        float* H = ghist.data() + (size_t) g * 3 * CONV;
        const double mac = (double) N * (CONV + ZV + 2 * HV) + (double) ZV * N, mst = 3.0 * HV * GS * GS;
        if (T <= SMALL) {
            float* qk = A0; float* zz = A1; float* yy = A2; float* ba = zz + (size_t) SMALL * ZV; float* db = ba + 2 * SMALL * HV;
            Job j[4] = {{&L.beta, ba, 2 * (size_t) HV}, {&L.alpha, ba + HV, 2 * (size_t) HV}, {&L.qkv, qk + 3 * (size_t) CONV, (size_t) CONV}, {&L.z, zz, (size_t) ZV}};
            dense(j, 4, T, in, N);
            mark(id, K_GDNM, (double) T * (mac - (double) ZV * N));
            single(id, [&] {
                std::memcpy(qk, H, 4 * 3 * (size_t) CONV);
                for (int t = 0; t < T; ++t)
                    for (int h = 0; h < HV; ++h) {
                        const float v = ba[t * 2 * HV + HV + h] + L.dt[h], sp1 = v > 20.0f ? v : std::log1p(std::exp(v));
                        db[t * 2 * HV + h] = std::exp(sp1 * L.a[h]); db[t * 2 * HV + HV + h] = 1.0f / (1.0f + std::exp(-ba[t * 2 * HV + h]));
                    }
                if (keep_rec) { float* r = rec.data() + (size_t) g * (WMAX + 3) * (CONV + 2 * HV); std::memcpy(r, qk, 4 * (size_t) (T + 3) * CONV); std::memcpy(r + (size_t) (WMAX + 3) * CONV, db, 4 * (size_t) T * 2 * HV); }
            });
            team->each(HV, [&](int h) { gdn_small(g, h, T, qk, CONV, db, zz, yy); });
            single(id, [&] { std::memcpy(H, qk + (size_t) T * CONV, 4 * 3 * (size_t) CONV); });
            mark(id, K_GDN, (double) T * mst);
            Job o{&L.out, out, (size_t) N};
            dense(&o, 1, T, yy, ZV);
            mark(id, K_GDNM, (double) T * ZV * N);
            return;
        }
        constexpr int RPK = HV / HK;   // a unit: one key head and its value heads
        float* ba = A1; float* Y = A0;
        for (int t0 = 0; t0 < T; t0 += TG) {
            const int nt = std::min(TG, T - t0);
            const Act a{acti, acts, nt, N};
            team->each(a.tiles(), [&](int i) { a.tile(i, in + (size_t) t0 * N, N); });
            constexpr int PB = HV / 16, CUT = 4;   // 2 x 2 panels, the tokens in quarters
            team->each(2 * PB * CUT, [&](int q) {
                const int p = q / CUT, c = q % CUT, i0 = a.tiles() * c / CUT, i1 = a.tiles() * (c + 1) / CUT;
                if (i0 == i1) return;
                alignas(64) int16_t w[16 * KC];
                panel_gemm(p < PB ? L.beta : L.alpha, p % PB * 16, 1, a, i0, i1, ba + (p < PB ? 0 : (size_t) TG * HV) + (size_t) (i0 * MR) * HV + p % PB * 16, HV, w);
            });
            mark(id, K_GDNM, (double) nt * N * 2 * HV);
            team->each(HK, [&](int hk) {
                // arrays of [3 + token][128]: q, k, v.., z..; the convolution in place, from the last token down
                const size_t AR = (size_t) (TG + 3) * GS + 16;
                float* X = fs(thread_slot()); float* O = X + (2 + 2 * RPK) * AR; float* tmp = O + (size_t) TG * GS;
                const auto arr = [&](int s) { return X + (size_t) s * AR; };
                for (int s = 0; s < 2 + 2 * RPK; ++s) {
                    const int ch0 = s == 0 ? hk * GS : s == 1 ? (HK + hk) * GS : s < 2 + RPK ? (2 * HK + hk + (s - 2) * HK) * GS : (hk + (s - 2 - RPK) * HK) * GS;
                    const bool conv = s < 2 + RPK;
                    float* x = arr(s);
                    alignas(64) int16_t w[16 * KC];
                    for (int p = 0; p < GS / 16; p += PG) panel_gemm(conv ? L.qkv : L.z, ch0 + 16 * p, std::min(PG, GS / 16 - p), a, x + 3 * GS + 16 * p, GS, w);
                    if (!conv) continue;
                    for (int k = 0; k < 3; ++k) std::memcpy(x + k * GS, H + (size_t) k * CONV + ch0, 4 * GS);
                    if (keep_rec) for (int t = 0; t < nt + 3; ++t) std::memcpy(rec.data() + (size_t) g * (WMAX + 3) * (CONV + 2 * HV) + (size_t) t * CONV + ch0, x + (size_t) t * GS, 4 * GS);
                    for (int k = 0; k < 3; ++k) std::memcpy(H + (size_t) k * CONV + ch0, x + (size_t) (nt + k) * GS, 4 * GS);
                    conv_silu(x, GS, nt, L.conv, ch0, x + 3 * GS, GS);
                    if (s < 2) for (int t = 0; t < nt; ++t) l2(x + (size_t) (3 + t) * GS);
                }
                for (int r = 0; r < RPK; ++r) {
                    const int h = hk + r * HK;
                    decays(L, h, nt, ba + (size_t) TG * HV, ba);
                    if (keep_rec) for (int t = 0; t < nt; ++t) { float* d = rec.data() + (size_t) g * (WMAX + 3) * (CONV + 2 * HV) + (size_t) (WMAX + 3) * CONV + t * 2 * HV; d[h] = decay[(size_t) h * TM + t]; d[HV + h] = beta[(size_t) h * TM + t]; }
                    gdn_head(nt, S + ((size_t) g * HV + h) * GS * GS, decay.data() + (size_t) h * TM, beta.data() + (size_t) h * TM, arr(0) + 3 * GS, arr(1) + 3 * GS, arr(2 + r) + 3 * GS, GS, O, GS, tmp);
                    for (int t = 0; t < nt; ++t) gate_out(O + (size_t) t * GS, L.gamma, arr(2 + RPK + r) + (size_t) (t + 3) * GS, Y + (size_t) t * ZV + h * GS);
                }
            });
            mark(id, K_GDN, (double) nt * (mst + (double) N * (CONV + ZV)));   // (with its projections: they run in one piece)
            Job o{&L.out, out + (size_t) t0 * N, (size_t) N};
            dense(&o, 1, nt, Y, ZV);
            mark(id, K_GDNM, (double) nt * ZV * N);
        }
    }
    static int& thread_slot() { static thread_local int s = 0; return s; }

    // ---------------------------------------------------------------- attention
    void norm_rope(const float* in, int w, const float* g, int64_t pos, float* o) const {   // pos < 0: no rotation
        const __m256 s = _mm256_set1_ps(1.0f / std::sqrt(ssq(in, w) / (float) w + EPS));
        for (int i = 0; i < w; i += 8) _mm256_storeu_ps(o + i, _mm256_mul_ps(_mm256_mul_ps(s, _mm256_loadu_ps(in + i)), _mm256_loadu_ps(g + i)));
        if (pos < 0) return;
        for (int i = 0; i < 32; ++i) {
            const int64_t pp = mrope ? (int64_t) mrope[pos * 3 + i % 3] : pos;
            const float c = cs[(size_t) (pp * 32 + i) * 2], n = cs[(size_t) (pp * 32 + i) * 2 + 1], a = o[i], b = o[i + 32];
            o[i] = a * c - b * n; o[i + 32] = a * n + b * c;
        }
    }
    static void store8(const float* v, int8_t* q, uint16_t* sc) {   // 256 values, a scale per 64
        for (int g = 0; g < 4; ++g, v += 64, q += 64) {
            const uint16_t h = _cvtss_sh(vmaxabs(v, 64) / 127.0f, 0);
            sc[g] = h;
            const float sf = half1(h);
            if (!(sf > 0.0f)) { std::memset(q, 0, 64); continue; }
            const __m256 d = _mm256_set1_ps(sf);
            const __m256i lo = _mm256_set1_epi32(-127), hi = _mm256_set1_epi32(127);
            for (int i = 0; i < 64; i += 32) {
                __m256i r[4];
                for (int k = 0; k < 4; ++k) r[k] = _mm256_max_epi32(lo, _mm256_min_epi32(hi, _mm256_cvtps_epi32(_mm256_div_ps(_mm256_loadu_ps(v + i + 8 * k), d))));
                const __m256i p = _mm256_packs_epi16(_mm256_packs_epi32(r[0], r[1]), _mm256_packs_epi32(r[2], r[3]));
                _mm256_storeu_si256((__m256i*) (q + i), _mm256_permutevar8x32_epi32(p, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7)));
            }
        }
    }
    // the cells a token reads: whole blocks of 4 with a mask of their cells
    struct Sel { std::vector<uint32_t> b; std::vector<uint8_t> m; };
    std::vector<Sel> sel;
    // nq queries (tiles: qa, qt) of kv head g over nc <= 256 cells; bias[q / HPG][256] or null; M, L, acc[nq][256] go on
    void chunk(const Cache& c, int g, const int32_t* qa, const float* qt, int nq, const uint32_t* id, int nc, const float* bias, float* M, float* L, float* acc, float* tmp) const {
        const int P = (nc + 15) / 16, nti = (nq + MR - 1) / MR, nc2 = (nc + 1) / 2 * 2;
        float* Sc = tmp; float* Pr = Sc + (size_t) nq * CC; int32_t* pa = (int32_t*) (Pr + 4 * (size_t) MR * CC);
        int16_t* w = (int16_t*) (pa + 4 * (size_t) (CC / 2) * AS);
        for (int q = 0; q < nq; ++q) std::memset(Sc + (size_t) q * CC, 0, 4 * (size_t) P * 16);
        static const int8_t none[QD] = {};
        for (int p = 0; p < P; ++p) {
            alignas(32) float ks[4][16];
            const int8_t* r[16];
            for (int i = 0; i < 16; ++i) {
                const int k = p * 16 + i;
                if (k < nc) { const size_t row = kv_row(id[k], g); r[i] = c.k + row * QD; for (int s = 0; s < 4; ++s) ks[s][i] = half1(c.ks[row * 4 + s]) * 0.0625f; }
                else { r[i] = none; for (int s = 0; s < 4; ++s) ks[s][i] = 0.0f; }
            }
            for (int h = 0; h < 2; ++h)
                for (int i = 0; i < QD; i += 16) {
                    __m256i x8[8];
                    for (int k = 0; k < 8; ++k) x8[k] = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*) (r[8 * h + k] + i)));
                    tr8(x8);
                    for (int k = 0; k < 8; ++k) _mm256_store_si256((__m256i*) (w + (i / 2 + k) * 32 + 16 * h), x8[k]);
                }
            for (int i = 0; i < nti; ++i)
                for (int s = 0; s < 4; ++s)
                    kern(std::min(MR, nq - i * MR), w + s * 32 * 32, qa + (size_t) i * (QD / 2) * AS + s * 32 * AS, 32, ks[s], qt + i * AS, Sc + (size_t) i * MR * CC + p * 16, CC);
        }
        for (int q = 0; q < nq; ++q) {   // the running maximum, the exponentials, their sum
            float* s = Sc + (size_t) q * CC; const float* bq = bias ? bias + (size_t) (q / HPG) * CC : nullptr;
            for (int k = nc; k < P * 16; ++k) s[k] = -1e30f;
            __m256 m = _mm256_set1_ps(-1e30f);
            for (int k = 0; k < P * 16; k += 8) { __m256 v = _mm256_loadu_ps(s + k); if (bq) { v = _mm256_add_ps(v, _mm256_loadu_ps(bq + k)); _mm256_storeu_ps(s + k, v); } m = _mm256_max_ps(m, v); }
            const float mx = hmax(m);
            if (mx < -1e29f) { std::memset(s, 0, 4 * (size_t) P * 16); continue; }
            if (mx > M[q]) {
                const float fl = M[q] < -1e29f ? 0.0f : std::exp(M[q] - mx);
                M[q] = mx; L[q] *= fl;
                float* a = acc + (size_t) q * QD;
                for (int k = 0; k < QD; k += 8) _mm256_storeu_ps(a + k, _mm256_mul_ps(_mm256_loadu_ps(a + k), _mm256_set1_ps(fl)));
            }
            __m256 l = _mm256_setzero_ps();
            for (int k = 0; k < P * 16; k += 8) { const __m256 e = vexp(_mm256_sub_ps(_mm256_loadu_ps(s + k), _mm256_set1_ps(M[q]))); l = _mm256_add_ps(l, e); _mm256_storeu_ps(s + k, e); }
            L[q] += hsum(l);
        }
        // acc += p v: the values' 64 dimensions of one scale at a time, the scale taken into p
        alignas(32) float vs[4][CC];
        for (int k = 0; k < P * 16; ++k) { const uint16_t* h = k < nc ? c.vs + kv_row(id[k], g) * 4 : nullptr; for (int s = 0; s < 4; ++s) vs[s][k] = h ? half1(h[s]) : 0.0f; }
        const __m256 one = _mm256_set1_ps(1.0f);
        alignas(32) float ones[16]; for (int k = 0; k < 16; k += 8) _mm256_store_ps(ones + k, one);
        const auto vrow = [&](int k) { return k < nc ? c.v + kv_row(id[k], g) * QD : none; };
        int16_t* wv = w;   // [dimension panel][pair of cells][16][2]
        for (int k = 0; k < nc2; k += 2) {
            const int8_t *a = vrow(k), *b = vrow(k + 1);
            for (int d = 0; d < QD; d += 16) {
                const __m256i u = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*) (a + d))), v = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*) (b + d)));
                const __m256i lo = _mm256_unpacklo_epi16(u, v), hi = _mm256_unpackhi_epi16(u, v);
                int16_t* o = wv + (size_t) d * CC + k * 16;
                _mm256_store_si256((__m256i*) o, _mm256_permute2x128_si256(lo, hi, 0x20)); _mm256_store_si256((__m256i*) (o + 16), _mm256_permute2x128_si256(lo, hi, 0x31));
            }
        }
        const int kq = P * 16;
        for (int k = nc2; k < kq; ++k) if (k % 2 == 0) for (int d = 0; d < QD; d += 16) std::memset(wv + (size_t) d * CC + k * 16, 0, 64);
        for (int i = 0; i < nti; ++i) {
            const int m = std::min(MR, nq - i * MR);
            alignas(32) float ts[4][8];
            for (int s = 0; s < 4; ++s) {
                const float* r[MR];
                for (int q = 0; q < m; ++q) { float* o = Pr + (size_t) q * CC; const float* e = Sc + (size_t) (i * MR + q) * CC; for (int k = 0; k < kq; k += 8) _mm256_store_ps(o + k, _mm256_mul_ps(_mm256_loadu_ps(e + k), _mm256_load_ps(vs[s] + k))); r[q] = o; }
                pack_act(r, m, kq, 32767, pa + (size_t) s * (CC / 2) * AS, ts[s]);
            }
            for (int d = 0; d < QD; d += 16) kern(m, wv + (size_t) d * CC, pa + (size_t) (d / 64) * (CC / 2) * AS, kq / 2, ones, ts[d / 64], acc + (size_t) i * MR * QD + d, QD);
        }
    }
    // the cells of tokens [0, nt) at cell0: everything up to BUD cells, else the best blocks by the indexer (qsa.metal qsa_score_t, qsa_topk)
    void select(const Qsa&, const Cache& c, int nt, int64_t cell0, const float* iq) {
        const int64_t last = cell0 + nt;
        if (last <= BUD) return;
        const int nb = (int) (last >> 2), P = (nb + 15) / 16, NQ = nt * IH;
        const size_t ss1 = (size_t) P * 16;
        float* score = A2;
        const Act a{acti, acts, NQ, ID};
        team->each(a.tiles(), [&](int i) { a.tile(i, iq, ID); });
        team->each(P, [&](int p) {
            alignas(64) int16_t w[16 * ID]; alignas(64) float buf[16 * IH * 512];
            const Mat m{(const uint8_t*) c.pooled + (size_t) p * 16 * ID * 2, T_F16, ID, std::min(16, nb - 16 * p), 2 * (size_t) ID};
            panel_gemm(m, 0, 1, a, buf, 16, w);
            for (int t = 0; t < nt; ++t) {
                __m256 s0 = _mm256_setzero_ps(), s1 = s0; const __m256 z = s0;
                for (int h = 0; h < IH; ++h) { s0 = _mm256_add_ps(s0, _mm256_max_ps(z, _mm256_load_ps(buf + (t * IH + h) * 16))); s1 = _mm256_add_ps(s1, _mm256_max_ps(z, _mm256_load_ps(buf + (t * IH + h) * 16 + 8))); }
                _mm256_storeu_ps(score + (size_t) t * ss1 + p * 16, s0); _mm256_storeu_ps(score + (size_t) t * ss1 + p * 16 + 8, s1);
            }
        });
        team->each(nt, [&](int t) {
            Sel& s = sel[(size_t) t];
            const int64_t n = cell0 + t + 1;
            const int full = (int) (n >> 2), rest = (int) (n & 3);
            s.b.clear(); s.m.clear();
            if (n <= BUD) { for (int b = 0; b < full; ++b) { s.b.push_back((uint32_t) b); s.m.push_back(15); } }
            else {
                const float* v = score + (size_t) t * ss1;
                static thread_local std::vector<uint32_t> ord;
                ord.resize((size_t) full);
                for (int b = 0; b < full; ++b) ord[(size_t) b] = (uint32_t) b;
                const int want = (BUD - rest) / 4, more = (BUD - rest) % 4;   // whole blocks, then the first cells of the next best
                const auto better = [v](uint32_t x1, uint32_t y1) { return v[x1] > v[y1] || (v[x1] == v[y1] && x1 < y1); };
                if (want < full) std::nth_element(ord.begin(), ord.begin() + want, ord.end(), better);
                const uint32_t part = want < full ? ord[(size_t) want] : 0;
                const int nsel = std::min(full, want + (more && want < full ? 1 : 0));
                std::sort(ord.begin(), ord.begin() + nsel);
                for (int i = 0; i < nsel; ++i) { s.b.push_back(ord[(size_t) i]); s.m.push_back(more && want < full && ord[(size_t) i] == part ? (uint8_t) ((1 << more) - 1) : 15); }
            }
            if (rest) { s.b.push_back((uint32_t) full); s.m.push_back((uint8_t) ((1 << rest) - 1)); }
        });
    }
    void qsa_layer(int id, int q, int T, int64_t cell0, const float* in, float* out) {   // out null: only the keys and values are wanted
        const Qsa& Lq = qsa[(size_t) q];
        const Cache& c = kc[(size_t) q];
        const int full = 2 * QH * QD, TGq = TG;
        for (int t0 = 0; t0 < T; t0 += TGq) {
            const int nt = std::min(TGq, T - t0);
            const int64_t c0 = cell0 + t0;
            float* Q = A0; float* K = A1; float* V = K + (size_t) TGq * QKV * QD; float* IQ = V + (size_t) TGq * QKV * QD; float* IK = IQ + (size_t) TGq * IH * ID; float* Y = IK + (size_t) TGq * ID;
            Job j[5] = {{&Lq.k, K, (size_t) QKV * QD}, {&Lq.v, V, (size_t) QKV * QD}, {&Lq.ik, IK, (size_t) ID}, {&Lq.iq, IQ, (size_t) IH * ID}, {&Lq.q, Q, (size_t) full}};
            dense(j, out ? 5 : 3, nt, in + (size_t) t0 * N, N);
            mark(id, K_QSAM, (double) nt * N * (2.0 * QKV * QD + ID + (out ? IH * ID + full : 0)));
            team->each(nt + 1, [&](int t) {
                alignas(32) float o[QD];
                if (t == nt) {   // the indexer's keys, in order
                    for (int i = 0; i < nt; ++i) {
                        const int64_t cell = c0 + i;
                        const float* kx = IK + (size_t) i * ID;
                        std::memcpy(c.tail + (cell & 31) * ID, kx, 4 * ID);
                        if (cell == 0) norm_rope(kx, ID, Lq.ikn, -1, c.dead);
                        if ((cell & 3) == 3) {
                            const float* b = c.tail + (cell & 28) * ID;
                            alignas(32) float m[ID];
                            for (int d = 0; d < ID; ++d) m[d] = (((b[d] + b[ID + d]) + b[2 * ID + d]) + b[3 * ID + d]) * 0.25f;
                            norm_rope(m, ID, Lq.ikn, cell - 3, o);
                            for (int d = 0; d < ID; d += 8) _mm_storeu_si128((__m128i*) (c.pooled + (cell >> 2) * ID + d), _mm256_cvtps_ph(_mm256_load_ps(o + d), 0));
                        }
                    }
                    return;
                }
                const int64_t cell = c0 + t;
                for (int g = 0; g < QKV; ++g) {
                    const size_t row = kv_row((uint32_t) cell, g);
                    norm_rope(K + (size_t) (t * QKV + g) * QD, QD, Lq.kn, cell, o);
                    store8(o, c.k + row * QD, c.ks + row * 4);
                    store8(V + (size_t) (t * QKV + g) * QD, c.v + row * QD, c.vs + row * 4);
                }
                if (!out) return;
                for (int h = 0; h < QH; ++h) { float* r = Q + (size_t) t * full + (size_t) h * 2 * QD; norm_rope(r, QD, Lq.qn, cell, r); }
                for (int h = 0; h < IH; ++h) { float* r = IQ + (size_t) (t * IH + h) * ID; norm_rope(r, ID, Lq.iqn, cell, r); }
            });
            if (!out) { mark(id, K_ATT); continue; }
            select(Lq, c, nt, c0, IQ);
            const int64_t last = c0 + nt;
            double cells_read = 0;
            for (int t = 0; t < nt; ++t) cells_read += (double) std::min<int64_t>(BUD, c0 + t + 1);
            const auto pack_q = [&](int t, int n, int g, int32_t* qa, float* qt) {   // the heads of kv head g, n tokens
                const int nq = n * HPG;
                for (int i = 0; i * MR < nq; ++i) {
                    const float* r[MR];
                    const int m = std::min(MR, nq - i * MR);
                    for (int k = 0; k < m; ++k) { const int w = i * MR + k; r[k] = Q + (size_t) (t + w / HPG) * full + (size_t) (g * HPG + w % HPG) * 2 * QD; }
                    pack_act(r, m, QD, 32767, qa + (size_t) i * (QD / 2) * AS, qt + i * AS);
                }
            };
            const auto finish = [&](int t, int h, const float* acc, float L) {
                const __m256 s = _mm256_set1_ps(L > 0.0f ? 1.0f / L : 0.0f);
                const float* gt = Q + (size_t) t * full + (size_t) h * 2 * QD + QD; float* y = Y + (size_t) t * (QH * QD) + (size_t) h * QD;
                for (int d = 0; d < QD; d += 8) _mm256_storeu_ps(y + d, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(acc + d), s), vsigmoid(_mm256_loadu_ps(gt + d))));
            };
            constexpr size_t qints = (size_t) ((TQ * HPG + MR - 1) / MR) * (QD / 2) * AS, qsc = ((size_t) ((TQ * HPG + MR - 1) / MR) * AS + 15) / 16 * 16;
            if (nt <= SMALL) {   // a few tokens: a piece is a chunk of one token's cells
                constexpr int MC = (BUD + CC - 1) / CC;
                int32_t* qa = acti; float* qt = acts; float* pt = A2;
                constexpr size_t ps = (size_t) HPG * (QD + 2);
                team->each(nt * QKV, [&](int i) { pack_q(i / QKV, 1, i % QKV, qa + (size_t) i * qints, qt + (size_t) i * qsc); });
                team->each(nt * QKV * MC, [&](int i) {
                    const int t = i / (QKV * MC), g = i / MC % QKV, k = i % MC;
                    float* o = pt + (size_t) i * ps; float *M = o + (size_t) HPG * QD, *L = M + HPG;
                    std::memset(o, 0, 4 * ps);
                    for (int h = 0; h < HPG; ++h) M[h] = -1e30f;
                    uint32_t ids[CC]; int nc = 0;
                    const int64_t n = c0 + t + 1;
                    if (last <= BUD) for (int64_t x0 = (int64_t) k * CC; x0 < std::min<int64_t>(n, (int64_t) (k + 1) * CC); ++x0) ids[nc++] = (uint32_t) x0;
                    else {
                        const Sel& s = sel[(size_t) t]; int at = 0;   // (the cells in order; a block may have fewer than 4)
                        for (size_t b = 0; b < s.b.size() && at < (k + 1) * CC; ++b) for (int e = 0; e < 4; ++e) if (s.m[b] >> e & 1) { if (at >= k * CC && at < (k + 1) * CC) ids[nc++] = s.b[b] * 4 + (uint32_t) e; ++at; }
                    }
                    if (nc) chunk(c, g, qa + (size_t) (t * QKV + g) * qints, qt + (size_t) (t * QKV + g) * qsc, HPG, ids, nc, nullptr, M, L, o, fs(thread_slot()));
                });
                team->each(nt * QH, [&](int i) {
                    const int t = i / QH, h = i % QH, g = h / HPG, hh = h % HPG;
                    alignas(32) float acc[QD] = {};
                    float M = -1e30f, L = 0.0f;
                    const auto part = [&](int k) { return pt + (size_t) ((t * QKV + g) * MC + k) * ps; };
                    for (int k = 0; k < MC; ++k) M = std::max(M, part(k)[(size_t) HPG * QD + hh]);
                    for (int k = 0; k < MC; ++k) {
                        const float* o = part(k); const float m = o[(size_t) HPG * QD + hh];
                        if (m < -1e29f) continue;
                        const float e = std::exp(m - M);
                        L += o[(size_t) HPG * QD + HPG + hh] * e;
                        for (int d = 0; d < QD; d += 8) _mm256_store_ps(acc + d, _mm256_fmadd_ps(_mm256_loadu_ps(o + (size_t) hh * QD + d), _mm256_set1_ps(e), _mm256_load_ps(acc + d)));
                    }
                    finish(t, h, acc, L);
                });
            } else {
                team->each((nt + TQ - 1) / TQ * QKV, [&](int i) {
                    const int tg = i / QKV * TQ, g = i % QKV, n = std::min(TQ, nt - tg), nq = n * HPG;
                    float* tmp = fs(thread_slot());
                    int32_t* qa = (int32_t*) tmp; tmp += qints; float* qt = tmp; tmp += qsc;
                    float* acc = tmp; tmp += (size_t) TQ * HPG * QD; float* bias = tmp; tmp += (size_t) TQ * CC;
                    float M[TQ * HPG], L[TQ * HPG];
                    pack_q(tg, n, g, qa, qt);
                    std::memset(acc, 0, 4 * (size_t) nq * QD);
                    for (int k = 0; k < nq; ++k) { M[k] = -1e30f; L[k] = 0.0f; }
                    uint32_t ids[CC];
                    if (last <= BUD) {
                        const int64_t end = c0 + tg + n;
                        for (int64_t x0 = 0; x0 < end; x0 += CC) {
                            const int nc = (int) std::min<int64_t>(CC, end - x0);
                            for (int k = 0; k < nc; ++k) ids[k] = (uint32_t) (x0 + k);
                            const bool tri = x0 + nc > c0 + tg + 1;
                            if (tri) for (int t = 0; t < n; ++t) for (int k = 0; k < CC; ++k) bias[t * CC + k] = x0 + k <= c0 + tg + t ? 0.0f : -1e30f;
                            chunk(c, g, qa, qt, nq, ids, nc, tri ? bias : nullptr, M, L, acc, tmp);
                        }
                    } else {   // the union of the tokens' blocks, each token's own ones let through
                        size_t at[TQ] = {};
                        for (;;) {
                            int nb = 0;
                            for (; nb < CC / 4; ++nb) {
                                uint32_t b = UINT32_MAX;
                                for (int t = 0; t < n; ++t) { const Sel& s = sel[(size_t) (tg + t)]; if (at[t] < s.b.size()) b = std::min(b, s.b[at[t]]); }
                                if (b == UINT32_MAX) break;
                                for (int e = 0; e < 4; ++e) ids[nb * 4 + e] = b * 4 + (uint32_t) e;
                                for (int t = 0; t < n; ++t) {
                                    const Sel& s = sel[(size_t) (tg + t)];
                                    const uint8_t m = at[t] < s.b.size() && s.b[at[t]] == b ? s.m[at[t]++] : 0;
                                    for (int e = 0; e < 4; ++e) bias[t * CC + nb * 4 + e] = m >> e & 1 ? 0.0f : -1e30f;
                                }
                            }
                            if (nb == 0) break;
                            for (int t = 0; t < n; ++t) for (int k = nb * 4; k < (nb * 4 + 15) / 16 * 16; ++k) bias[t * CC + k] = -1e30f;
                            chunk(c, g, qa, qt, nq, ids, nb * 4, bias, M, L, acc, tmp);
                        }
                    }
                    for (int k = 0; k < nq; ++k) finish(tg + k / HPG, g * HPG + k % HPG, acc + (size_t) k * QD, L[k]);
                });
            }
            mark(id, K_ATT, cells_read * 2.0 * QH * QD);
            Job o{&Lq.out, out + (size_t) t0 * N, (size_t) N};
            dense(&o, 1, nt, Y, (size_t) QH * QD);
            mark(id, K_QSAM, (double) nt * QH * QD * N);
        }
    }

    // ---------------------------------------------------------------- the experts
    void route(const float* lg, int32_t* ids, float* w) const {
        __m256 m = _mm256_set1_ps(-INFINITY);
        for (int i = 0; i < nexp; i += 8) m = _mm256_max_ps(m, _mm256_loadu_ps(lg + i));
        const __m256 mx = _mm256_set1_ps(hmax(m));
        __m256 s = _mm256_setzero_ps();
        for (int i = 0; i < nexp; i += 8) s = _mm256_add_ps(s, vexp(_mm256_sub_ps(_mm256_loadu_ps(lg + i), mx)));
        int n = 0;
        for (int i = 0; i < nexp; ++i) {   // the TOPK largest, ties to the lowest id
            if (n == TOPK && !(lg[i] > lg[ids[n - 1]])) continue;
            int k = n < TOPK ? n++ : n - 1;
            for (; k > 0 && lg[i] > lg[ids[k - 1]]; --k) ids[k] = ids[k - 1];
            ids[k] = i;
        }
        const float tot = hsum(s), top = _mm256_cvtss_f32(mx);
        float sum = 0.0f;
        for (int k = 0; k < TOPK; ++k) { w[k] = std::exp(lg[ids[k]] - top) / tot; sum += w[k]; }
        sum = std::max(sum, 6.103515625e-05f);
        for (int k = 0; k < TOPK; ++k) w[k] /= sum;
    }
    // sum_k w_k expert_k(x) for a few tokens, added to out (cpu_moe.hpp's run(), inside the team)
    struct Ent { int e, i; };
    std::vector<Ent> ents; std::vector<int> g0; int ng = 0, cut = 1;
    std::vector<uint8_t> ma, mh; std::vector<float> mf, my; std::vector<std::atomic<int>> gd;
    void experts_small(int id, int l, int T, const float* in, float* out) {
        namespace kc_ = kernels::cpu;
        const CpuMoe::Layer& L = moe.layers[(size_t) l];
        const size_t as = (L.f.act_bytes + 127) / 64 * 64, hs = (L.f.h_bytes + 127) / 64 * 64;
        single(id, [&] {
            const int n = T * TOPK;
            for (int i = 0; i < n; ++i) ents[(size_t) i] = {ri[(size_t) i], i};
            std::stable_sort(ents.begin(), ents.begin() + n, [](const Ent& a, const Ent& b) { return a.e < b.e; });
            ng = 0;
            for (int i = 0; i < n; ++i) if (i == 0 || ents[(size_t) i].e != ents[(size_t) i - 1].e) g0[(size_t) ng++] = i;
            g0[(size_t) ng] = n;
            cut = ng >= 4 * team->size() || ng % team->size() == 0 ? 1 : 4;
            for (int t = 0; t < T; ++t) kc_::native_quant_act(L.f, in + (size_t) t * N, ma.data() + (size_t) t * as);
        });
        const auto lo = [this](int rows, int c) { return (int) ((long) rows * c / cut) / 32 * 32; };
        const auto expert = [&](int g, kc_::NativeFmt& f1) {
            const size_t e = (size_t) ents[(size_t) g0[(size_t) g]].e;
            const uint8_t* blob = L.gate + e * L.gs;
            f1 = L.f; f1.up_off = (size_t) (L.up + e * L.gs - blob); f1.down_off = (size_t) (L.down + e * L.ds - blob);
            return blob;
        };
        team->each(ng * cut, [&](int i) {
            const int g = i / cut, c = i % cut, a = g0[(size_t) g], nt = g0[(size_t) g + 1] - a;
            kc_::NativeFmt f1; const uint8_t* blob = expert(g, f1);
            const void* ap[WMAX]; float* hf[WMAX];
            for (int k = 0; k < nt; ++k) { ap[k] = ma.data() + (size_t) (ents[(size_t) (a + k)].i / TOPK) * as; hf[k] = mf.data() + (size_t) (a + k) * NFF; }
            kc_::native_gu_rows_invariant(f1, blob, ap, nt, hf, lo(NFF, c), c + 1 == cut ? NFF : lo(NFF, c + 1));
            if (cut == 1) {   // the whole expert here: its second half at once
                const void* hp[WMAX]; float* yf[WMAX];
                for (int k = 0; k < nt; ++k) { uint8_t* q = mh.data() + (size_t) (a + k) * hs; kc_::native_quant_h(f1, hf[k], q); hp[k] = q; yf[k] = my.data() + (size_t) ents[(size_t) (a + k)].i * N; }
                kc_::native_down_rows_invariant(f1, blob, hp, nt, yf, 0, N);
            }
        });
        if (cut > 1) {
            team->each(ng, [&](int g) { for (int k = g0[(size_t) g]; k < g0[(size_t) g + 1]; ++k) kc_::native_quant_h(L.f, mf.data() + (size_t) k * NFF, mh.data() + (size_t) k * hs); });
            team->each(ng * cut, [&](int i) {
                const int g = i / cut, c = i % cut, a = g0[(size_t) g], nt = g0[(size_t) g + 1] - a;
                kc_::NativeFmt f1; const uint8_t* blob = expert(g, f1);
                const void* hp[WMAX]; float* yf[WMAX];
                for (int k = 0; k < nt; ++k) { hp[k] = mh.data() + (size_t) (a + k) * hs; yf[k] = my.data() + (size_t) ents[(size_t) (a + k)].i * N; }
                kc_::native_down_rows_invariant(f1, blob, hp, nt, yf, lo(N, c), c + 1 == cut ? N : lo(N, c + 1));
            });
        }
        team->each(T * 8, [&](int i) {
            const int t = i / 8, d0 = i % 8 * (N / 8);
            for (int k = 0; k < TOPK; ++k) {
                const __m256 w = _mm256_set1_ps(rw[(size_t) (t * TOPK + k)]); const float* y = my.data() + (size_t) (t * TOPK + k) * N; float* o = out + (size_t) t * N;
                for (int d = d0; d < d0 + N / 8; d += 8) _mm256_storeu_ps(o + d, _mm256_fmadd_ps(w, _mm256_loadu_ps(y + d), _mm256_loadu_ps(o + d)));
            }
        });
    }
    void ffn_layer(int id, int l, int T, const float* in, float* out) {
        const Ffn& L = ffn[(size_t) l];
        for (int t0 = 0; t0 < T; t0 += TS) {
            const int nt = std::min(TS, T - t0);
            float* lg = A0; float* sg = lg + (size_t) TS * 512; float* G = A1; float* U = G + (size_t) TS * NFF; float* o = out + (size_t) t0 * N;
            Job j[4] = {{&L.router, lg, 512}, {&L.sg, sg, 1}, {&L.gate, G, (size_t) NFF}, {&L.up, U, (size_t) NFF}};
            dense(j, 4, nt, in + (size_t) t0 * N, N);
            team->each((nt + 7) / 8, [&](int q) {
                for (int t = 8 * q; t < std::min(nt, 8 * q + 8); ++t) {
                    float* g = G + (size_t) t * NFF; const float* u = U + (size_t) t * NFF;
                    const __m256 s = _mm256_set1_ps(1.0f / (1.0f + std::exp(-sg[t])));   // the shared expert's own gate, taken into its middle
                    for (int i = 0; i < NFF; i += 8) _mm256_storeu_ps(g + i, _mm256_mul_ps(s, _mm256_mul_ps(vsilu(_mm256_loadu_ps(g + i)), _mm256_loadu_ps(u + i))));
                    route(lg + (size_t) t * 512, ri.data() + (size_t) (t0 + t) * TOPK, rw.data() + (size_t) (t0 + t) * TOPK);
                }
            });
            Job d{&L.down, o, (size_t) N};
            dense(&d, 1, nt, G, NFF);
        }
        mark(id, K_SHARED, (double) T * (N * (nexp + 1.0) + 3.0 * N * NFF));
        if (T <= SMALL) experts_small(id, l, T, in, out);
        else {
            team->each((T + 31) / 32, [&](int q) { const size_t a = (size_t) q * 32 * N, b = (size_t) std::min(T, q * 32 + 32) * N; for (size_t i = a; i < b; i += 8) _mm_storeu_si128((__m128i*) (hx + i), _mm256_cvtps_ph(_mm256_loadu_ps(in + i), 0)); });
            single(id, [&] { const auto& E = moe.layers[(size_t) l]; gemm.begin({E.gate, E.up, E.down, &E.f}, T, hx, ri.data(), rw.data(), hy, team->size()); });
            gemm.work(id);
            team->barrier();
            team->each((T + 31) / 32, [&](int q) { const size_t a = (size_t) q * 32 * N, b = (size_t) std::min(T, q * 32 + 32) * N; for (size_t i = a; i < b; i += 8) _mm256_storeu_ps(out + i, _mm256_add_ps(_mm256_loadu_ps(out + i), _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (hy + i))))); });
        }
        mark(id, K_EXP, (double) T * TOPK * 3.0 * N * NFF);
    }

    // ---------------------------------------------------------------- the n-gram block (window.cpp ple_cpu), on R
    static void norm4(const float* in, const float* w, float* o) { for (int c = 0; c < HC; ++c) norm_stream(const_cast<float*>(in) + c * N, nullptr, 0.0f, w + c * N, o + c * N); }
    void ple(int id, int T, float* norms_out) {   // norms_out [T][HCD]: a window's rows, kept for its commit; null: the history goes on here
        for (int t0 = 0; t0 < T; t0 += TG) {
            const int nt = std::min(TG, T - t0);
            float* key = A0; float* val = A1; float* nm = A2;   // nm [9 + nt][HCD]
            Job j[2] = {{&pkey, key, (size_t) HCD}, {&pval, val, (size_t) N}};
            dense(j, 2, nt, emb.data() + (size_t) t0 * N, N);
            single(id, [&] { std::memcpy(nm, phist.data(), 4 * (size_t) NH * HCD); });
            team->each(nt, [&](int t) {
                alignas(32) static thread_local float k4[HCD], q4[HCD];
                norm4(key + (size_t) t * HCD, pnk, k4);
                norm4(R + (size_t) (t0 + t) * HCD, pnq, q4);
                float* gt = key + (size_t) t * HCD;   // the gated value
                for (int c = 0; c < HC; ++c) {
                    const float s = dot_f((const uint8_t*) (k4 + c * N), T_F32, q4 + c * N, N) / std::sqrt((float) N), m = std::sqrt(std::max(std::fabs(s), 1e-6f));
                    const __m256 g = _mm256_set1_ps(1.0f / (1.0f + std::exp(-(s > 0.0f ? m : s < 0.0f ? -m : 0.0f))));
                    for (int i = 0; i < N; i += 8) _mm256_storeu_ps(gt + c * N + i, _mm256_mul_ps(g, _mm256_loadu_ps(val + (size_t) t * N + i)));
                }
                norm4(gt, pnc, nm + (size_t) (NH + t) * HCD);
            });
            team->each(nt, [&](int t) {
                float* r = R + (size_t) (t0 + t) * HCD; const float* gt = key + (size_t) t * HCD; const float* n0 = nm + (size_t) t * HCD;
                for (int i = 0; i < HCD; i += 8) {
                    __m256 s = _mm256_setzero_ps();
                    for (int k = 0; k < kernels::PLE_CONV_KERNEL; ++k) s = _mm256_fmadd_ps(_mm256_loadu_ps(pconv.data() + k * HCD + i), _mm256_loadu_ps(n0 + (size_t) k * kernels::NGRAM_SIZE * HCD + i), s);
                    _mm256_storeu_ps(r + i, _mm256_add_ps(_mm256_add_ps(_mm256_loadu_ps(r + i), _mm256_loadu_ps(gt + i)), vsilu(s)));
                }
            });
            single(id, [&] {
                if (norms_out) std::memcpy(norms_out + (size_t) t0 * HCD, nm + (size_t) NH * HCD, 4 * (size_t) nt * HCD);
                std::memcpy(phist.data(), nm + (size_t) nt * HCD, 4 * (size_t) NH * HCD);
            });
        }
        mark(id, K_PLE, (double) T * N * (HCD + (double) N));
    }

    // ---------------------------------------------------------------- all layers for T tokens whose embeddings are in R and whose table rows are in emb
    void forward(int id, int T, int64_t pos0, bool head_on, float* norms_out) {
        thread_slot() = id;
        int g = 0, q = 0;
        for (int l = 0; l < NL; ++l) {
            const bool last = l == NL - 1 && !head_on, full = l % QI == QI - 1;   // no output wanted: the last layer's only for its state
            bool pend = l > 0;
            if (l == 1 && ple_on) { flush_R(T); mark(id, K_MIX); ple(id, T, norms_out); pend = false; }
            mix(id, hca[(size_t) l], T, pend, x, true);
            if (full) qsa_layer(id, q++, T, pos0, x, last ? nullptr : bo.p());
            else gdn_layer(id, g++, T, x, bo);
            if (last) break;
            mix(id, hcf[(size_t) l], T, true, x, true);
            ffn_layer(id, l, T, x, bo);
        }
        if (!head_on) return;
        mix(id, hco, T, true, x, false);
        // the output head
        const int16_t* qx = (const int16_t*) acti.p();
        constexpr int HP = 256;
        team->each(T, [&](int t) { acts[t] = vec16(x + (size_t) t * N, N, (int16_t*) acti.p() + (size_t) t * HCD); });
        if (T <= SMALL) team->each((int) ((n_vocab + HP - 1) / HP), [&](int p) { rows(head, p * HP, (int) std::min<int64_t>(n_vocab, (p + 1) * HP), T, x, N, qx, acts, HCD, lm, (size_t) n_vocab); });
        else { Job j{&head, lm, (size_t) n_vocab}; dense(&j, 1, T, x, N); }
        mark(id, K_HEAD, (double) T * N * (double) n_vocab);
    }
    bool prepare(int T, const int32_t* tok, int64_t pos0, const float* const* img, const int32_t* prev2, std::string& err) {   // the embeddings; the table's rows
        bool ok = true;
        std::vector<uint32_t> r;
        if (ple_on) {
            r.resize((size_t) T * kernels::PLE_N_HEADS);
            int32_t prev[2] = {prev2[0], prev2[1]};
            for (int t = 0; t < T; ++t) { kernels::ngram_rows(&tok[t], prev, 1, ss->ple.consts, r.data() + (size_t) t * kernels::PLE_N_HEADS); prev[0] = prev[1]; prev[1] = tok[t]; }
            ok = ss->ple.table->gather_batch(r.data(), (size_t) T, emb.data(), err);
        }
        const auto one = [&](int t) {
            float* r0 = R + (size_t) t * HCD;
            if (const float* im = img ? img[pos0 + t] : nullptr) std::memcpy(r0, im, 4 * (size_t) N);
            else ref::dequant(embd.type, embd.row(tok[t]), r0, N);
            for (int c = 1; c < HC; ++c) std::memcpy(r0 + (size_t) c * N, r0, 4 * (size_t) N);
        };
        if (T == 1) one(0);
        else team->run([&](int) { team->each(T, one); });
        return ok;
    }
    void sample(int T, int32_t* out);
    int32_t sample_row(const float* lg, int row) const;
};

namespace { bool fail(std::string& err, const std::string& m) { err = m; return false; } }

bool CpuWindow::Impl::init(const core::ModelGeometry& g, core::SessionState& s, const std::string& shard1, int64_t max_cells, std::string& err) {
    const double t0 = now_ms();
    ss = &s; cells = max_cells;
    const bool experts_ok = g.n_expert == NEXP || (NEXP == 512 && g.n_expert == 256);
    if (!strata::geometry_unsupported(g).empty() || !experts_ok || g.n_expert_used != TOPK) return fail(err, "cpu window: the model's shape is not the one this build is compiled for");
    nexp = (int) g.n_expert;
    if (!f.open(shard1, err, true)) return false;
    if (f.meta_str.count("qwen4exp.strata_experts") || kernels::cpu::hadamard_spec().any()) return fail(err, "cpu window: plain GGUF experts only (no .strata or Hadamard-folded ones)");
    int nth = 0; size_t len = sizeof nth;
    if (sysctlbyname("hw.physicalcpu", &nth, &len, nullptr, 0) != 0 || nth < 1) nth = 4;
    if (const char* e = std::getenv("STRATA_METAL_CPU_THREADS")) nth = std::max(1, std::min(64, std::atoi(e)));
    if (const char* e = std::getenv("STRATA_METAL_PROMPT_CHUNK")) TM = std::max(64, std::min(2048, std::atoi(e) / 8 * 8));
    TG = std::min(TG, TM); TS = std::min(TS, TM);
    team = std::make_unique<Team>(nth);
    setenv("STRATA_KQ256", "1", 0);

    const gguf::Tensor* te = T("token_embd.weight"); const gguf::Tensor* ho = T("output.weight");
    if (!te || !ho) return fail(err, "cpu window: the model has no token embedding or output matrix");
    n_vocab = (int64_t) ho->shape[1];
    if (!mat("token_embd.weight", N, (int) te->shape[1], embd, err) || !mat("output.weight", N, (int) n_vocab, head, err)) return false;
    hca.resize(NL); hcf.resize(NL); ffn.resize(NL);
    double exp_bytes = 0, dense_bytes = 0;
    for (const auto& kv1 : f.tensors) if (kv1.first.rfind("v.", 0) != 0 && kv1.first.rfind("mm.", 0) != 0 && kv1.first.find("_exps.") == std::string::npos && kv1.first != "per_layer_token_embd.weight" && kv1.first != "token_embd.weight") dense_bytes += (double) kv1.second.bytes;
    for (int l = 0; l < NL; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        for (int k = 0; k < 2; ++k) {
            Hc& h = (k ? hcf : hca)[(size_t) l]; const std::string n = b + (k ? "hc_ffn_" : "hc_attn_");
            if (!mat(n + "down.weight", HCD, LR, h.dn, err) || !mat(n + "inject.weight", HCD, HC, h.inj, err) || !mat(n + "up.weight", LR, HCD, h.up, err) || !vec(n + "norm.weight", HCD, h.norm, err)) return false;
        }
        Ffn& m = ffn[(size_t) l];
        if (!mat(b + "ffn_gate_inp.weight", N, nexp, m.router, err) || !mat(b + "ffn_gate_inp_shexp.weight", N, 1, m.sg, err) || !mat(b + "ffn_gate_shexp.weight", N, NFF, m.gate, err) ||
            !mat(b + "ffn_up_shexp.weight", N, NFF, m.up, err) || !mat(b + "ffn_down_shexp.weight", NFF, N, m.down, err)) return false;
        const gguf::Tensor *eg = T(b + "ffn_gate_exps.weight"), *eu = T(b + "ffn_up_exps.weight"), *ed = T(b + "ffn_down_exps.weight");
        if (!eg || !eu || !ed || eg->type != eu->type) return fail(err, "cpu window: " + b + "'s experts are missing or of mixed types");
        if (!CpuGemm::supported(eg->type, ed->type, N, NFF)) return fail(err, "cpu window: " + b + "'s experts are in a format the prompt kernels do not read (Q4_K, Q5_K, Q6_K, IQ4_XS)");
        const uint8_t* p = (const uint8_t*) f.map;
        if (!moe.add(eg->type, ed->type, N, NFF, p + eg->offset, p + eu->offset, p + ed->offset, err)) { err = "cpu window: " + b + ": " + err; return false; }
        for (const gguf::Tensor* t : {eg, eu, ed}) { const size_t lo = t->offset / 16384 * 16384; madvise((uint8_t*) f.map + lo, t->offset + t->bytes - lo, MADV_WILLNEED); exp_bytes += (double) t->bytes; }
        if (l % QI == QI - 1) {
            Qsa q;
            if (!mat(b + "attn_q.weight", N, 2 * QH * QD, q.q, err) || !mat(b + "attn_k.weight", N, QKV * QD, q.k, err) || !mat(b + "attn_v.weight", N, QKV * QD, q.v, err) ||
                !mat(b + "attn_output.weight", QH * QD, N, q.out, err) || !mat(b + "indexer.q_proj.weight", N, IH * ID, q.iq, err) || !mat(b + "indexer.k_proj.weight", N, ID, q.ik, err) ||
                !vec(b + "attn_q_norm.weight", QD, q.qn, err) || !vec(b + "attn_k_norm.weight", QD, q.kn, err) || !vec(b + "indexer.q_norm.weight", ID, q.iqn, err) || !vec(b + "indexer.k_norm.weight", ID, q.ikn, err)) return false;
            qsa.push_back(q);
        } else {
            Gdn d; const float* cw = nullptr;
            if (!mat(b + "attn_qkv.weight", N, CONV, d.qkv, err) || !mat(b + "attn_gate.weight", N, ZV, d.z, err) || !mat(b + "ssm_beta.weight", N, HV, d.beta, err) || !mat(b + "ssm_alpha.weight", N, HV, d.alpha, err) ||
                !mat(b + "ssm_out.weight", ZV, N, d.out, err) || !vec(b + "ssm_dt.bias", HV, d.dt, err) || !vec(b + "ssm_a", HV, d.a, err) || !vec(b + "ssm_norm.weight", GS, d.gamma, err) || !vec(b + "ssm_conv1d.weight", 4 * CONV, cw, err)) return false;
            d.conv.resize(4 * (size_t) CONV);
            for (int c = 0; c < CONV; ++c) for (int k = 0; k < 4; ++k) d.conv[(size_t) k * CONV + c] = cw[c * 4 + k];
            gdn.push_back(std::move(d));
        }
    }
    if (!mat("output_hc_down.weight", HCD, LR, hco.dn, err) || !mat("output_hc_up.weight", LR, HCD, hco.up, err) || !vec("output_hc_norm.weight", HCD, hco.norm, err)) return false;
    ple_on = ss->ple.ready() && T("blk.1.ple_key.weight") != nullptr;
    if (ple_on) {
        if (!mat("blk.1.ple_key.weight", N, HCD, pkey, err) || !mat("blk.1.ple_value.weight", N, N, pval, err) || !vec("blk.1.ple_norm_key.weight", HCD, pnk, err) || !vec("blk.1.ple_norm_query.weight", HCD, pnq, err) || !vec("blk.1.ple_norm_conv.weight", HCD, pnc, err)) return false;
        const gguf::Tensor* k = T("blk.1.ple_conv1d.weight");
        if (!k || (k->type != T_F32 && k->type != T_F16 && k->type != T_BF16)) return fail(err, "cpu window: blk.1.ple_conv1d.weight is missing or not in floats");
        const uint8_t* w = (const uint8_t*) f.map + k->offset;
        pconv.resize(4 * (size_t) HCD);
        // (the GPU reads these weights in 16-bit floats, whatever the file has: the same here)
        for (int c = 0; c < HCD; ++c) for (int i = 0; i < 4; ++i) { const size_t e = (size_t) c * 4 + (size_t) i; pconv[(size_t) i * HCD + c] = k->type == T_F16 ? half1(((const uint16_t*) w)[e]) : half1(_cvtss_sh(k->type == T_F32 ? ((const float*) w)[e] : ref::bf16_to_f32(((const uint16_t*) w)[e]), 0)); }
    }
    for (const auto& kv1 : f.tensors) if (kv1.first.rfind("v.", 0) != 0 && kv1.first.find("_exps.") == std::string::npos && kv1.first != "per_layer_token_embd.weight") { const size_t lo = kv1.second.offset / 16384 * 16384; madvise((uint8_t*) f.map + lo, kv1.second.offset + kv1.second.bytes - lo, MADV_WILLNEED); }

    // RoPE: cos, sin [position][32]
    const double base = f.meta_num.count("qwen4exp.rope.freq_base") ? f.meta_num["qwen4exp.rope.freq_base"] : 1e7;
    const int rows1 = (int) cells + 16;
    cs.resize((size_t) rows1 * 64);
    kernels::RopeScaling sc = kernels::rope_scaling();
    if (sc.type == kernels::RopeScalingType::None) {
        for (int p = 0; p < rows1; ++p) for (int i = 0; i < 32; ++i) { const double th = (double) p * std::pow(base, -2.0 * i / 64.0); cs[((size_t) p * 32 + i) * 2] = (float) std::cos(th); cs[((size_t) p * 32 + i) * 2 + 1] = (float) std::sin(th); }
    } else {
        sc.freq_base = base;
        if (const char* why = kernels::rope_scaling_invalid(sc)) return fail(err, std::string("cpu window: invalid rope scaling: ") + why);
        std::vector<float> c((size_t) rows1 * 32), n((size_t) rows1 * 32);
        kernels::build_rope_table(64, sc, rows1, c.data(), n.data());
        for (size_t k = 0; k < (size_t) rows1 * 32; ++k) { cs[k * 2] = c[k]; cs[k * 2 + 1] = n[k]; }
    }

    // state: the recurrences; the K/V caches in the shared layout, bound to the session
    S.get((size_t) NGDN * HV * GS * GS);
    ghist.assign((size_t) NGDN * 3 * CONV, 0.0f);
    phist.assign((size_t) NH * HCD, 0.0f);
    const int64_t page = kernels::qsa_real_shapes().page_size, kvc = (cells + page - 1) / page * page;
    for (int j = 0; j < NQSA; ++j) {
        const size_t rows2 = (size_t) kvc * QKV, kb = rows2 * QD, sb = rows2 * 8, pb = (size_t) (kvc / 4 + 2) * ID * 2, tb = 33 * (size_t) ID * 4, al = 4096;
        const auto up1 = [&](size_t n) { return (n + al - 1) / al * al; };
        auto m = std::make_unique<Mem>();
        m->get(2 * up1(kb) + 2 * up1(sb) + up1(pb) + up1(tb));
        uint8_t* b = (uint8_t*) m->p;
        Cache c;
        c.k = (int8_t*) b; b += up1(kb); c.v = (int8_t*) b; b += up1(kb); c.ks = (uint16_t*) b; b += up1(sb); c.vs = (uint16_t*) b; b += up1(sb);
        c.pooled = (uint16_t*) b; b += up1(pb); c.tail = (float*) b; c.dead = c.tail + 32 * ID;
        kc.push_back(c); kv.push_back(std::move(m));
        if (ss->qsa_states && ss->qsa_alloc == NQSA && ss->qsa_ord0 == 0) {
            core::QsaState& st = ss->qsa_states[(size_t) j];
            st.kv_int8 = true; st.kv_q4 = false; st.kv_hybrid = false; st.kv_rot = false; st.kv_mode = 0;
            st.k_q = c.k; st.v_q = c.v; st.k_scale = c.ks; st.v_scale = c.vs; st.k_pool = nullptr; st.v_pool = nullptr;
            st.n_pages = st.n_slots = kvc / page;
            st.max_cells = std::min<int64_t>(st.max_cells > 0 ? st.max_cells : cells, kvc);
            st.idx_pooled = (float*) c.pooled; st.idx_pooled_rows = (int64_t) (pb / (ID * 2)); st.idx_pooled_f16 = true;
            st.idx_tail = c.tail; st.idx_dead = c.dead;
        }
    }
    // work space
    const size_t TMs = (size_t) TM, TGs = (size_t) TG, maxs = (size_t) (cells / 4 + 32);
    R.get(TMs * HCD); x.get(TMs * N); bo.get(TMs * N); inj.get(TMs * HC + 64);
    const size_t W8 = WMAX;
    A0.get(std::max({TGs * (size_t) std::max(2 * QH * QD, HCD), (TGs + 3) * (size_t) CONV, (size_t) TS * 514}));
    A1.get(std::max({TGs * (size_t) std::max({N, 2 * HV, 2 * QKV * QD + IH * ID + ID + QH * QD}), (size_t) TS * 2 * NFF, W8 * (size_t) (LR + 16), (size_t) SMALL * (ZV + 4 * HV)}));
    A2.get(std::max({(TGs + NH) * (size_t) HCD, TGs * maxs, (size_t) SMALL * QKV * ((BUD + CC - 1) / CC) * HPG * (QD + 2)}));
    const int kmax = std::max({N, ZV, QH * QD, NFF});
    acti.get(std::max({Act::ints(TS, N), Act::ints(TG, kmax), Act::ints(TG * IH, ID), (size_t) W8 * HCD / 2, (size_t) SMALL * QKV * ((TQ * HPG + MR - 1) / MR) * (QD / 2) * AS}));
    acts.get(std::max({Act::scales(TS, N), Act::scales(TG, kmax), Act::scales(TG * IH, ID), W8, (size_t) SMALL * QKV * (((TQ * HPG + MR - 1) / MR) * AS + 16)}) + 64);
    wpk.get(((size_t) (LR / 16 + 1) * HCD + (size_t) HCD / 16 * LR) * 16);
    wrs.get(((size_t) (LR / 16 + 1) * (HCD / KC) + HCD / 16) * 16);
    hx.get(TMs * N); hy.get(TMs * N);
    lm.get(W8 * (size_t) n_vocab);
    emb.resize(TMs * N);
    rw.resize(TMs * TOPK); ri.resize(TMs * TOPK);
    decay.resize((size_t) HV * TM); beta.resize((size_t) HV * TM);
    sel.resize((size_t) TG);
    const size_t unit = (TGs + 3) * (size_t) (2 + 2 * HV / HK) * GS + TGs * (size_t) (2 + 2 * HV / HK) * GS + TGs * GS + 9 * (size_t) GB * GS + 2 * GB * 2 * GB + 64;
    const size_t nq = (size_t) TQ * HPG, att = (nq / MR + 1) * ((QD / 2) * AS + AS) + nq * QD + (size_t) TQ * CC + nq * CC + 4 * (size_t) MR * CC + 4 * (CC / 2) * AS + (size_t) QD * CC / 2 + 4096;
    scr = std::vector<Mem>((size_t) nth);
    for (Mem& m : scr) m.get(4 * std::max({unit, att, (size_t) std::max(TG, TS) * 16 * (size_t) PG}));
    {   // the small windows' experts
        const auto& F = moe.layers[0].f;
        const size_t n = (size_t) SMALL * TOPK;
        ents.resize(n); g0.resize(n + 1); mf.resize(n * NFF); my.resize(n * N);
        size_t as = 0, hs = 0;
        for (const auto& L : moe.layers) { as = std::max(as, L.f.act_bytes); hs = std::max(hs, L.f.h_bytes); }
        ma.resize((size_t) SMALL * ((as + 127) / 64 * 64) + 64); mh.resize(n * ((hs + 127) / 64 * 64) + 64);
        gemm.init(F, TOPK, TM);
    }
    // every page of the weights mapped once by all threads
    const double tt = now_ms();
    {
        std::vector<std::pair<const uint8_t*, size_t>> rg;
        for (const auto& kv1 : f.tensors) if (kv1.first.rfind("v.", 0) != 0 && kv1.first.rfind("mm.", 0) != 0 && kv1.first != "per_layer_token_embd.weight") for (size_t o = 0; o < kv1.second.bytes; o += 8u << 20) rg.push_back({(const uint8_t*) f.map + kv1.second.offset + o, std::min<size_t>(8u << 20, kv1.second.bytes - o)});
        std::atomic<unsigned> sink{0};
        team->run([&](int) { team->each((int) rg.size(), [&](int i) { unsigned z = 0; for (size_t o = 0; o < rg[(size_t) i].second; o += 4096) z += *(const volatile uint8_t*) (rg[(size_t) i].first + o); sink += z; }); });
    }
    up = true;
    std::fprintf(stderr, "strata cpu: no GPU (STRATA_CPU_ONLY=1): %s on %d AVX2 threads, experts %.1f GB, other weights %.1f GB, %lld cells, prompt groups of %d, n-gram table %s, ready in %.0f ms (pages %.0f ms)\n",
                 shard1.c_str(), nth, exp_bytes / 1e9, dense_bytes / 1e9, (long long) cells, TM, ple_on ? "on" : "OFF", now_ms() - t0, now_ms() - tt);
    return true;
}

// ---------------------------------------------------------------- sampling (sample.metal's chain)
namespace {
float philox(uint64_t seed, uint64_t ctr) {
    uint32_t c0 = (uint32_t) ctr, c1 = (uint32_t) (ctr >> 32), c2 = (uint32_t) seed, c3 = (uint32_t) (seed >> 32);
    for (uint32_t i = 0; i < 10; ++i) {
        const uint64_t a = (uint64_t) 0x9E3779B9u * c0, b = (uint64_t) 0xBB67AE85u * c2;
        const uint32_t n0 = (uint32_t) (b >> 32) ^ c1 ^ i, n1 = (uint32_t) b, n2 = (uint32_t) (a >> 32) ^ c3, n3 = (uint32_t) a;
        c0 = n0; c1 = n1; c2 = n2; c3 = n3;
    }
    return (float) (c0 >> 8) * (1.0f / 16777216.0f);
}
int32_t argmax(const float* v, int64_t n) {   // ties to the lowest id; a NaN never wins
    __m256 m = _mm256_set1_ps(-INFINITY);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) m = _mm256_max_ps(_mm256_loadu_ps(v + i), m);   // (a NaN in the first place gives the second)
    float b = hmax(m);
    for (int64_t k = i; k < n; ++k) if (v[k] > b) b = v[k];
    const __m256 t = _mm256_set1_ps(b);
    for (i = 0; i + 8 <= n; i += 8) if (const int k = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(v + i), t, _CMP_EQ_OQ))) return (int32_t) (i + __builtin_ctz((unsigned) k));
    for (; i < n; ++i) if (v[i] == b) return (int32_t) i;
    return 0;
}
}  // namespace

int32_t CpuWindow::Impl::sample_row(const float* lg, int row) const {
    const bool greedy = sp.greedy || kernels::sampler_temperature_greedy(sp.temperature);
    const float* bias = sp.logit_bias ? (const float*) gpu::host_view(sp.logit_bias) : nullptr;
    const int pen = hist && hist_len > 0 && sp.penalty_last_n > 0 ? std::min(sp.penalty_last_n, hist_len) : 0;
    const int32_t* h = pen ? (const int32_t*) gpu::host_view(hist) + (size_t) row * hist_len + (hist_len - pen) : nullptr;
    const int k = greedy ? 1 : sp.top_k > 0 && sp.top_k < 64 ? sp.top_k : 64;
    std::map<int32_t, int> cnt;
    for (int i = 0; i < pen; ++i) if (h[i] >= 0 && h[i] < n_vocab) ++cnt[h[i]];
    struct C { float v; int32_t id; };
    C c[64];
    int n = 0;
    const auto add = [&](float v, int32_t i) {   // kept in order: value down, then id up
        if (!(v > -INFINITY)) return;
        if (n == k && !(v > c[n - 1].v || (v == c[n - 1].v && i < c[n - 1].id))) return;
        int j = n < k ? n++ : n - 1;
        for (; j > 0 && (v > c[j - 1].v || (v == c[j - 1].v && i < c[j - 1].id)); --j) c[j] = c[j - 1];
        c[j] = {v, i};
    };
    for (const auto& e : cnt) {
        float s = lg[e.first] + (bias ? bias[e.first] : 0.0f);
        s = s <= 0.0f ? s * sp.penalty_repeat : s / sp.penalty_repeat;
        add(s - ((float) e.second * sp.penalty_freq + sp.penalty_present), e.first);
    }
    for (int64_t i = 0; i < n_vocab; i += 8) {
        __m256 v = _mm256_loadu_ps(lg + i);
        if (bias) v = _mm256_add_ps(v, _mm256_loadu_ps(bias + i));
        int m = _mm256_movemask_ps(_mm256_cmp_ps(v, _mm256_set1_ps(n == k ? c[n - 1].v : -INFINITY), _CMP_GE_OQ));
        if (!m) continue;
        alignas(32) float a[8]; _mm256_store_ps(a, v);
        for (; m; m &= m - 1) { const int32_t t = (int32_t) i + __builtin_ctz((unsigned) m); if (cnt.empty() || !cnt.count(t)) add(a[t - i], t); }
    }
    if (n == 0) return 0;
    if (greedy) return c[0].id;
    int keep = n;
    const float mx = c[0].v;
    if (sp.top_p < 1.0f) {
        float sum = 0.0f, cum = 0.0f;
        for (int i = 0; i < n; ++i) sum += std::exp(c[i].v - mx);
        int cut1 = n;
        for (int i = 0; i < n; ++i) { cum += std::exp(c[i].v - mx) / sum; if (cum >= sp.top_p) { cut1 = i + 1; break; } }
        keep = std::max(cut1, std::min(std::max(1, sp.min_keep), n));
    }
    if (sp.min_p > 0.0f) { const float th = mx + std::log(sp.min_p); for (int i = 0; i < keep; ++i) if (c[i].v < th) { keep = i; break; } }
    keep = std::max(1, keep);
    const float it = 1.0f / sp.temperature, sm = mx * it;
    float sum = 0.0f, cum = 0.0f;
    for (int i = 0; i < keep; ++i) sum += std::exp(c[i].v * it - sm);
    const float u = philox(sp.seed, sp.counter + (uint64_t) row);
    for (int i = 0; i < keep; ++i) { cum += std::exp(c[i].v * it - sm) / sum; if (u < cum) return c[i].id; }
    return c[keep - 1].id;
}
void CpuWindow::Impl::sample(int T, int32_t* out) {
    if (T == 1) out[0] = samp_on ? sample_row(lm, 0) : argmax(lm, n_vocab);
    else team->run([&](int) { team->each(T, [&](int t) { const float* l = lm + (size_t) t * n_vocab; out[t] = samp_on ? sample_row(l, t) : argmax(l, n_vocab); }); });
}

// ---------------------------------------------------------------- the window
CpuWindow::CpuWindow() : p_(std::make_unique<Impl>()) {}
CpuWindow::~CpuWindow() = default;
bool CpuWindow::init(const core::ModelGeometry& g, core::SessionState& ss, const std::string& shard1, int, int64_t max_cells, std::string& err) { return p_->init(g, ss, shard1, max_cells, err); }
bool CpuWindow::ready() const { return p_->up; }
int64_t CpuWindow::vocab() const { return p_->n_vocab; }
const float* CpuWindow::logits(int t) const { return t >= 0 && t < p_->headT ? p_->lm + (size_t) t * p_->n_vocab : nullptr; }
void CpuWindow::set_sampling(const kernels::SamplerParams* sp, const int32_t* hist, int n) { p_->samp_on = sp != nullptr; if (sp) p_->sp = *sp; p_->hist = hist; p_->hist_len = n; }
void CpuWindow::set_token_mask(const uint32_t* w, int64_t n, int rows) { p_->mask = w; p_->mask_words = n; p_->mask_rows = rows; }
void CpuWindow::set_mrope(const int32_t* t) { p_->mrope = t; }

bool CpuWindow::run(int T, const int32_t* tokens, int64_t pos0, bool head, int32_t* out, std::string& err) {
    Impl& w = *p_;
    if (T < 1 || T > WMAX) return fail(err, "cpu window: window size out of range");
    if (pos0 < 0 || pos0 >= w.cells - T - 1) return fail(err, "cpu window: the window runs past the context");
    const double t0 = now_ms();
    w.pr = &w.pf[1]; w.tl = t0; w.headT = 0;
    w.lastT = T; w.lastTok.assign(tokens, tokens + T);
    if (w.ple_on) w.lastNorm.resize((size_t) T * HCD);
    w.keep_rec = T > 1;   // a window of several tokens may be kept in part: the recurrences' states as they are now, and what they take in
    if (w.keep_rec) {
        if (!w.Ssnap.m.p) { w.Ssnap.get((size_t) NGDN * HV * GS * GS); w.rec.resize((size_t) NGDN * (WMAX + 3) * (CONV + 2 * HV)); }
        w.team->run([&](int) { w.team->each(NGDN * 4, [&](int i) { const size_t n = (size_t) HV * GS * GS / 4; std::memcpy(w.Ssnap + (size_t) i * n, w.S + (size_t) i * n, 4 * n); }); });
        w.gsnap = w.phist;
    } else if (w.ple_on) w.gsnap = w.phist;
    if (!w.prepare(T, tokens, pos0, nullptr, w.ss->ple_prev, err)) return false;
    w.mark(0, K_EMBED);
    w.team->run([&](int id) { w.forward(id, T, pos0, head, w.ple_on ? w.lastNorm.data() : nullptr); });
    if (w.ple_on) w.phist = w.gsnap;   // (moved on by commit)
    if (head) {
        w.headT = T;
        const int mr = w.mask ? std::min(w.mask_rows, T) : 0;
        if (w.mask && (mr < 1 || w.mask_words < (w.n_vocab + 31) / 32)) return fail(err, "cpu token mask: invalid row count or vocabulary width");
        for (int t = 0; t < mr; ++t) if (core::mask_apply_row(w.lm + (size_t) t * w.n_vocab, w.n_vocab, w.mask + (int64_t) t * w.mask_words, w.mask_words) == 0) return fail(err, "cpu token mask: no allowed token");
        w.sample(T, out);
        for (int t = 0; t < mr; ++t) { const uint32_t* m = w.mask + (int64_t) t * w.mask_words; if (!core::mask_allows(m, w.mask_words, out[t])) out[t] = core::mask_argmax(w.lm + (size_t) t * w.n_vocab, w.n_vocab, m, w.mask_words); }
        w.mark(0, K_HEAD);
    }
    w.pr->tok += T; w.pr->wall += now_ms() - t0;
    return true;
}

bool CpuWindow::commit(int n, std::string& err) {
    Impl& w = *p_;
    if (n < 1 || n > w.lastT) return fail(err, "cpu window: commit count out of range");
    if (n < w.lastT) {   // the recurrences again from the kept state; K/V and indexer cells past the kept ones are written again before they are read
        w.team->run([&](int id) {
            Impl::thread_slot() = id;
            w.team->each(NGDN * 4, [&](int i) { const size_t k = (size_t) HV * GS * GS / 4; std::memcpy(w.S + (size_t) i * k, w.Ssnap + (size_t) i * k, 4 * k); });
            for (int g = 0; g < NGDN; ++g) w.gdn_again(g, n);
        });
    }
    for (int t = 0; t < n; ++t) {
        if (w.ple_on) { std::memmove(w.phist.data(), w.phist.data() + HCD, 4 * (size_t) (NH - 1) * HCD); std::memcpy(w.phist.data() + (size_t) (NH - 1) * HCD, w.lastNorm.data() + (size_t) t * HCD, 4 * (size_t) HCD); }
        w.ss->ple_prev[0] = w.ss->ple_prev[1]; w.ss->ple_prev[1] = w.lastTok[(size_t) t];
    }
    w.lastT = n;
    return true;
}

bool CpuWindow::prompt(const int64_t* tokens, int64_t n, int64_t pos0, const float* const* embd_rows, const std::function<bool(const float*, int64_t, int64_t, std::string&)>& on_chunk, std::string& err) {
    Impl& w = *p_;
    if (pos0 < 0 || pos0 + n > w.cells) return fail(err, "cpu window: the prompt runs past the context");
    w.headT = 0; w.lastT = 0; w.keep_rec = false;
    std::vector<int32_t> tk((size_t) w.TM);
    for (int64_t c = 0; c < n;) {
        const int64_t left = n - c;
        const int k = (int) (left <= w.TM ? left : left < 2 * (int64_t) w.TM ? (left + 1) / 2 : w.TM);   // no short group at the end
        for (int i = 0; i < k; ++i) tk[(size_t) i] = (int32_t) tokens[c + i];
        const double t0 = now_ms();
        w.pr = &w.pf[0]; w.tl = t0;
        if (!w.prepare(k, tk.data(), pos0 + c, embd_rows, w.ss->ple_prev, err)) return false;
        w.mark(0, K_EMBED);
        w.team->run([&](int id) { w.forward(id, k, pos0 + c, false, nullptr); });
        for (int i = std::max(0, k - 2); i < k; ++i) { w.ss->ple_prev[0] = w.ss->ple_prev[1]; w.ss->ple_prev[1] = tk[(size_t) i]; }
        w.pr->tok += k; w.pr->wall += now_ms() - t0;
        if (on_chunk && !on_chunk(nullptr, k, pos0 + c, err)) return false;
        c += k;
    }
    return true;
}

void CpuWindow::reset() {
    Impl& w = *p_;
    w.lastT = w.headT = 0;
    std::memset(w.S.p(), 0, 4 * (size_t) NGDN * HV * GS * GS);
    std::fill(w.ghist.begin(), w.ghist.end(), 0.0f); std::fill(w.phist.begin(), w.phist.end(), 0.0f);
    for (auto& c : w.kc) std::memset(c.tail, 0, 4 * 33 * (size_t) ID);
}

// the shared layout: a layer's state [(i * h_v + h) * 128 + j], its convolution history [channel][3]; the n-gram history [channel][9]
bool CpuWindow::checkpoint_save(core::ConversationCheckpoint& c, std::string&) {
    Impl& w = *p_;
    const size_t gs = (size_t) HV * GS * GS, hs = (size_t) CONV * 3, ts = 3 * (size_t) ID, b0 = c.ids.size() & 28u;
    c.gdn.resize((size_t) NGDN * (gs + hs) * 4);
    w.team->run([&](int) {
        w.team->each(NGDN, [&](int g) {
            float* d = (float*) c.gdn.data() + (size_t) g * (gs + hs); const float* H = w.ghist.data() + (size_t) g * hs;
            for (int h = 0; h < HV; ++h) { const float* M = w.S + ((size_t) g * HV + h) * GS * GS; for (int i = 0; i < GS; ++i) for (int j = 0; j < GS; ++j) d[((size_t) i * HV + h) * GS + j] = M[j * GS + i]; }
            for (int ch = 0; ch < CONV; ++ch) for (int k = 0; k < 3; ++k) d[gs + (size_t) ch * 3 + k] = H[(size_t) k * CONV + ch];
            uint32_t* u = (uint32_t*) d;   // (never save a value that is not finite: window.cpp)
            for (size_t k = 0; k < gs + hs; ++k) if ((u[k] & 0x7F800000u) == 0x7F800000u) u[k] = 0u;
        });
    });
    c.ple.resize(4 * (size_t) NH * HCD);
    for (int ch = 0; ch < HCD; ++ch) for (int r = 0; r < NH; ++r) ((float*) c.ple.data())[(size_t) ch * NH + r] = w.phist[(size_t) r * HCD + ch];
    c.tails.resize((size_t) NQSA * ts * 4); c.dead.resize((size_t) NQSA * ID * 4);
    for (size_t j = 0; j < (size_t) NQSA; ++j) { std::memcpy(c.tails.data() + j * ts * 4, w.kc[j].tail + b0 * ID, ts * 4); std::memcpy(c.dead.data() + j * ID * 4, w.kc[j].dead, ID * 4); }
    c.block_pos.assign((size_t) NQSA * sizeof(int32_t), 0);
    return true;
}
bool CpuWindow::checkpoint_restore(const core::ConversationCheckpoint& c, std::string& err) {
    Impl& w = *p_;
    const size_t gs = (size_t) HV * GS * GS, hs = (size_t) CONV * 3, ts = 3 * 4 * (size_t) ID, b0 = c.ids.size() & 28u;
    if (c.gdn.size() != (size_t) NGDN * (gs + hs) * 4 || c.ple.size() != 4 * (size_t) NH * HCD || (c.tails.size() != NQSA * ts && c.tails.size() != NQSA * ts / 3 * 4) || c.dead.size() != (size_t) NQSA * ID * 4)
        return fail(err, "cpu window: the checkpoint is not this engine's (sizes differ)");
    w.lastT = w.headT = 0;
    const auto fin = [](float v) { uint32_t u; std::memcpy(&u, &v, 4); return (u & 0x7F800000u) == 0x7F800000u ? 0.0f : v; };
    w.team->run([&](int) {
        w.team->each(NGDN, [&](int g) {
            const float* d = (const float*) c.gdn.data() + (size_t) g * (gs + hs); float* H = w.ghist.data() + (size_t) g * hs;
            for (int h = 0; h < HV; ++h) { float* M = w.S + ((size_t) g * HV + h) * GS * GS; for (int i = 0; i < GS; ++i) for (int j = 0; j < GS; ++j) M[j * GS + i] = fin(d[((size_t) i * HV + h) * GS + j]); }
            for (int ch = 0; ch < CONV; ++ch) for (int k = 0; k < 3; ++k) H[(size_t) k * CONV + ch] = fin(d[gs + (size_t) ch * 3 + k]);
        });
    });
    for (int ch = 0; ch < HCD; ++ch) for (int r = 0; r < NH; ++r) w.phist[(size_t) r * HCD + ch] = ((const float*) c.ple.data())[(size_t) ch * NH + r];
    const size_t ct = c.tails.size() / NQSA;
    for (size_t j = 0; j < (size_t) NQSA; ++j) { std::memset(w.kc[j].tail, 0, 32 * 4 * (size_t) ID); std::memcpy(w.kc[j].tail + b0 * ID, c.tails.data() + j * ct, ct); std::memcpy(w.kc[j].dead, c.dead.data() + j * ID * 4, ID * 4); }
    return true;
}

void CpuWindow::print_prof() {
    static const double peak = std::getenv("STRATA_CPU_PEAK_GMACS") ? std::atof(std::getenv("STRATA_CPU_PEAK_GMACS")) : 0.0;
    for (int i = 0; i < 2; ++i) {
        const Prof& q = p_->pf[i];
        if (q.tok == 0) continue;
        double mac = 0; for (double m : q.mac) mac += m;
        std::fprintf(stderr, "strata cpu %s: %lld tokens, %.1f tok/s, %.2f ms a token, %.0f GMAC/s", i ? "windows" : "prompt", (long long) q.tok, q.tok * 1e3 / q.wall, q.wall / q.tok, mac / q.wall / 1e6);
        if (peak > 0) std::fprintf(stderr, " = %.1f%% of %.0f", mac / q.wall / 1e4 / peak, peak);
        std::fprintf(stderr, "\n");
        for (int k = 0; k < K_N; ++k) if (q.ms[k] > 0) {
            std::fprintf(stderr, "  %-26s %7.3f ms a token %5.1f%%  %6.3f GMAC %5.0f GMAC/s", kind_name[k], q.ms[k] / q.tok, 100 * q.ms[k] / q.wall, q.mac[k] / q.tok / 1e9, q.mac[k] / q.ms[k] / 1e6);
            if (peak > 0) std::fprintf(stderr, " %5.1f%%", q.mac[k] / q.ms[k] / 1e4 / peak);
            std::fprintf(stderr, "\n");
        }
    }
}

}  // namespace strata::metal_engine

#else
namespace strata::metal_engine {
struct CpuWindow::Impl {};
CpuWindow::CpuWindow() = default;
CpuWindow::~CpuWindow() = default;
bool CpuWindow::init(const core::ModelGeometry&, core::SessionState&, const std::string&, int, int64_t, std::string& err) { err = "STRATA_CPU_ONLY=1 needs a CPU with AVX2, FMA and F16C"; return false; }
bool CpuWindow::ready() const { return false; }
int64_t CpuWindow::vocab() const { return 0; }
bool CpuWindow::run(int, const int32_t*, int64_t, bool, int32_t*, std::string&) { return false; }
bool CpuWindow::commit(int, std::string&) { return false; }
bool CpuWindow::prompt(const int64_t*, int64_t, int64_t, const float* const*, const std::function<bool(const float*, int64_t, int64_t, std::string&)>&, std::string&) { return false; }
void CpuWindow::reset() {}
bool CpuWindow::checkpoint_save(core::ConversationCheckpoint&, std::string&) { return false; }
bool CpuWindow::checkpoint_restore(const core::ConversationCheckpoint&, std::string&) { return false; }
const float* CpuWindow::logits(int) const { return nullptr; }
void CpuWindow::set_sampling(const kernels::SamplerParams*, const int32_t*, int) {}
void CpuWindow::set_token_mask(const uint32_t*, int64_t, int) {}
void CpuWindow::set_mrope(const int32_t*) {}
void CpuWindow::print_prof() {}
}  // namespace strata::metal_engine
#endif

namespace strata::metal_engine {
bool CpuWindow::wanted() {
    static const bool on = [] { const char* e = std::getenv("STRATA_CPU_ONLY"); return e != nullptr && std::atoi(e) > 0; }();
    return on;
}
}  // namespace strata::metal_engine
