// see cpu_gemm.hpp
#include "cpu_gemm.hpp"

#include <algorithm>
#include <cstring>

#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
#include <immintrin.h>

namespace strata::metal_engine {
namespace {
#define AI static inline __attribute__((always_inline))
#define KEEP(x) asm("" : "+x"(x))   // keeps the compiler from regrouping the sums (it then runs out of registers)
// ---- Q4_K
struct Act4 { int8_t q[256]; int32_t bp[4]; float d; float pad[3]; };              // one 256-value block of one token
struct alignas(32) Pk4 { uint8_t q[4][8][32]; int32_t sc[8][8]; int32_t mn[4][8]; float d[8], dm[8]; };   // one block of 8 rows
static void prep4(const uint8_t* a, int nb, Act4* o) {   // from Q8_K (d, qs, bsums)
    for (int i = 0; i < nb; ++i, a += 292) { memcpy(&o[i].d, a, 4); memcpy(o[i].q, a + 4, 256); int16_t b[16]; memcpy(b, a + 260, 32);
        for (int j = 0; j < 4; ++j) o[i].bp[j] = (int32_t) ((uint32_t) (uint16_t) (b[4 * j] + b[4 * j + 1]) | (uint32_t) (uint16_t) (b[4 * j + 2] + b[4 * j + 3]) << 16); }
}
AI void tr8(const uint8_t* w, size_t rb, __m256i* o) {   // 32 bytes of 8 rows -> 8 vectors of 4 bytes a row
#define PAIR(r, h) _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*) (w + (r) * rb + (h)))), _mm_loadu_si128((const __m128i*) (w + ((r) + 4) * rb + (h))), 1)
    for (int h = 0; h < 2; ++h) {
        const __m256i a = PAIR(0, 16 * h), b = PAIR(1, 16 * h), c = PAIR(2, 16 * h), d = PAIR(3, 16 * h);
        const __m256i p = _mm256_unpacklo_epi32(a, b), q = _mm256_unpackhi_epi32(a, b), r = _mm256_unpacklo_epi32(c, d), s = _mm256_unpackhi_epi32(c, d);
        _mm256_store_si256(o + 4 * h, _mm256_unpacklo_epi64(p, r)); _mm256_store_si256(o + 4 * h + 1, _mm256_unpackhi_epi64(p, r));
        _mm256_store_si256(o + 4 * h + 2, _mm256_unpacklo_epi64(q, s)); _mm256_store_si256(o + 4 * h + 3, _mm256_unpackhi_epi64(q, s));
    }
#undef PAIR
}
AI void pack4_block(const uint8_t* w, size_t rb, Pk4* o) {   // one block of 8 rows
    for (int j = 0; j < 4; ++j) tr8(w + 16 + 32 * j, rb, (__m256i*) o->q[j]);
    alignas(32) uint32_t h[4][8];
    for (int r = 0; r < 8; ++r) { const uint8_t* x = w + r * rb; for (int k = 0; k < 4; ++k) memcpy(&h[k][r], x + 4 * k, 4); }
    const __m256i D = _mm256_load_si256((const __m256i*) h[0]), u0 = _mm256_load_si256((const __m256i*) h[1]), u1 = _mm256_load_si256((const __m256i*) h[2]), u2 = _mm256_load_si256((const __m256i*) h[3]);
    const __m256i m6 = _mm256_set1_epi32(0x3f3f3f3f), m4 = _mm256_set1_epi32(0x0f0f0f0f), m2 = _mm256_set1_epi32(0x30303030);
    const __m256i s[2] = {_mm256_and_si256(u0, m6), _mm256_or_si256(_mm256_and_si256(u2, m4), _mm256_and_si256(_mm256_srli_epi32(u0, 2), m2))};
    const __m256i n[2] = {_mm256_and_si256(u1, m6), _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(u2, 4), m4), _mm256_and_si256(_mm256_srli_epi32(u1, 2), m2))};
    for (int g = 0; g < 2; ++g) {
        for (int k = 0; k < 4; ++k) { const char c = (char) k, z = (char) 0x80;   // byte k of every row, twice as 16 bits
            _mm256_store_si256((__m256i*) o->sc[4 * g + k], _mm256_shuffle_epi8(s[g], _mm256_setr_epi8(c, z, c, z, c + 4, z, c + 4, z, c + 8, z, c + 8, z, c + 12, z, c + 12, z, c, z, c, z, c + 4, z, c + 4, z, c + 8, z, c + 8, z, c + 12, z, c + 12, z))); }
        const char z = (char) 0x80;
        _mm256_store_si256((__m256i*) o->mn[2 * g], _mm256_shuffle_epi8(n[g], _mm256_setr_epi8(0, z, 1, z, 4, z, 5, z, 8, z, 9, z, 12, z, 13, z, 0, z, 1, z, 4, z, 5, z, 8, z, 9, z, 12, z, 13, z)));
        _mm256_store_si256((__m256i*) o->mn[2 * g + 1], _mm256_shuffle_epi8(n[g], _mm256_setr_epi8(2, z, 3, z, 6, z, 7, z, 10, z, 11, z, 14, z, 15, z, 2, z, 3, z, 6, z, 7, z, 10, z, 11, z, 14, z, 15, z)));
    }
    const __m256i pk = _mm256_permute4x64_epi64(_mm256_shuffle_epi8(D, _mm256_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15, 0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15)), 0xd8);
    _mm256_store_ps(o->d, _mm256_cvtph_ps(_mm256_castsi256_si128(pk))); _mm256_store_ps(o->dm, _mm256_cvtph_ps(_mm256_extracti128_si256(pk, 1)));
}
static void pack4(const uint8_t* w, size_t rb, int nb, Pk4* o) {
    for (int b = 0; b < nb; ++b, w += 144) {
        pack4_block(w, rb, o + b);
    }
}
// next: the 8 rows after these (or null), fetched meanwhile: a core has only a dozen reads under way, so asking for them all at once would stall it
template <int T> AI void ker4(const Pk4* p, int nb, const Act4* const* act, __m256* res, const uint8_t* next, size_t rb) {
    __m256 acc[T]; for (int t = 0; t < T; ++t) acc[t] = _mm256_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        __m256i is[T]; for (int t = 0; t < T; ++t) is[t] = _mm256_setzero_si256();
        for (int j = 0; j < 4; ++j) {
            __m256i s0[T], s1[T]; for (int t = 0; t < T; ++t) s0[t] = s1[t] = _mm256_setzero_si256();
            if (next) for (int r = 2 * j; r < 2 * j + 2; ++r) for (int c = 0; c < 144; c += 64) _mm_prefetch((const char*) next + r * rb + 144 * b + c, _MM_HINT_T0);
#pragma clang loop unroll(full)
            for (int k = 0; k < 8; ++k) {
                const __m256i q = _mm256_load_si256((const __m256i*) p[b].q[j][k]), lo = _mm256_set1_epi8(15), w0 = _mm256_and_si256(q, lo), w1 = _mm256_and_si256(_mm256_srli_epi16(q, 4), lo);
#pragma clang loop unroll(full)
                for (int t = 0; t < T; ++t) { const int8_t* a = act[t][b].q + 64 * j + 4 * k;
                    s0[t] = _mm256_add_epi16(s0[t], _mm256_maddubs_epi16(w0, _mm256_castps_si256(_mm256_broadcast_ss((const float*) a))));
                    s1[t] = _mm256_add_epi16(s1[t], _mm256_maddubs_epi16(w1, _mm256_castps_si256(_mm256_broadcast_ss((const float*) (a + 32))))); KEEP(s0[t]); KEEP(s1[t]); }
            }
            const __m256i c0 = _mm256_load_si256((const __m256i*) p[b].sc[2 * j]), c1 = _mm256_load_si256((const __m256i*) p[b].sc[2 * j + 1]);
            for (int t = 0; t < T; ++t) is[t] = _mm256_add_epi32(is[t], _mm256_add_epi32(_mm256_madd_epi16(s0[t], c0), _mm256_madd_epi16(s1[t], c1)));
        }
        for (int t = 0; t < T; ++t) {
            __m256i m = _mm256_setzero_si256(); for (int g = 0; g < 4; ++g) m = _mm256_add_epi32(m, _mm256_madd_epi16(_mm256_load_si256((const __m256i*) p[b].mn[g]), _mm256_castps_si256(_mm256_broadcast_ss((const float*) &act[t][b].bp[g]))));
            const __m256 v = _mm256_fmsub_ps(_mm256_load_ps(p[b].d), _mm256_cvtepi32_ps(is[t]), _mm256_mul_ps(_mm256_load_ps(p[b].dm), _mm256_cvtepi32_ps(m)));
            acc[t] = _mm256_fmadd_ps(v, _mm256_broadcast_ss(&act[t][b].d), acc[t]);
        }
    }
    for (int t = 0; t < T; ++t) res[t] = acc[t];
}
// f(token, 8 results) for every token of 8 rows
template <class Fn> AI void rows4(const Pk4* p, int nb, const Act4* const* act, int n, const uint8_t* next, size_t rb, Fn&& f) {
    __m256 r[6];
    for (int t = 0; t < n;) {
        const int l = n - t, k = l >= 12 || l == 6 ? 6 : l > 6 ? (l + 1) / 2 : l;   // never a token on its own but the only one
        switch (k) { case 6: ker4<6>(p, nb, act + t, r, t ? nullptr : next, rb); break; case 5: ker4<5>(p, nb, act + t, r, t ? nullptr : next, rb); break; case 4: ker4<4>(p, nb, act + t, r, t ? nullptr : next, rb); break; case 3: ker4<3>(p, nb, act + t, r, t ? nullptr : next, rb); break; case 2: ker4<2>(p, nb, act + t, r, t ? nullptr : next, rb); break; default: ker4<1>(p, nb, act + t, r, t ? nullptr : next, rb); }
        for (int i = 0; i < k; ++i) f(t + i, r[i]);
        t += k;
    }
}
AI __m256 exp8(__m256 x) {
    x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.f)), _mm256_set1_ps(88.f));
    const __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504f)), 8);
    x = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375f), x);
    x = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.12194440e-4f), x);
    __m256 p = _mm256_set1_ps(1.9875691500e-4f);
    for (float c : {1.3981999507e-3f, 8.3334519073e-3f, 4.1665795894e-2f, 1.6666665459e-1f, 5.0000001201e-1f, 1.f, 1.f}) p = _mm256_fmadd_ps(p, x, _mm256_set1_ps(c));
    return _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(p), _mm256_slli_epi32(_mm256_cvtps_epi32(n), 23)));
}
constexpr int STRIP = 64;   // rows of down a thread sums over all experts
}  // namespace

bool CpuGemm::supported(int gu_type, int d_type, int n_embd, int n_ff) {
    return gu_type == 12 && d_type == 12 && n_embd % 256 == 0 && n_ff % 256 == 0 && n_embd <= 4096 && n_ff <= 4096;
}

void CpuGemm::init(const kernels::cpu::NativeFmt& f, int topk, int max_tok) {
    f_ = f;
    N_ = (int) f.n_embd; F_ = (int) f.n_ff; K_ = topk; M_ = max_tok;
    nba_ = N_ / 256; nbh_ = F_ / 256;
    gs_ = f.gu_row * (size_t) F_;
    ds_ = f.d_row * (size_t) N_;
    act_.resize((size_t) M_ * nba_ * sizeof(Act4));
    hq_.resize((size_t) M_ * K_ * nbh_ * sizeof(Act4));
    h_.resize((size_t) M_ * K_ * F_);
    ent_.resize((size_t) M_ * K_);
    left_ = std::vector<std::atomic<int>>(4096);
}

void CpuGemm::begin(const Layer& L, int T, const uint16_t* x, const int32_t* ids, const float* w, uint16_t* out, int nth) {
    L_ = L; T_ = T; x_ = x; ids_ = ids; w_ = w; out_ = out; nth_ = nth;
    int ne = 0;
    for (int i = 0; i < T * K_; ++i) ne = std::max(ne, ids[i] + 1);
    std::vector<int> cnt((size_t) ne + 1, 0);
    for (int i = 0; i < T * K_; ++i) if (ids[i] >= 0) ++cnt[(size_t) ids[i]];
    start_.assign(1, 0);
    exp_.clear();
    std::vector<int> at((size_t) ne, 0);
    for (int e = 0; e < ne; ++e) if (cnt[(size_t) e]) { at[(size_t) e] = start_.back(); exp_.push_back(e); start_.push_back(start_.back() + cnt[(size_t) e]); }
    for (int i = 0; i < T * K_; ++i) if (ids[i] >= 0) ent_[(size_t) at[(size_t) ids[i]]++] = i;
    // units of about the same work: reading an expert's weights costs about as much as 3 tokens; the large ones first
    const int ng = (int) exp_.size();
    const auto n = [this](int g) { return start_[(size_t) g + 1] - start_[(size_t) g]; };
    const double lim = (3.0 * ng + start_.back()) / (nth * 8);
    un_.clear();
    for (int g = 0; g < ng; ++g) {
        const int cut = std::clamp((int) ((3 + n(g)) / lim + 0.99), 1, F_ / 32);
        for (int c = 0; c < cut; ++c) un_.push_back({g, F_ * c / cut / 32 * 32, c + 1 == cut ? F_ : F_ * (c + 1) / cut / 32 * 32, cut});
        left_[(size_t) g].store(cut, std::memory_order_relaxed);
    }
    std::stable_sort(un_.begin(), un_.end(), [&](const Unit& a, const Unit& b) { return (3 + n(a.g)) * (a.hi - a.lo) > (3 + n(b.g)) * (b.hi - b.lo); });
    qa_ = qu_ = qd_ = bc_ = 0;
}

void CpuGemm::barrier() {
    const int g = bg_.load(std::memory_order_acquire);
    if (bc_.fetch_add(1, std::memory_order_acq_rel) + 1 == nth_) { bc_.store(0, std::memory_order_relaxed); bg_.store(g + 1, std::memory_order_release); }
    else while (bg_.load(std::memory_order_acquire) == g) _mm_pause();
}

void CpuGemm::work(int) {
    alignas(32) Pk4 buf[16];
    static thread_local std::vector<const Act4*> aq;
    static thread_local std::vector<float> tg, tu, xf;
    xf.resize((size_t) N_);
    static thread_local std::vector<uint8_t> q8;
    q8.resize(std::max(f_.act_bytes, f_.h_bytes) + 64);
    Act4* act = (Act4*) act_.data();
    Act4* hq = (Act4*) hq_.data();
    for (int t; (t = qa_++) < T_;) {
        for (int k = 0; k < N_; k += 8) _mm256_storeu_ps(xf.data() + k, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (x_ + (size_t) t * N_ + k))));
        kernels::cpu::native_quant_act(f_, xf.data(), q8.data());
        prep4(q8.data(), nba_, act + (size_t) t * nba_);
    }
    barrier();
    for (int u; (u = qu_++) < (int) un_.size();) {
        const Unit U = un_[(size_t) u];
        const int a = start_[(size_t) U.g], n = start_[(size_t) U.g + 1] - a;
        const size_t e = (size_t) exp_[(size_t) U.g];
        aq.resize((size_t) n); tg.resize((size_t) n * STRIP); tu.resize((size_t) n * STRIP);
        for (int k = 0; k < n; ++k) aq[(size_t) k] = act + (size_t) (ent_[(size_t) (a + k)] / K_) * nba_;
        for (int r = U.lo; r < U.hi; r += STRIP) {
            const int m = std::min(U.hi - r, STRIP);
            for (int w = 0; w < 2; ++w) {
                float* to = w ? tu.data() : tg.data();
                const uint8_t* src = (w ? L_.up : L_.gate) + e * gs_;
                for (int j = 0; j < m; j += 8) {
                    pack4(src + (size_t) (r + j) * f_.gu_row, f_.gu_row, nba_, buf);
                    rows4(buf, nba_, aq.data(), n, r + j + 8 < U.hi ? src + (size_t) (r + j + 8) * f_.gu_row : nullptr, f_.gu_row, [&](int q, __m256 y) __attribute__((always_inline)) { _mm256_storeu_ps(to + (size_t) q * STRIP + j, y); });
                }
            }
            const __m256 one = _mm256_set1_ps(1.f);
            for (int k = 0; k < n; ++k) {
                float* h = h_.data() + (size_t) (a + k) * F_ + r;
                for (int j = 0; j < m; j += 8) {
                    const __m256 g = _mm256_loadu_ps(tg.data() + (size_t) k * STRIP + j);
                    _mm256_storeu_ps(h + j, _mm256_mul_ps(_mm256_div_ps(g, _mm256_add_ps(one, exp8(_mm256_sub_ps(_mm256_setzero_ps(), g)))), _mm256_loadu_ps(tu.data() + (size_t) k * STRIP + j)));
                }
            }
        }
        if (left_[(size_t) U.g].fetch_sub(1, std::memory_order_acq_rel) == 1)   // the expert's last range: its h is whole
            for (int k = 0; k < n; ++k) {
                kernels::cpu::native_quant_h(f_, h_.data() + (size_t) (a + k) * F_, q8.data());
                prep4(q8.data(), nbh_, hq + (size_t) (a + k) * nbh_);
            }
    }
    barrier();
    // a thread takes a strip of output rows and sums it over the experts in their order: no two threads write one value, and the same bits
    // come out whatever the thread count
    tg.resize((size_t) T_ * STRIP + 16);
    float* o = (float*) (((uintptr_t) tg.data() + 31) & ~(uintptr_t) 31);
    const int ng = (int) exp_.size();
    for (int s; (s = qd_++) < (N_ + STRIP - 1) / STRIP;) {
        const int r = s * STRIP, m = std::min(N_ - r, STRIP);
        std::memset(o, 0, (size_t) T_ * STRIP * 4);
        for (int g = 0; g < ng; ++g) {
            const int a = start_[(size_t) g], n = start_[(size_t) g + 1] - a;
            const uint8_t* src = L_.down + (size_t) exp_[(size_t) g] * ds_;
            aq.resize((size_t) n);
            for (int k = 0; k < n; ++k) aq[(size_t) k] = hq + (size_t) (a + k) * nbh_;
            for (int j = 0; j < m; j += 8) {
                pack4(src + (size_t) (r + j) * f_.d_row, f_.d_row, nbh_, buf);
                rows4(buf, nbh_, aq.data(), n, j + 8 < m ? src + (size_t) (r + j + 8) * f_.d_row : nullptr, f_.d_row, [&](int q, __m256 y) __attribute__((always_inline)) {
                    const int i = ent_[(size_t) (a + q)];
                    float* d = o + (size_t) (i / K_) * STRIP + j;
                    _mm256_store_ps(d, _mm256_fmadd_ps(y, _mm256_broadcast_ss(w_ + i), _mm256_load_ps(d)));
                });
            }
        }
        const __m256 top = _mm256_set1_ps(65504.f), low = _mm256_set1_ps(-65504.f);
        for (int t = 0; t < T_; ++t)
            for (int j = 0; j < m; j += 8)
                _mm_storeu_si128((__m128i*) (out_ + (size_t) t * N_ + r + j), _mm256_cvtps_ph(_mm256_max_ps(low, _mm256_min_ps(top, _mm256_load_ps(o + (size_t) t * STRIP + j))), 0));
    }
}

}  // namespace strata::metal_engine
#else
namespace strata::metal_engine {
bool CpuGemm::supported(int, int, int, int) { return false; }
void CpuGemm::init(const kernels::cpu::NativeFmt&, int, int) {}
void CpuGemm::begin(const Layer&, int, const uint16_t*, const int32_t*, const float*, uint16_t*, int) {}
void CpuGemm::work(int) {}
}  // namespace strata::metal_engine
#endif
