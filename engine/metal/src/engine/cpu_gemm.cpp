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
// ---- 8 tokens side by side: a slot.  A block of M slots: the tokens' values in the order the kernel reads them, their sums, their scales
constexpr size_t SB = 2208;   // bytes a slot and block
constexpr int MS = 6;         // slots a call
AI void tr8p(const uint8_t* const* p, size_t at, __m256i* o, size_t step) {   // 32 bytes of 8 tokens -> 8 vectors of 4 bytes a token
#define PAIR(r, h) _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*) (p[r] + at + (h)))), _mm_loadu_si128((const __m128i*) (p[(r) + 4] + at + (h))), 1)
    for (int h = 0; h < 2; ++h, o += 4 * step) {
        const __m256i a = PAIR(0, 16 * h), b = PAIR(1, 16 * h), c = PAIR(2, 16 * h), d = PAIR(3, 16 * h);
        const __m256i x = _mm256_unpacklo_epi32(a, b), q = _mm256_unpackhi_epi32(a, b), y = _mm256_unpacklo_epi32(c, d), s = _mm256_unpackhi_epi32(c, d);
        _mm256_store_si256(o, _mm256_unpacklo_epi64(x, y)); _mm256_store_si256(o + step, _mm256_unpackhi_epi64(x, y));
        _mm256_store_si256(o + 2 * step, _mm256_unpacklo_epi64(q, s)); _mm256_store_si256(o + 3 * step, _mm256_unpackhi_epi64(q, s));
    }
#undef PAIR
}
static int slots_of(int left) { return left <= MS ? left : left < 2 * MS ? (left + 1) / 2 : MS; }   // of the next call
static void mix(const Act4* const* act, int n, int nb, uint8_t* out) {
    static const Act4 none[16] = {};
    const int S = (n + 7) / 8;
    for (int s = 0; s < S;) {
        const int M = slots_of(S - s);
        for (int b = 0; b < nb; ++b, out += SB * M)
            for (int m = 0; m < M; ++m) {
                const Act4* a[8]; const uint8_t* p[8];
                for (int i = 0; i < 8; ++i) { const int t = (s + m) * 8 + i; a[i] = (t < n ? act[t] : none) + b; p[i] = (const uint8_t*) a[i]->q; }
                __m256i* o = (__m256i*) out + m;
                for (int j = 0; j < 4; ++j, o += 16 * M) { tr8p(p, 64 * j, o, 2 * M); tr8p(p, 64 * j + 32, o + M, 2 * M); }
                for (int g = 0; g < 4; ++g) for (int i = 0; i < 8; ++i) ((int32_t*) (o + g * M))[i] = a[i]->bp[g];
                for (int i = 0; i < 8; ++i) ((float*) (o + 4 * M))[i] = a[i]->d;
            }
        s += M;
    }
}
// one block of one row (as in the file) by M slots
template <int M> AI void kers(const uint8_t* w, const uint8_t* act, float* res) {
    alignas(32) uint8_t q[4][2][32];
    const __m256i lo = _mm256_set1_epi8(15);
    for (int j = 0; j < 4; ++j) { const __m256i x = _mm256_loadu_si256((const __m256i*) (w + 16 + 32 * j)); _mm256_store_si256((__m256i*) q[j][0], _mm256_and_si256(x, lo)); _mm256_store_si256((__m256i*) q[j][1], _mm256_and_si256(_mm256_srli_epi16(x, 4), lo)); }
    uint16_t D[2]; memcpy(D, w, 4);
    const __m128i u = _mm_loadu_si128((const __m128i*) w), m6 = _mm_set1_epi8(0x3f), m4 = _mm_set1_epi8(15), m2 = _mm_set1_epi8(0x30);   // d dm | scales | mins | the high bits
    const __m128i top = _mm_and_si128(_mm_srli_epi32(u, 2), m2), u2 = _mm_shuffle_epi32(u, 0xff), hi4 = _mm_unpacklo_epi32(_mm_and_si128(u2, m4), _mm_and_si128(_mm_srli_epi32(u2, 4), m4));   // dwords: scales 4-7, mins 4-7
    const __m128i l6 = _mm_shuffle_epi32(_mm_and_si128(u, m6), 0x99), h6 = _mm_or_si128(hi4, _mm_shuffle_epi32(top, 0x99));   // dwords 1, 2: scales, mins
    const __m256i sm = _mm256_broadcastsi128_si256(_mm_unpacklo_epi32(l6, h6));   // bytes 0-7 the scales, 8-15 the mins
    const __m256i* a = (const __m256i*) act;
    __m256i is[M]; for (int m = 0; m < M; ++m) is[m] = _mm256_setzero_si256();
#pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
        __m256i s0[M], s1[M]; for (int m = 0; m < M; ++m) s0[m] = s1[m] = _mm256_setzero_si256();
#pragma clang loop unroll(full)
        for (int k = 0; k < 8; ++k, a += 2 * M) {
            const __m256i w0 = _mm256_castps_si256(_mm256_broadcast_ss((const float*) (q[j][0] + 4 * k))), w1 = _mm256_castps_si256(_mm256_broadcast_ss((const float*) (q[j][1] + 4 * k)));
#pragma clang loop unroll(full)
            for (int m = 0; m < M; ++m) { s0[m] = _mm256_add_epi16(s0[m], _mm256_maddubs_epi16(w0, a[m])); s1[m] = _mm256_add_epi16(s1[m], _mm256_maddubs_epi16(w1, a[M + m])); KEEP(s0[m]); KEEP(s1[m]); }
        }
        const __m256i c0 = _mm256_shuffle_epi8(sm, _mm256_set1_epi16((short) (0x8000 | 2 * j))), c1 = _mm256_shuffle_epi8(sm, _mm256_set1_epi16((short) (0x8000 | (2 * j + 1))));
        for (int m = 0; m < M; ++m) is[m] = _mm256_add_epi32(is[m], _mm256_add_epi32(_mm256_madd_epi16(s0[m], c0), _mm256_madd_epi16(s1[m], c1)));
    }
    const __m256 d = _mm256_set1_ps(_cvtsh_ss(D[0])), dm = _mm256_set1_ps(_cvtsh_ss(D[1]));
    __m256i g[4]; for (int i = 0; i < 4; ++i) g[i] = _mm256_shuffle_epi8(sm, _mm256_set1_epi32((int) (0x80008000u | (uint32_t) (8 + 2 * i) | (uint32_t) (9 + 2 * i) << 16)));
    for (int m = 0; m < M; ++m) {
        __m256i x = _mm256_setzero_si256(); for (int i = 0; i < 4; ++i) x = _mm256_add_epi32(x, _mm256_madd_epi16(g[i], a[i * M + m]));
        const __m256 v = _mm256_fmsub_ps(d, _mm256_cvtepi32_ps(is[m]), _mm256_mul_ps(dm, _mm256_cvtepi32_ps(x)));
        _mm256_store_ps(res + 8 * m, _mm256_fmadd_ps(v, _mm256_load_ps((const float*) (a + 4 * M + m)), _mm256_load_ps(res + 8 * m)));
    }
}
// R rows by M slots: res[row][slot].  A block of the tokens stays in L1 for all the rows; the rows of the next block, or of the next call (nx), are fetched meanwhile
template <int M> static void bands(const uint8_t* w, size_t rb, int R, int nb, const uint8_t* act, float* res, size_t rs, const uint8_t* nx) {
    for (int b = 0; b < nb; ++b, act += SB * M)
        for (int r = 0; r < R; ++r) {
            const uint8_t* x = w + r * rb + 144 * b, *p = b + 1 < nb ? x + 144 : nx ? nx + r * rb : nullptr;
            if (p) { _mm_prefetch((const char*) p, _MM_HINT_T0); _mm_prefetch((const char*) p + 64, _MM_HINT_T0); _mm_prefetch((const char*) p + 128, _MM_HINT_T0); }
            kers<M>(x, act, res + r * rs);
        }
}
// w's R rows by the n tokens of act (mix): res[row][token]
static void slots(const uint8_t* w, size_t rb, int R, int nb, const uint8_t* act, int n, float* res, const uint8_t* nx) {
    const int S = (n + 7) / 8; const size_t rs = (size_t) S * 8;
    std::memset(res, 0, rs * R * 4);
    for (int s = 0; s < S;) {
        const int M = slots_of(S - s); const uint8_t* a = act + SB * nb * s; float* o = res + 8 * s; const uint8_t* x = s == 0 ? nx : nullptr;
        switch (M) { case 6: bands<6>(w, rb, R, nb, a, o, rs, x); break; case 5: bands<5>(w, rb, R, nb, a, o, rs, x); break; case 4: bands<4>(w, rb, R, nb, a, o, rs, x); break; case 3: bands<3>(w, rb, R, nb, a, o, rs, x); break; case 2: bands<2>(w, rb, R, nb, a, o, rs, x); break; default: bands<1>(w, rb, R, nb, a, o, rs, x); }
        s += M;
    }
}
AI void tr8f(__m256* v) {   // 8 x 8
    __m256 t[8], u[8];
    for (int i = 0; i < 4; ++i) { t[2 * i] = _mm256_unpacklo_ps(v[2 * i], v[2 * i + 1]); t[2 * i + 1] = _mm256_unpackhi_ps(v[2 * i], v[2 * i + 1]); }
    for (int i = 0; i < 2; ++i) for (int k = 0; k < 2; ++k) { u[4 * i + 2 * k] = _mm256_shuffle_ps(t[4 * i + k], t[4 * i + 2 + k], 0x44); u[4 * i + 2 * k + 1] = _mm256_shuffle_ps(t[4 * i + k], t[4 * i + 2 + k], 0xee); }
    for (int i = 0; i < 4; ++i) { v[i] = _mm256_permute2f128_ps(u[i], u[i + 4], 0x20); v[i + 4] = _mm256_permute2f128_ps(u[i], u[i + 4], 0x31); }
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
// how many of an expert's n tokens go in slots; the others go one by one, 8 rows at once (few tokens would leave most of a slot empty)
static int wide_of(int n) { return n <= 12 ? 0 : (n - 1) % 8 < 4 ? n / 8 * 8 : n; }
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
    sl_.assign(1, 0); for (int g = 0; g < ng; ++g) sl_.push_back(sl_.back() + (wide_of(n(g)) + 7) / 8);
    hm_.resize(std::max(hm_.size(), (size_t) sl_.back() * nbh_ * SB + 32));
    for (int g = 0; g < ng; ++g) {
        const int cut = std::clamp((int) ((3 + n(g)) / lim + 0.99), 1, F_ / 32);
        for (int c = 0; c < cut; ++c) un_.push_back({g, F_ * c / cut / 32 * 32, c + 1 == cut ? F_ : F_ * (c + 1) / cut / 32 * 32, cut});
        left_[(size_t) g].store(cut, std::memory_order_relaxed);
    }
    std::stable_sort(un_.begin(), un_.end(), [&](const Unit& a, const Unit& b) { return (3 + n(a.g)) * (a.hi - a.lo) > (3 + n(b.g)) * (b.hi - b.lo); });
    // experts with few tokens wait for RAM, the others compute: the former spread evenly among the latter, so that the threads do not all read at once
    const auto few = [&](const Unit& q) { return wide_of(n(q.g)) == 0; };
    const auto cost = [&](const Unit& q) { return (double) (3 + n(q.g)) * (q.hi - q.lo); };
    std::vector<Unit> part[2], mixed;
    double all[2] = {}, done[2] = {};
    for (const Unit& q : un_) { part[few(q)].push_back(q); all[few(q)] += cost(q); }
    for (size_t at[2] = {}; at[0] < part[0].size() || at[1] < part[1].size();) {
        const int k = at[0] == part[0].size() || (at[1] < part[1].size() && done[1] * all[0] < done[0] * all[1]);
        done[k] += cost(part[k][at[k]]);
        mixed.push_back(part[k][at[k]++]);
    }
    un_.swap(mixed);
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
    static thread_local std::vector<uint8_t> mb;
    xf.resize((size_t) N_);
    static thread_local std::vector<uint8_t> q8;
    q8.resize(std::max(f_.act_bytes, f_.h_bytes) + 64);
    Act4* act = (Act4*) act_.data();
    Act4* hq = (Act4*) hq_.data();
    uint8_t* hm = (uint8_t*) (((uintptr_t) hm_.data() + 31) & ~(uintptr_t) 31);
    for (int t; (t = qa_++) < T_;) {
        for (int k = 0; k < N_; k += 8) _mm256_storeu_ps(xf.data() + k, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (x_ + (size_t) t * N_ + k))));
        kernels::cpu::native_quant_act(f_, xf.data(), q8.data());
        prep4(q8.data(), nba_, act + (size_t) t * nba_);
    }
    barrier();
    for (int u = qu_++, un; u < (int) un_.size(); u = un) {
        un = qu_++;   // (its first rows are fetched during the last ones of this)
        const Unit U = un_[(size_t) u];
        const uint8_t* then = un < (int) un_.size() ? L_.gate + (size_t) exp_[(size_t) un_[(size_t) un].g] * gs_ + (size_t) un_[(size_t) un].lo * f_.gu_row : nullptr;
        const int a = start_[(size_t) U.g], n = start_[(size_t) U.g + 1] - a;
        const size_t e = (size_t) exp_[(size_t) U.g];
        aq.resize((size_t) n); tg.resize((size_t) n * STRIP); tu.resize((size_t) n * STRIP);
        for (int k = 0; k < n; ++k) aq[(size_t) k] = act + (size_t) (ent_[(size_t) (a + k)] / K_) * nba_;
        const int nw = wide_of(n);
        if (nw) {
            const size_t S = (size_t) (nw + 7) / 8;
            mb.resize(S * nba_ * SB + 2 * S * 8 * STRIP * 4 + 64);
            uint8_t* ma = (uint8_t*) (((uintptr_t) mb.data() + 31) & ~(uintptr_t) 31);
            float *G = (float*) (ma + S * nba_ * SB), *Q = G + S * 8 * STRIP;
            mix(aq.data(), nw, nba_, ma);
            const uint8_t *wg = L_.gate + e * gs_, *wu = L_.up + e * gs_;
            for (int r = U.lo; r < U.hi; r += STRIP) {
                const int m = std::min(U.hi - r, STRIP);
                slots(wg + (size_t) r * f_.gu_row, f_.gu_row, m, nba_, ma, nw, G, wu + (size_t) r * f_.gu_row);
                slots(wu + (size_t) r * f_.gu_row, f_.gu_row, m, nba_, ma, nw, Q, r + STRIP < U.hi ? wg + (size_t) (r + STRIP) * f_.gu_row : then);
                const __m256 one = _mm256_set1_ps(1.f);
                for (size_t s = 0; s < S; ++s) for (int j = 0; j < m; j += 8) {
                    __m256 v[8];
                    for (int i = 0; i < 8; ++i) { const size_t at = ((size_t) (j + i) * S + s) * 8; const __m256 g = _mm256_load_ps(G + at);
                        v[i] = _mm256_mul_ps(_mm256_div_ps(g, _mm256_add_ps(one, exp8(_mm256_sub_ps(_mm256_setzero_ps(), g)))), _mm256_load_ps(Q + at)); }
                    tr8f(v);
                    for (int i = 0; i < std::min(8, nw - (int) s * 8); ++i) _mm256_storeu_ps(h_.data() + (size_t) (a + (int) s * 8 + i) * F_ + r + j, v[i]);
                }
            }
        }
        if (nw < n) for (int r = U.lo; r < U.hi; r += STRIP) {
            const int m = std::min(U.hi - r, STRIP);
            for (int w = 0; w < 2; ++w) {
                float* to = w ? tu.data() : tg.data();
                const uint8_t* src = (w ? L_.up : L_.gate) + e * gs_;
                for (int j = 0; j < m; j += 8) {
                    pack4(src + (size_t) (r + j) * f_.gu_row, f_.gu_row, nba_, buf);
                    rows4(buf, nba_, aq.data() + nw, n - nw, r + j + 8 < U.hi && nw == 0 ? src + (size_t) (r + j + 8) * f_.gu_row : nullptr, f_.gu_row, [&](int q, __m256 y) __attribute__((always_inline)) { _mm256_storeu_ps(to + (size_t) q * STRIP + j, y); });
                }
            }
            const __m256 one = _mm256_set1_ps(1.f);
            for (int k = 0; k < n - nw; ++k) {
                float* h = h_.data() + (size_t) (a + nw + k) * F_ + r;
                for (int j = 0; j < m; j += 8) {
                    const __m256 g = _mm256_loadu_ps(tg.data() + (size_t) k * STRIP + j);
                    _mm256_storeu_ps(h + j, _mm256_mul_ps(_mm256_div_ps(g, _mm256_add_ps(one, exp8(_mm256_sub_ps(_mm256_setzero_ps(), g)))), _mm256_loadu_ps(tu.data() + (size_t) k * STRIP + j)));
                }
            }
        }
        if (left_[(size_t) U.g].fetch_sub(1, std::memory_order_acq_rel) == 1) {   // the expert's last range: its h is whole
            for (int k = 0; k < n; ++k) {
                kernels::cpu::native_quant_h(f_, h_.data() + (size_t) (a + k) * F_, q8.data());
                prep4(q8.data(), nbh_, hq + (size_t) (a + k) * nbh_);
            }
            if (nw) { for (int k = 0; k < nw; ++k) aq[(size_t) k] = hq + (size_t) (a + k) * nbh_; mix(aq.data(), nw, nbh_, hm + (size_t) sl_[(size_t) U.g] * nbh_ * SB); }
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
            const int nw = wide_of(n);
            if (nw) {
                const size_t S = (size_t) (nw + 7) / 8;
                mb.resize(S * 8 * STRIP * 4 + 64);
                float* G = (float*) (((uintptr_t) mb.data() + 31) & ~(uintptr_t) 31);
                slots(src + (size_t) r * f_.d_row, f_.d_row, m, nbh_, hm + (size_t) sl_[(size_t) g] * nbh_ * SB, nw, G, g + 1 < ng ? L_.down + (size_t) exp_[(size_t) g + 1] * ds_ + (size_t) r * f_.d_row : nullptr);
                for (size_t s = 0; s < S; ++s) for (int j = 0; j < m; j += 8) {
                    __m256 v[8]; for (int i = 0; i < 8; ++i) v[i] = _mm256_load_ps(G + ((size_t) (j + i) * S + s) * 8);
                    tr8f(v);
                    for (int q = 0; q < std::min(8, nw - (int) s * 8); ++q) { const int i = ent_[(size_t) a + s * 8 + (size_t) q]; float* d = o + (size_t) (i / K_) * STRIP + j; _mm256_store_ps(d, _mm256_fmadd_ps(v[q], _mm256_broadcast_ss(w_ + i), _mm256_load_ps(d))); }
                }
                if (nw == n) continue;
            }
            aq.resize((size_t) n);
            for (int k = 0; k < n; ++k) aq[(size_t) k] = hq + (size_t) (a + k) * nbh_;
            for (int j = 0; j < m; j += 8) {
                pack4(src + (size_t) (r + j) * f_.d_row, f_.d_row, nbh_, buf);
                rows4(buf, nbh_, aq.data() + nw, n - nw, j + 8 < m && nw == 0 ? src + (size_t) (r + j + 8) * f_.d_row : nullptr, f_.d_row, [&](int q, __m256 y) __attribute__((always_inline)) {
                    const int i = ent_[(size_t) (a + nw + q)];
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
