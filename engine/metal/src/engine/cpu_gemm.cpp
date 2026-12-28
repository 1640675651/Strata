// see cpu_gemm.hpp
#include "cpu_gemm.hpp"

#include <type_traits>
#include <algorithm>
#include <cstring>

#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
#include <immintrin.h>

namespace strata::metal_engine {
namespace {
#define AI static inline __attribute__((always_inline))
#define KEEP(x) asm("" : "+x"(x))   // keeps the compiler from regrouping the sums (it then runs out of registers)
// ---- Q4_K
struct Act4 { int8_t q[256]; int32_t bp[4]; int16_t b16[16]; float d; float pad[3]; };   // one 256-value block of one token: values, their sums by 32 and by 16
struct alignas(32) Pk4 { uint8_t q[4][8][32]; int32_t sc[8][8]; int32_t mn[4][8]; float d[8], dm[8]; };   // one block of 8 rows
static void prep4(const uint8_t* a, int nb, Act4* o) {   // from Q8_K (d, qs, bsums)
    for (int i = 0; i < nb; ++i, a += 292) { memcpy(&o[i].d, a, 4); memcpy(o[i].q, a + 4, 256); int16_t b[16]; memcpy(b, a + 260, 32); memcpy(o[i].b16, b, 32);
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
AI void head4(const uint8_t* w, size_t rb, int32_t (*sc)[8], int32_t (*mn)[8], float* d, float* dm) {   // the scales, minima and floats of 8 rows' blocks (Q4_K, Q5_K)
    alignas(32) uint32_t h[4][8];
    for (int r = 0; r < 8; ++r) { const uint8_t* x = w + r * rb; for (int k = 0; k < 4; ++k) memcpy(&h[k][r], x + 4 * k, 4); }
    const __m256i D = _mm256_load_si256((const __m256i*) h[0]), u0 = _mm256_load_si256((const __m256i*) h[1]), u1 = _mm256_load_si256((const __m256i*) h[2]), u2 = _mm256_load_si256((const __m256i*) h[3]);
    const __m256i m6 = _mm256_set1_epi32(0x3f3f3f3f), m4 = _mm256_set1_epi32(0x0f0f0f0f), m2 = _mm256_set1_epi32(0x30303030);
    const __m256i s[2] = {_mm256_and_si256(u0, m6), _mm256_or_si256(_mm256_and_si256(u2, m4), _mm256_and_si256(_mm256_srli_epi32(u0, 2), m2))};
    const __m256i n[2] = {_mm256_and_si256(u1, m6), _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(u2, 4), m4), _mm256_and_si256(_mm256_srli_epi32(u1, 2), m2))};
    for (int g = 0; g < 2; ++g) {
        for (int k = 0; k < 4; ++k) { const char c = (char) k, z = (char) 0x80;   // byte k of every row, twice as 16 bits
            _mm256_store_si256((__m256i*) sc[4 * g + k], _mm256_shuffle_epi8(s[g], _mm256_setr_epi8(c, z, c, z, c + 4, z, c + 4, z, c + 8, z, c + 8, z, c + 12, z, c + 12, z, c, z, c, z, c + 4, z, c + 4, z, c + 8, z, c + 8, z, c + 12, z, c + 12, z))); }
        const char z = (char) 0x80;
        _mm256_store_si256((__m256i*) mn[2 * g], _mm256_shuffle_epi8(n[g], _mm256_setr_epi8(0, z, 1, z, 4, z, 5, z, 8, z, 9, z, 12, z, 13, z, 0, z, 1, z, 4, z, 5, z, 8, z, 9, z, 12, z, 13, z)));
        _mm256_store_si256((__m256i*) mn[2 * g + 1], _mm256_shuffle_epi8(n[g], _mm256_setr_epi8(2, z, 3, z, 6, z, 7, z, 10, z, 11, z, 14, z, 15, z, 2, z, 3, z, 6, z, 7, z, 10, z, 11, z, 14, z, 15, z)));
    }
    const __m256i pk = _mm256_permute4x64_epi64(_mm256_shuffle_epi8(D, _mm256_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15, 0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15)), 0xd8);
    _mm256_store_ps(d, _mm256_cvtph_ps(_mm256_castsi256_si128(pk))); _mm256_store_ps(dm, _mm256_cvtph_ps(_mm256_extracti128_si256(pk, 1)));
}
AI void pack4_block(const uint8_t* w, size_t rb, Pk4* o) {   // one block of 8 rows
    for (int j = 0; j < 4; ++j) tr8(w + 16 + 32 * j, rb, (__m256i*) o->q[j]);
    head4(w, rb, o->sc, o->mn, o->d, o->dm);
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
constexpr size_t SB = 2464;   // bytes a slot and block: 64 vectors of values, 4 of sums by 32, the scales, 8 of sums by 16 (Q6_K reads those)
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
                o += 5 * M;
                for (int g = 0; g < 8; ++g) for (int i = 0; i < 8; ++i) memcpy((int32_t*) (o + g * M) + i, a[i]->b16 + 2 * g, 4);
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
// ---- the other formats of a mixed file: IQ4_XS, Q5_K, Q6_K.  Two ways to multiply:
//   8 bits (Q5_K, Q6_K): as Q4_K, the codes put together to bytes; codes to 31 allow 4 products in 16 bits, codes to 63 two (and Q6_K has a scale for every
//     16 weights).  value = d * scale * code - a share of the tokens' sums (Q5_K's minima; Q6_K's codes are too large by 32).
//   16 bits (IQ4_XS): code * scale fits 16 bits, so a weight goes in with its scale: no sums, no offsets.  IQ4_XS's values reach
//     127: in 8 bits one product would fill 16 bits.  A pair of 16-bit numbers is weights 0 and 2 or 1 and 3 of a dword: no shuffles.
enum { IQ4XS = 23, Q4K = 12, Q5K = 13, Q6K = 14 };
template <int F> struct Fm;
template <> struct Fm<Q4K> { enum { BB = 144 }; };
template <> struct Fm<Q5K> { enum { BB = 176, G = 4 }; };   // G: dwords a 16-bit sum
template <> struct Fm<Q6K> { enum { BB = 210, G = 2 }; };
template <> struct Fm<IQ4XS> { enum { BB = 136 }; };
static bool wide16(int ty) { return ty == IQ4XS; }                  // slots in 16 bits
AI __m256i m15() { return _mm256_set1_epi8(15); }
AI __m256i ld(const void* p) { return _mm256_loadu_si256((const __m256i*) p); }
AI __m256i dw(const void* p) { return _mm256_castps_si256(_mm256_broadcast_ss((const float*) p)); }
AI __m256i dup16(__m256i x) { return _mm256_blend_epi16(x, _mm256_slli_epi32(x, 16), 0xaa); }   // a dword's low half twice
AI __m256i iq4(__m256i c) { return _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_setr_epi8(-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)), c); }
// 64 codes from the vectors that hold them (n: which 64 of the 256); the bits need not be neighbours of one row
AI void q5_64(__m256i x, __m256i hi, int j, __m256i& a, __m256i& b) {
    const __m256i b4 = _mm256_set1_epi8(16), t = _mm256_srl_epi16(hi, _mm_cvtsi32_si128(2 * j));
    a = _mm256_or_si256(_mm256_and_si256(x, m15()), _mm256_and_si256(_mm256_slli_epi16(t, 4), b4));
    b = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(x, 4), m15()), _mm256_and_si256(_mm256_slli_epi16(t, 3), b4));
}
AI void q6_64(__m256i x, __m256i t, int j, __m256i& a, __m256i& b) {   // j: 0 the first 32 bytes of codes, 1 the second; a: 32 j .., b: 64 + 32 j ..
    const __m256i b3 = _mm256_set1_epi8(0x30);
    a = _mm256_or_si256(_mm256_and_si256(x, m15()), _mm256_and_si256(j ? _mm256_slli_epi16(t, 2) : _mm256_slli_epi16(t, 4), b3));
    b = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(x, 4), m15()), _mm256_and_si256(j ? _mm256_srli_epi16(t, 2) : t, b3));
}
// the 256 codes of a row's block as bytes, in the weights' order
template <int F> AI void codes(const uint8_t* w, __m256i* o) {
    if (F == Q5K) for (int j = 0; j < 4; ++j) q5_64(ld(w + 48 + 32 * j), ld(w + 16), j, o[2 * j], o[2 * j + 1]);
    else for (int h = 0; h < 2; ++h) for (int j = 0; j < 2; ++j) q6_64(ld(w + 64 * h + 32 * j), ld(w + 128 + 32 * h), j, o[4 * h + j], o[4 * h + 2 + j]);
}
// one block of one row by M slots, 8 bits
template <int F, int M> AI void kersx(const uint8_t* w, const uint8_t* act, float* res) {
    alignas(32) __m256i q[8];
    codes<F>(w, q);
    alignas(32) int16_t sc[16], mn[16];
    float d, dm;
    if (F == Q5K) {
        const __m128i u = _mm_loadu_si128((const __m128i*) w), m6 = _mm_set1_epi8(0x3f), m4 = _mm_set1_epi8(15), m2 = _mm_set1_epi8(0x30);   // as in kers
        const __m128i top = _mm_and_si128(_mm_srli_epi32(u, 2), m2), u2 = _mm_shuffle_epi32(u, 0xff), hi4 = _mm_unpacklo_epi32(_mm_and_si128(u2, m4), _mm_and_si128(_mm_srli_epi32(u2, 4), m4));
        const __m128i l6 = _mm_shuffle_epi32(_mm_and_si128(u, m6), 0x99), h6 = _mm_or_si128(hi4, _mm_shuffle_epi32(top, 0x99)), sm = _mm_unpacklo_epi32(l6, h6);
        _mm_store_si128((__m128i*) sc, _mm_cvtepu8_epi16(sm)); _mm_store_si128((__m128i*) mn, _mm_cvtepu8_epi16(_mm_srli_si128(sm, 8)));
        uint16_t D[2]; memcpy(D, w, 4); d = _cvtsh_ss(D[0]); dm = _cvtsh_ss(D[1]);
    } else {
        const __m256i s = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*) (w + 192)));
        _mm256_store_si256((__m256i*) sc, s); _mm256_store_si256((__m256i*) mn, _mm256_slli_epi16(s, 5));
        uint16_t D; memcpy(&D, w + 208, 2); d = dm = _cvtsh_ss(D);
    }
    const __m256i* a = (const __m256i*) act;
    __m256i is[M]; for (int m = 0; m < M; ++m) is[m] = _mm256_setzero_si256();
#pragma clang loop unroll(full)
    for (int n = 0; n < 8; ++n) {
        const __m256i* an = a + n / 2 * 16 * M + (n & 1) * M;
#pragma clang loop unroll(full)
        for (int k = 0; k < 8; k += Fm<F>::G) {
            __m256i s[M];
#pragma clang loop unroll(full)
            for (int i = 0; i < Fm<F>::G; ++i) {
                const __m256i x = dw((const uint8_t*) q + 32 * n + 4 * (k + i));
#pragma clang loop unroll(full)
                for (int m = 0; m < M; ++m) { const __m256i y = _mm256_maddubs_epi16(x, an[2 * M * (k + i) + m]); s[m] = i ? _mm256_add_epi16(s[m], y) : y; KEEP(s[m]); }
            }
            const __m256i c = _mm256_set1_epi16(sc[F == Q6K ? 2 * n + k / 4 : n]);
            for (int m = 0; m < M; ++m) is[m] = _mm256_add_epi32(is[m], _mm256_madd_epi16(s[m], c));
        }
    }
    a += 64 * M;
    const int NB = F == Q6K ? 8 : 4; const __m256i* b = F == Q6K ? a + 5 * M : a;
    for (int m = 0; m < M; ++m) {
        __m256i x = _mm256_setzero_si256(); for (int i = 0; i < NB; ++i) x = _mm256_add_epi32(x, _mm256_madd_epi16(dw(mn + 2 * i), b[i * M + m]));
        const __m256 v = F == Q5K ? _mm256_fmsub_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(is[m]), _mm256_mul_ps(_mm256_set1_ps(dm), _mm256_cvtepi32_ps(x))) : _mm256_mul_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_sub_epi32(is[m], x)));
        _mm256_store_ps(res + 8 * m, _mm256_fmadd_ps(v, _mm256_load_ps((const float*) (a + 4 * M + m)), _mm256_load_ps(res + 8 * m)));
    }
}
// ---- 16 bits.  The tokens: 256 values a block, [32 weights][even, odd][dword]; a slot's block: 128 vectors and the scales
struct alignas(32) Act6 { int16_t q[256]; float d; float pad[7]; };
constexpr size_t SB6 = 4128;
constexpr int MS6 = 6;   // slots a call: their values stay in L1
AI void wide(__m256i x, __m256i* e, __m256i* o) { _mm256_store_si256(e, _mm256_srai_epi16(_mm256_slli_epi16(x, 8), 8)); _mm256_store_si256(o, _mm256_srai_epi16(x, 8)); }
static void prep6(const Act4* a, int nb, Act6* o) { for (int b = 0; b < nb; ++b) { for (int n = 0; n < 8; ++n) wide(ld(a[b].q + 32 * n), (__m256i*) o[b].q + 2 * n, (__m256i*) o[b].q + 2 * n + 1); o[b].d = a[b].d; } }
static int slots6_of(int left) { return left <= MS6 ? left : left < 2 * MS6 ? (left + 1) / 2 : MS6; }
static void mix6(const Act4* const* act, int n, int nb, uint8_t* out) {
    static const Act4 none[16] = {};
    const int S = (n + 7) / 8;
    for (int s = 0; s < S;) {
        const int M = slots6_of(S - s);
        for (int b = 0; b < nb; ++b, out += SB6 * M)
            for (int m = 0; m < M; ++m) {
                const Act4* a[8]; const uint8_t* p[8];
                for (int i = 0; i < 8; ++i) { const int t = (s + m) * 8 + i; a[i] = (t < n ? act[t] : none) + b; p[i] = (const uint8_t*) a[i]->q; }
                __m256i* o = (__m256i*) out + m; __m256i v[8];
                for (int k = 0; k < 8; ++k, o += 16 * M) { tr8p(p, 32 * k, v, 1); for (int j = 0; j < 8; ++j) wide(v[j], o + j * M, o + (8 + j) * M); }
                for (int i = 0; i < 8; ++i) ((float*) o)[i] = a[i]->d;
            }
        s += M;
    }
}
// IQ4_XS: d | 8 scales, 2 upper bits each, then 4 lower | codes, 16 bytes a 32 weights
template <int M> AI void kers6(const uint8_t* w, const uint8_t* act, float* res) {
    alignas(32) __m256i q[16];
    uint16_t D, H; uint32_t L; memcpy(&D, w, 2); memcpy(&H, w + 2, 2); memcpy(&L, w + 4, 4);
    const __m256i lo = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int) L), _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28)), _mm256_set1_epi32(15));
    const __m256i hi = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(H), _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14)), _mm256_set1_epi32(3));
    alignas(32) int32_t sc[8]; _mm256_store_si256((__m256i*) sc, _mm256_slli_epi32(_mm256_sub_epi32(_mm256_or_si256(lo, _mm256_slli_epi32(hi, 4)), _mm256_set1_epi32(32)), 8));
    const __m256i up = _mm256_set1_epi16((short) 0xff00);
    for (int j = 0; j < 4; ++j) {
        const __m256i x = ld(w + 8 + 32 * j), a = iq4(_mm256_and_si256(x, m15())), b = iq4(_mm256_and_si256(_mm256_srli_epi16(x, 4), m15()));
        const __m256i v[2] = {_mm256_permute2x128_si256(a, b, 0x20), _mm256_permute2x128_si256(a, b, 0x31)};
        for (int i = 0; i < 2; ++i) { const __m256i c = _mm256_set1_epi16((short) sc[2 * j + i]);   // (v * 256) * (c * 256) / 65536
            q[4 * j + 2 * i] = _mm256_mulhi_epi16(_mm256_slli_epi16(v[i], 8), c); q[4 * j + 2 * i + 1] = _mm256_mulhi_epi16(_mm256_and_si256(v[i], up), c); }
    }
    const __m256i* a = (const __m256i*) act;
    __m256i is[M]; for (int m = 0; m < M; ++m) is[m] = _mm256_setzero_si256();
    for (int k = 0; k < 128; k += 4, a += 4 * M)
#pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            const __m256i x = dw((const int32_t*) q + k + i);
#pragma clang loop unroll(full)
            for (int m = 0; m < M; ++m) { is[m] = _mm256_add_epi32(is[m], _mm256_madd_epi16(x, a[i * M + m])); KEEP(is[m]); }
        }
    const __m256 d = _mm256_set1_ps(_cvtsh_ss(D));
    for (int m = 0; m < M; ++m) _mm256_store_ps(res + 8 * m, _mm256_fmadd_ps(_mm256_mul_ps(d, _mm256_cvtepi32_ps(is[m])), _mm256_load_ps((const float*) (a + m)), _mm256_load_ps(res + 8 * m)));
}
// ---- 8 rows by T tokens.  One block of 8 rows: 16 bits (with the scales in), or Q5_K's bytes
struct alignas(32) Pk6 { __m256i q[128]; float d[8]; };
struct alignas(32) Pk5 { __m256i v[32], t[8], sc[8], mn[4]; float d[8], dm[8]; };         // the low 4 bits, the upper ones, scales, minima
struct alignas(32) Pk6b { __m256i v[32], t[16], sc[16], mn[8]; float d[8]; };
AI __m256i col(const uint8_t* w, size_t rb) { alignas(32) uint32_t h[8]; for (int r = 0; r < 8; ++r) memcpy(&h[r], w + r * rb, 4); return _mm256_load_si256((const __m256i*) h); }   // 4 bytes of 8 rows
AI void half8(__m256i D, float* lo, float* hi) {   // the two 16-bit floats of 8 dwords
    const __m256i pk = _mm256_permute4x64_epi64(_mm256_shuffle_epi8(D, _mm256_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15, 0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15)), 0xd8);
    _mm256_store_ps(lo, _mm256_cvtph_ps(_mm256_castsi256_si128(pk))); if (hi) _mm256_store_ps(hi, _mm256_cvtph_ps(_mm256_extracti128_si256(pk, 1)));
}
AI void put6(__m256i v, __m256i c, __m256i* e) { _mm256_store_si256(e, _mm256_mulhi_epi16(_mm256_slli_epi16(v, 8), c)); _mm256_store_si256(e + 8, _mm256_mulhi_epi16(_mm256_and_si256(v, _mm256_set1_epi16((short) 0xff00)), c)); }
AI void packx(const uint8_t* w, size_t rb, Pk6* o, int) {
    {
        const __m256i A = col(w, rb), L = col(w + 4, rb);
        half8(A, o->d, nullptr);
        for (int j = 0; j < 4; ++j) {   // 32 bytes: 2 groups of 32 weights
            __m256i v[8]; tr8(w + 8 + 32 * j, rb, v);
            for (int g = 0; g < 2; ++g) {
                const int i = 2 * j + g;
                const __m256i s = _mm256_or_si256(_mm256_and_si256(_mm256_srl_epi32(L, _mm_cvtsi32_si128(4 * i)), _mm256_set1_epi32(15)), _mm256_slli_epi32(_mm256_and_si256(_mm256_srl_epi32(A, _mm_cvtsi32_si128(16 + 2 * i)), _mm256_set1_epi32(3)), 4));
                const __m256i c = dup16(_mm256_slli_epi32(_mm256_sub_epi32(s, _mm256_set1_epi32(32)), 8));
                for (int k = 0; k < 4; ++k) { const __m256i x = v[4 * g + k];
                    put6(iq4(_mm256_and_si256(x, m15())), c, o->q + 16 * i + k); put6(iq4(_mm256_and_si256(_mm256_srli_epi16(x, 4), m15())), c, o->q + 16 * i + 4 + k); }
            }
        }
    }
}
AI void packx(const uint8_t* w, size_t rb, Pk5* o, int) {
    tr8(w + 16, rb, o->t);
    for (int j = 0; j < 4; ++j) tr8(w + 48 + 32 * j, rb, o->v + 8 * j);
    head4(w, rb, (int32_t(*)[8]) o->sc, (int32_t(*)[8]) o->mn, o->d, o->dm);
}
AI void packx(const uint8_t* w, size_t rb, Pk6b* o, int) {
    for (int j = 0; j < 4; ++j) tr8(w + 32 * j, rb, o->v + 8 * j);
    for (int j = 0; j < 2; ++j) tr8(w + 128 + 32 * j, rb, o->t + 8 * j);
    for (int i = 0; i < 4; ++i) {   // the scales of 64 weights: 4 bytes a row
        const __m256i S = col(w + 192 + 4 * i, rb);
        for (int k = 0; k < 4; ++k) o->sc[4 * i + k] = dup16(_mm256_srai_epi32(_mm256_slli_epi32(S, 24 - 8 * k), 24));
    }
    for (int i = 0; i < 8; ++i) o->mn[i] = _mm256_blend_epi16(o->sc[2 * i], o->sc[2 * i + 1], 0xaa);
    half8(col(w + 206, rb), o->d /* the bytes before d */, o->d);
}
template <int T> AI void kerx(const Pk6* p, const Act6* const* act, int b, __m256* acc) {
    const int32_t* a[T]; for (int t = 0; t < T; ++t) a[t] = (const int32_t*) act[t][b].q;
    __m256i is[T]; for (int t = 0; t < T; ++t) is[t] = _mm256_setzero_si256();
    for (int k = 0; k < 128; k += 4)
#pragma clang loop unroll(full)
        for (int i = k; i < k + 4; ++i)
#pragma clang loop unroll(full)
            for (int t = 0; t < T; ++t) { is[t] = _mm256_add_epi32(is[t], _mm256_madd_epi16(dw(a[t] + i), p->q[i])); KEEP(is[t]); }
    for (int t = 0; t < T; ++t) acc[t] = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_load_ps(p->d), _mm256_cvtepi32_ps(is[t])), _mm256_broadcast_ss(&act[t][b].d), acc[t]);
}
// dword k of weights 32 n .. of 8 rows
template <int N, int S> AI __m256i to_bits(__m256i t) { if constexpr (S > N) return _mm256_srli_epi16(t, S - N); else if constexpr (S < N) return _mm256_slli_epi16(t, N - S); else return t; }   // bit S to bit N
template <int n> AI __m256i code(const Pk5* p, int k) {   // 32 bytes hold 64 codes, the low halves first; the fifth bits: one for each 32 weights
    const __m256i v = p->v[n / 2 * 8 + k], x = _mm256_and_si256(n & 1 ? _mm256_srli_epi16(v, 4) : v, m15());
    return _mm256_or_si256(x, _mm256_and_si256(to_bits<4, n>(p->t[k]), _mm256_set1_epi8(16)));
}
template <int n> AI __m256i code(const Pk6b* p, int k) {  // 64 bytes hold 128 codes; the upper 2 bits: two for each 32 weights
    const __m256i v = p->v[n / 4 * 16 + n % 2 * 8 + k], x = _mm256_and_si256(n & 2 ? _mm256_srli_epi16(v, 4) : v, m15());
    return _mm256_or_si256(x, _mm256_and_si256(to_bits<4, 2 * (n % 4)>(p->t[n / 4 * 8 + k]), _mm256_set1_epi8(0x30)));
}
template <int T, int n, int G, class P> AI void ker32(const P* p, const Act4* const* a, __m256i* is) {   // 32 weights, G dwords a 16-bit sum
#pragma clang loop unroll(full)
    for (int k = 0; k < 8; k += G) {
        __m256i s[T];
#pragma clang loop unroll(full)
        for (int i = k; i < k + G; ++i) {
            __m256i x = code<n>(p, i); KEEP(x);
#pragma clang loop unroll(full)
            for (int t = 0; t < T; ++t) { const __m256i y = _mm256_maddubs_epi16(x, dw(a[t]->q + 32 * n + 4 * i)); s[t] = i > k ? _mm256_add_epi16(s[t], y) : y; KEEP(s[t]); }
        }
        for (int t = 0; t < T; ++t) is[t] = _mm256_add_epi32(is[t], _mm256_madd_epi16(s[t], p->sc[G == 2 ? 2 * n + k / 4 : n]));
    }
}
template <int T, class P> AI void kerx(const P* p, const Act4* const* act, int b, __m256* acc) {
    constexpr bool q5 = std::is_same_v<P, Pk5>;
    constexpr int G = q5 ? 4 : 2;
    const Act4* a[T]; __m256i is[T]; for (int t = 0; t < T; ++t) { a[t] = act[t] + b; is[t] = _mm256_setzero_si256(); }
    ker32<T, 0, G>(p, a, is); ker32<T, 1, G>(p, a, is); ker32<T, 2, G>(p, a, is); ker32<T, 3, G>(p, a, is);
    ker32<T, 4, G>(p, a, is); ker32<T, 5, G>(p, a, is); ker32<T, 6, G>(p, a, is); ker32<T, 7, G>(p, a, is);
    for (int t = 0; t < T; ++t) {
        __m256i x = _mm256_setzero_si256(); __m256 v;
        if constexpr (q5) {
            for (int i = 0; i < 4; ++i) x = _mm256_add_epi32(x, _mm256_madd_epi16(p->mn[i], dw(a[t]->bp + i)));
            v = _mm256_fmsub_ps(_mm256_load_ps(p->d), _mm256_cvtepi32_ps(is[t]), _mm256_mul_ps(_mm256_load_ps(p->dm), _mm256_cvtepi32_ps(x)));
        } else {   // the codes are too large by 32
            for (int i = 0; i < 8; ++i) x = _mm256_add_epi32(x, _mm256_madd_epi16(p->mn[i], dw(a[t]->b16 + 2 * i)));
            v = _mm256_mul_ps(_mm256_load_ps(p->d), _mm256_cvtepi32_ps(_mm256_sub_epi32(is[t], _mm256_slli_epi32(x, 5))));
        }
        acc[t] = _mm256_fmadd_ps(v, _mm256_broadcast_ss(&a[t]->d), acc[t]);
    }
}
template <int T, class P, class A> __attribute__((noinline)) static void kerxs(const P* p, int nb, const A* const* act, __m256* r) {
    for (int t = 0; t < T; ++t) r[t] = _mm256_setzero_ps();
    for (int b = 0; b < nb; ++b) kerx<T>(p + b, act, b, r);
}
// the 8 rows of w by n tokens: f(token, 8 results)
template <int F, class P, class A, class Fn> AI void rowsx(const uint8_t* w, size_t rb, int nb, const A* const* act, int n, const uint8_t* next, Fn&& f) {
    P p[16];
    for (int b = 0; b < nb; ++b) {
        packx(w + Fm<F>::BB * b, rb, p + b, F);
        if (next) for (int r = 0; r < 8; ++r) for (int c = 0; c < Fm<F>::BB; c += 64) _mm_prefetch((const char*) next + r * rb + Fm<F>::BB * b + c, _MM_HINT_T0);
    }
    __m256 r[6];
    for (int t = 0; t < n;) {
        const int l = n - t, k = l >= 12 || l == 6 ? 6 : l > 6 ? (l + 1) / 2 : l;
        switch (k) { case 6: kerxs<6>(p, nb, act + t, r); break; case 5: kerxs<5>(p, nb, act + t, r); break; case 4: kerxs<4>(p, nb, act + t, r); break; case 3: kerxs<3>(p, nb, act + t, r); break; case 2: kerxs<2>(p, nb, act + t, r); break; default: kerxs<1>(p, nb, act + t, r); }
        for (int i = 0; i < k; ++i) f(t + i, r[i]);
        t += k;
    }
}
// R rows by M slots: res[row][slot].  A block of the tokens stays in L1 for all the rows; the rows of the next block, or of the next call (nx), are fetched meanwhile
template <int F, int M> __attribute__((noinline)) static void bands(const uint8_t* w, size_t rb, int R, int nb, const uint8_t* act, float* res, size_t rs, const uint8_t* nx) {
    constexpr int BB = Fm<F>::BB;
    for (int b = 0; b < nb; ++b, act += (F == IQ4XS ? SB6 : SB) * M)
        for (int r = 0; r < R; ++r) {
            const uint8_t* x = w + r * rb + BB * b, *p = b + 1 < nb ? x + BB : nx ? nx + r * rb : nullptr;
            if (p) for (int c = 0; c < BB; c += 64) _mm_prefetch((const char*) p + c, _MM_HINT_T0);
            if constexpr (F == Q4K) kers<M>(x, act, res + r * rs); else if constexpr (F == IQ4XS) kers6<M>(x, act, res + r * rs); else kersx<F, M>(x, act, res + r * rs);
        }
}
// w's R rows by the n tokens of act (mix): res[row][token]
template <int F> static void slotsf(const uint8_t* w, size_t rb, int R, int nb, const uint8_t* act, int n, float* res, const uint8_t* nx) {
    const int S = (n + 7) / 8; const size_t rs = (size_t) S * 8;
    std::memset(res, 0, rs * R * 4);
    for (int s = 0; s < S;) {
        const int M = F == IQ4XS ? slots6_of(S - s) : slots_of(S - s); const uint8_t* a = act + (F == IQ4XS ? SB6 : SB) * nb * s; float* o = res + 8 * s; const uint8_t* x = s == 0 ? nx : nullptr;
        switch (M) { case 6: bands<F, 6>(w, rb, R, nb, a, o, rs, x); break; case 5: bands<F, 5>(w, rb, R, nb, a, o, rs, x); break; case 4: bands<F, 4>(w, rb, R, nb, a, o, rs, x); break; case 3: bands<F, 3>(w, rb, R, nb, a, o, rs, x); break; case 2: bands<F, 2>(w, rb, R, nb, a, o, rs, x); break; default: bands<F, 1>(w, rb, R, nb, a, o, rs, x); }
        s += M;
    }
}
static void slots(int ty, const uint8_t* w, size_t rb, int R, int nb, const uint8_t* act, int n, float* res, const uint8_t* nx) {
    switch (ty) { case Q5K: return slotsf<Q5K>(w, rb, R, nb, act, n, res, nx); case Q6K: return slotsf<Q6K>(w, rb, R, nb, act, n, res, nx); case IQ4XS: return slotsf<IQ4XS>(w, rb, R, nb, act, n, res, nx); default: return slotsf<Q4K>(w, rb, R, nb, act, n, res, nx); }
}
// the tokens of a slot call in the form the format's kernel reads, and its bytes a slot and block
static size_t sb_of(int ty) { return wide16(ty) ? SB6 : SB; }
static void mixf(int ty, const Act4* const* act, int n, int nb, uint8_t* out) { if (wide16(ty)) mix6(act, n, nb, out); else mix(act, n, nb, out); }
// 8 rows by n tokens one by one: f(token, 8 results).  act6: the tokens in 16 bits, for the formats of wide16()
template <class Fn> AI void rows8(int ty, const uint8_t* w, size_t rb, int nb, const Act4* const* act, const Act6* const* act6, int n, const uint8_t* next, Fn&& f) {
    if (ty == Q4K) { alignas(32) Pk4 buf[16]; pack4(w, rb, nb, buf); rows4(buf, nb, act, n, next, rb, f); }
    else if (ty == Q5K) rowsx<Q5K, Pk5>(w, rb, nb, act, n, next, f);
    else if (ty == Q6K) rowsx<Q6K, Pk6b>(w, rb, nb, act, n, next, f);
    else rowsx<IQ4XS, Pk6>(w, rb, nb, act6, n, next, f);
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
    const auto ok = [](int t) { return t == Q4K || t == Q5K || t == Q6K || t == IQ4XS; };
    return ok(gu_type) && ok(d_type) && n_embd % 256 == 0 && n_ff % 256 == 0 && n_embd <= 4096 && n_ff <= 4096;
}

void CpuGemm::init(const kernels::cpu::NativeFmt& f, int topk, int max_tok) {
    f_ = f;
    N_ = (int) f.n_embd; F_ = (int) f.n_ff; K_ = topk; M_ = max_tok;
    nba_ = N_ / 256; nbh_ = F_ / 256;
    act_.resize((size_t) M_ * nba_ * sizeof(Act4));
    hq_.resize((size_t) M_ * K_ * nbh_ * sizeof(Act4));
    a6_.resize((size_t) M_ * nba_ * sizeof(Act6) + 32);
    h6_.resize((size_t) M_ * K_ * nbh_ * sizeof(Act6) + 32);
    h_.resize((size_t) M_ * K_ * F_);
    ent_.resize((size_t) M_ * K_);
    left_ = std::vector<std::atomic<int>>(4096);
}

void CpuGemm::begin(const Layer& L, int T, const uint16_t* x, const int32_t* ids, const float* w, uint16_t* out, int nth) {
    L_ = L; f_ = *L.f; gs_ = f_.gu_row * (size_t) F_; ds_ = f_.d_row * (size_t) N_; T_ = T; x_ = x; ids_ = ids; w_ = w; out_ = out; nth_ = nth;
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
    hm_.resize(std::max(hm_.size(), (size_t) sl_.back() * nbh_ * sb_of(f_.d_type) + 32));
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
    static thread_local std::vector<const Act4*> aq;
    static thread_local std::vector<const Act6*> a6;
    static thread_local std::vector<float> tg, tu, xf;
    static thread_local std::vector<uint8_t> mb;
    xf.resize((size_t) N_);
    static thread_local std::vector<uint8_t> q8;
    q8.resize(std::max(f_.act_bytes, f_.h_bytes) + 64);
    Act4* act = (Act4*) act_.data();
    Act4* hq = (Act4*) hq_.data();
    const auto al = [](std::vector<uint8_t>& v) { return (uint8_t*) (((uintptr_t) v.data() + 31) & ~(uintptr_t) 31); };
    uint8_t* hm = al(hm_);
    Act6 *act6 = (Act6*) al(a6_), *hq6 = (Act6*) al(h6_);
    const size_t ga = sb_of(f_.gu_type), gh = sb_of(f_.d_type);
    const bool x6 = wide16(f_.gu_type), d6 = wide16(f_.d_type);
    for (int t; (t = qa_++) < T_;) {
        for (int k = 0; k < N_; k += 8) _mm256_storeu_ps(xf.data() + k, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (x_ + (size_t) t * N_ + k))));
        kernels::cpu::native_quant_act(f_, xf.data(), q8.data());
        prep4(q8.data(), nba_, act + (size_t) t * nba_);
        if (x6) prep6(act + (size_t) t * nba_, nba_, act6 + (size_t) t * nba_);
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
        if (x6) { a6.resize((size_t) n); for (int k = nw; k < n; ++k) a6[(size_t) k] = act6 + (size_t) (ent_[(size_t) (a + k)] / K_) * nba_; }
        if (nw) {
            const size_t S = (size_t) (nw + 7) / 8;
            mb.resize(S * nba_ * ga + 2 * S * 8 * STRIP * 4 + 64);
            uint8_t* ma = (uint8_t*) (((uintptr_t) mb.data() + 31) & ~(uintptr_t) 31);
            float *G = (float*) (ma + S * nba_ * ga), *Q = G + S * 8 * STRIP;
            mixf(f_.gu_type, aq.data(), nw, nba_, ma);
            const uint8_t *wg = L_.gate + e * gs_, *wu = L_.up + e * gs_;
            for (int r = U.lo; r < U.hi; r += STRIP) {
                const int m = std::min(U.hi - r, STRIP);
                slots(f_.gu_type, wg + (size_t) r * f_.gu_row, f_.gu_row, m, nba_, ma, nw, G, wu + (size_t) r * f_.gu_row);
                slots(f_.gu_type, wu + (size_t) r * f_.gu_row, f_.gu_row, m, nba_, ma, nw, Q, r + STRIP < U.hi ? wg + (size_t) (r + STRIP) * f_.gu_row : then);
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
                    rows8(f_.gu_type, src + (size_t) (r + j) * f_.gu_row, f_.gu_row, nba_, aq.data() + nw, a6.data() + (x6 ? nw : 0), n - nw, r + j + 8 < U.hi && nw == 0 ? src + (size_t) (r + j + 8) * f_.gu_row : nullptr, [&](int q, __m256 y) __attribute__((always_inline)) { _mm256_storeu_ps(to + (size_t) q * STRIP + j, y); });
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
                if (d6 && k >= nw) prep6(hq + (size_t) (a + k) * nbh_, nbh_, hq6 + (size_t) (a + k) * nbh_);
            }
            if (nw) { for (int k = 0; k < nw; ++k) aq[(size_t) k] = hq + (size_t) (a + k) * nbh_; mixf(f_.d_type, aq.data(), nw, nbh_, hm + (size_t) sl_[(size_t) U.g] * nbh_ * gh); }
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
                slots(f_.d_type, src + (size_t) r * f_.d_row, f_.d_row, m, nbh_, hm + (size_t) sl_[(size_t) g] * nbh_ * gh, nw, G, g + 1 < ng ? L_.down + (size_t) exp_[(size_t) g + 1] * ds_ + (size_t) r * f_.d_row : nullptr);
                for (size_t s = 0; s < S; ++s) for (int j = 0; j < m; j += 8) {
                    __m256 v[8]; for (int i = 0; i < 8; ++i) v[i] = _mm256_load_ps(G + ((size_t) (j + i) * S + s) * 8);
                    tr8f(v);
                    for (int q = 0; q < std::min(8, nw - (int) s * 8); ++q) { const int i = ent_[(size_t) a + s * 8 + (size_t) q]; float* d = o + (size_t) (i / K_) * STRIP + j; _mm256_store_ps(d, _mm256_fmadd_ps(v[q], _mm256_broadcast_ss(w_ + i), _mm256_load_ps(d))); }
                }
                if (nw == n) continue;
            }
            aq.resize((size_t) n);
            for (int k = 0; k < n; ++k) aq[(size_t) k] = hq + (size_t) (a + k) * nbh_;
            if (d6) { a6.resize((size_t) n); for (int k = nw; k < n; ++k) a6[(size_t) k] = hq6 + (size_t) (a + k) * nbh_; }
            for (int j = 0; j < m; j += 8) {
                rows8(f_.d_type, src + (size_t) (r + j) * f_.d_row, f_.d_row, nbh_, aq.data() + nw, a6.data() + (d6 ? nw : 0), n - nw, j + 8 < m && nw == 0 ? src + (size_t) (r + j + 8) * f_.d_row : nullptr, [&](int q, __m256 y) __attribute__((always_inline)) {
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
