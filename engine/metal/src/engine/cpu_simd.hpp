// metal/src/engine/cpu_simd.hpp - the AVX2 arithmetic of the CPU-only window (cpu_window.cpp).
//
// One matrix kernel does all the dense work of a prompt: 16 rows by up to 6 tokens in 16-bit integers (vpmaddwd + vpaddd, two vectors of sums a
// token), which keeps both multiply ports of a core busy.  Weights and activations are 12-bit integers, a scale per 512 columns and row, and per 512
// columns and token: 512 products of 2047 x 2047 just fit a 32-bit sum, and the rounding is 16 times finer than an 8-bit activation's.
// One token at a time is bound by memory, not by arithmetic: a row of Q8_0 is then read straight from the file by a dot product.
#pragma once
#include "ref_quant.h"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace strata::metal_engine::simd {
namespace ref = ::ref;
#define SIMD_INL static inline __attribute__((always_inline))
#define SIMD_MEM(x) asm("" : "+m"(x))
#define SIMD_KEEP(x) asm("" : "+x"(x))

constexpr int MR = 6, NR = 16, KC = 512, AS = 6;   // tokens and rows of a kernel call, columns of a block, 32-bit places a step of a packed tile

// ---- functions
SIMD_INL float hsum(__m256 v) {
    const __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1)), b = _mm_add_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_add_ss(b, _mm_movehdup_ps(b)));
}
SIMD_INL float hmax(__m256 v) {
    const __m128 a = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1)), b = _mm_max_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_max_ss(b, _mm_movehdup_ps(b)));
}
SIMD_INL __m256 vabs(__m256 v) { return _mm256_andnot_ps(_mm256_set1_ps(-0.0f), v); }
// e^x, about 1 ulp; below -87 zero, above 88 held there
SIMD_INL __m256 vexp(__m256 x) {
    const __m256 lo = _mm256_set1_ps(-87.0f), keep = _mm256_cmp_ps(x, lo, _CMP_GE_OQ);
    x = _mm256_min_ps(_mm256_max_ps(x, lo), _mm256_set1_ps(88.0f));
    const __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693145751953125f), x);
    r = _mm256_fnmadd_ps(n, _mm256_set1_ps(1.428606765330187e-06f), r);
    __m256 p = _mm256_set1_ps(1.9875691500e-4f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
    p = _mm256_fmadd_ps(_mm256_mul_ps(r, r), p, _mm256_add_ps(r, _mm256_set1_ps(1.0f)));
    const __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23);
    return _mm256_and_ps(_mm256_mul_ps(p, _mm256_castsi256_ps(e)), keep);
}
SIMD_INL __m256 vsigmoid(__m256 x) { const __m256 one = _mm256_set1_ps(1.0f); return _mm256_div_ps(one, _mm256_add_ps(one, vexp(_mm256_sub_ps(_mm256_setzero_ps(), x)))); }
SIMD_INL __m256 vsilu(__m256 x) { return _mm256_mul_ps(x, vsigmoid(x)); }
SIMD_INL float ssq(const float* x, int n) {   // n: a multiple of 32
    __m256 a = _mm256_setzero_ps(), b = a, c = a, d = a;
    for (int i = 0; i < n; i += 32) {
        const __m256 p = _mm256_loadu_ps(x + i), q = _mm256_loadu_ps(x + i + 8), r = _mm256_loadu_ps(x + i + 16), s = _mm256_loadu_ps(x + i + 24);
        a = _mm256_fmadd_ps(p, p, a); b = _mm256_fmadd_ps(q, q, b); c = _mm256_fmadd_ps(r, r, c); d = _mm256_fmadd_ps(s, s, d);
    }
    return hsum(_mm256_add_ps(_mm256_add_ps(a, b), _mm256_add_ps(c, d)));
}
SIMD_INL float vmaxabs(const float* x, int n) {
    __m256 m = _mm256_setzero_ps();
    for (int i = 0; i < n; i += 8) m = _mm256_max_ps(m, vabs(_mm256_loadu_ps(x + i)));
    return hmax(m);
}
SIMD_INL void tr8(__m256i* r) {   // 8 x 8 places of 32 bits
    __m256i t[8], u[8];
    for (int i = 0; i < 4; ++i) { t[2 * i] = _mm256_unpacklo_epi32(r[2 * i], r[2 * i + 1]); t[2 * i + 1] = _mm256_unpackhi_epi32(r[2 * i], r[2 * i + 1]); }
    for (int i = 0; i < 2; ++i) {
        u[4 * i] = _mm256_unpacklo_epi64(t[4 * i], t[4 * i + 2]); u[4 * i + 1] = _mm256_unpackhi_epi64(t[4 * i], t[4 * i + 2]);
        u[4 * i + 2] = _mm256_unpacklo_epi64(t[4 * i + 1], t[4 * i + 3]); u[4 * i + 3] = _mm256_unpackhi_epi64(t[4 * i + 1], t[4 * i + 3]);
    }
    for (int i = 0; i < 4; ++i) { r[i] = _mm256_permute2x128_si256(u[i], u[i + 4], 0x20); r[i + 4] = _mm256_permute2x128_si256(u[i], u[i + 4], 0x31); }
}
SIMD_INL __m256i to16(const float* x, __m256 s) {   // 16 floats * s, rounded
    const __m256i a = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x), s)), b = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + 8), s));
    return _mm256_permute4x64_epi64(_mm256_packs_epi32(a, b), 0xd8);
}

// ---- the kernel: out[m][0 .. 16) += ts[m] * rs[r] * sum_p w[p][r] . a[p][m]   (pairs of 16-bit values)
template <int M> static void ker(const int16_t* w, const int32_t* a, int kp, const float* rs, const float* ts, float* out, size_t os) {
    __m256i s0[M], s1[M];
#pragma clang loop unroll(full)
    for (int m = 0; m < M; ++m) s0[m] = s1[m] = _mm256_setzero_si256();
    for (int p = 0; p < kp; ++p, w += 32, a += AS) {
        const __m256i w0 = _mm256_load_si256((const __m256i*) w), w1 = _mm256_load_si256((const __m256i*) (w + 16));
#pragma clang loop unroll(full)
        for (int m = 0; m < M; ++m) {
            const __m256i x = _mm256_castps_si256(_mm256_broadcast_ss((const float*) a + m));
            s0[m] = _mm256_add_epi32(s0[m], _mm256_madd_epi16(x, w0)); s1[m] = _mm256_add_epi32(s1[m], _mm256_madd_epi16(x, w1));
            SIMD_KEEP(s0[m]); SIMD_KEEP(s1[m]);
        }
    }
    const __m256 r0 = _mm256_loadu_ps(rs), r1 = _mm256_loadu_ps(rs + 8);
#pragma clang loop unroll(full)
    for (int m = 0; m < M; ++m) {
        const __m256 t = _mm256_broadcast_ss(ts + m);
        float* o = out + (size_t) m * os;
        _mm256_storeu_ps(o, _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(s0[m]), r0), t, _mm256_loadu_ps(o)));
        _mm256_storeu_ps(o + 8, _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(s1[m]), r1), t, _mm256_loadu_ps(o + 8)));
    }
}
#if defined(__x86_64__)
// six tokens, the one that matters, by hand: 21.9 products a cycle where the compiler's loop makes 19.9 (24 would fill the three vector ports)
template <> void ker<6>(const int16_t* w, const int32_t* a, int kp, const float* rs, const float* ts, float* out, size_t os) {
    __m256i s[12];
    long n = kp / 4;
#define SIMD_ROW(o, i, j, off) "vpbroadcastd " #o "+" #off "(%1),%%ymm14\n vpmaddwd %%ymm12,%%ymm14,%%ymm15\n vpaddd %%ymm15,%%ymm" #i ",%%ymm" #i "\n vpmaddwd %%ymm13,%%ymm14,%%ymm14\n vpaddd %%ymm14,%%ymm" #j ",%%ymm" #j "\n"
#define SIMD_STEP(wo, ao) "vmovdqa " #wo "(%0),%%ymm12\n vmovdqa 32+" #wo "(%0),%%ymm13\n" \
    SIMD_ROW(0, 0, 1, ao) SIMD_ROW(4, 2, 3, ao) SIMD_ROW(8, 4, 5, ao) SIMD_ROW(12, 6, 7, ao) SIMD_ROW(16, 8, 9, ao) SIMD_ROW(20, 10, 11, ao)
#define SIMD_ZERO(i) "vpxor %%ymm" #i ",%%ymm" #i ",%%ymm" #i "\n"
#define SIMD_OUT(i, o) "vmovdqu %%ymm" #i "," #o "(%3)\n"
    asm volatile(SIMD_ZERO(0) SIMD_ZERO(1) SIMD_ZERO(2) SIMD_ZERO(3) SIMD_ZERO(4) SIMD_ZERO(5) SIMD_ZERO(6) SIMD_ZERO(7) SIMD_ZERO(8) SIMD_ZERO(9) SIMD_ZERO(10) SIMD_ZERO(11)
                 ".p2align 5\n1:\n" SIMD_STEP(0, 0) SIMD_STEP(64, 24) SIMD_STEP(128, 48) SIMD_STEP(192, 72)
                 "prefetcht0 768(%1)\n prefetcht0 768+64(%1)\n add $256,%0\n add $96,%1\n dec %2\n jnz 1b\n"
                 SIMD_OUT(0, 0) SIMD_OUT(1, 32) SIMD_OUT(2, 64) SIMD_OUT(3, 96) SIMD_OUT(4, 128) SIMD_OUT(5, 160) SIMD_OUT(6, 192) SIMD_OUT(7, 224) SIMD_OUT(8, 256) SIMD_OUT(9, 288) SIMD_OUT(10, 320) SIMD_OUT(11, 352)
                 : "+r"(w), "+r"(a), "+r"(n) : "r"(s) : "memory", "cc", "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15");
    static_assert(AS == 6);
    const __m256 r0 = _mm256_loadu_ps(rs), r1 = _mm256_loadu_ps(rs + 8);
    for (int m = 0; m < 6; ++m) {
        const __m256 t = _mm256_broadcast_ss(ts + m);
        float* o = out + (size_t) m * os;
        _mm256_storeu_ps(o, _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(s[2 * m]), r0), t, _mm256_loadu_ps(o)));
        _mm256_storeu_ps(o + 8, _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(s[2 * m + 1]), r1), t, _mm256_loadu_ps(o + 8)));
    }
#undef SIMD_ROW
#undef SIMD_STEP
#undef SIMD_ZERO
#undef SIMD_OUT
}
#endif
// (kp: a multiple of 4)
static inline void kern(int M, const int16_t* w, const int32_t* a, int kp, const float* rs, const float* ts, float* out, size_t os) {
    switch (M) {
        case 6: ker<6>(w, a, kp, rs, ts, out, os); break;
        case 5: ker<5>(w, a, kp, rs, ts, out, os); break;
        case 4: ker<4>(w, a, kp, rs, ts, out, os); break;
        case 3: ker<3>(w, a, kp, rs, ts, out, os); break;
        case 2: ker<2>(w, a, kp, rs, ts, out, os); break;
        case 1: ker<1>(w, a, kp, rs, ts, out, os); break;
    }
}

// M <= 6 rows of kc floats (kc a multiple of 16, <= 512) -> a tile: out[kc / 2][6], ts[6]
static void pack_act(const float* const* x, int M, int kc, int lim, int32_t* out, float* ts) {
    alignas(32) int16_t q[8][KC];
    for (int m = 0; m < 8; ++m) {
        if (m >= M) { std::memset(q[m], 0, sizeof(int16_t) * (size_t) kc); if (m < AS) ts[m] = 0.0f; continue; }
        const float mx = vmaxabs(x[m], kc);
        if (!(mx > 1e-30f) || !(mx < 1e30f)) { std::memset(q[m], 0, sizeof(int16_t) * (size_t) kc); ts[m] = mx < 1e30f ? 0.0f : NAN; continue; }   // (a NaN or an overflow stays visible)
        const __m256 s = _mm256_set1_ps((float) lim / mx);
        ts[m] = mx / (float) lim;
        for (int i = 0; i < kc; i += 16) _mm256_store_si256((__m256i*) (q[m] + i), to16(x[m] + i, s));
    }
    for (int i = 0; i < kc; i += 16) {
        __m256i r[8];
        for (int m = 0; m < 8; ++m) r[m] = _mm256_load_si256((const __m256i*) (q[m] + i));
        tr8(r);
        const bool end = i + 16 == kc;   // (8 places written, the next step's first two over them: not past the tile's end, which may be another thread's)
        for (int k = 0; k < (end ? 7 : 8); ++k) _mm256_storeu_si256((__m256i*) (out + (i / 2 + k) * AS), r[k]);
        if (end) _mm256_maskstore_epi32(out + (i / 2 + 7) * AS, _mm256_setr_epi32(-1, -1, -1, -1, -1, -1, 0, 0), r[7]);
    }
}

// ---- a matrix as it lies in the file
struct Mat {
    const uint8_t* p = nullptr;
    int type = 0, K = 0, M = 0;
    size_t rb = 0;   // bytes a row
    const uint8_t* row(int r) const { return p + (size_t) r * rb; }
};
enum { T_F32 = 0, T_F16 = 1, T_Q8_0 = 8, T_BF16 = 30 };
SIMD_INL float half1(uint16_t h) { return _cvtsh_ss(h); }
SIMD_INL __m256 load8(const uint8_t* p, int type, int i) {
    if (type == T_F32) return _mm256_loadu_ps((const float*) p + i);
    const __m128i h = _mm_loadu_si128((const __m128i*) ((const uint16_t*) p + i));
    return type == T_F16 ? _mm256_cvtph_ps(h) : _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16));
}
// one row's columns [c0, c0 + kc) as 12-bit integers; the scale that takes them back
static float pack_row(const Mat& A, int r, int c0, int kc, int16_t* out) {
    const uint8_t* p = A.row(r);
    if (A.type == T_Q8_0) {
        const uint8_t* b = p + (size_t) c0 / 32 * 34;
        const int nb = kc / 32;
        float d[KC / 32], D = 0.0f;
        for (int i = 0; i < nb; ++i) { uint16_t h; std::memcpy(&h, b + i * 34, 2); d[i] = half1(h); D = std::max(D, std::fabs(d[i])); }
        if (!(D > 0.0f)) { std::memset(out, 0, sizeof(int16_t) * (size_t) kc); return 0.0f; }
        const float rs = D * 128.0f / 2047.0f;
        for (int i = 0; i < nb; ++i) {
            // round(q * d / rs) with |d / rs| <= 16: q * 16 times the ratio's 16th in 15 bits
            const __m256i f = _mm256_set1_epi16((short) std::lrint(std::min(std::max(d[i] / rs * 2048.0f, -32767.0f), 32767.0f)));
            for (int k = 0; k < 2; ++k)
                _mm256_store_si256((__m256i*) (out + 32 * i + 16 * k), _mm256_mulhrs_epi16(_mm256_slli_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*) (b + i * 34 + 2 + 16 * k))), 4), f));
        }
        return rs;
    }
    alignas(32) float x[KC];
    if (A.type == T_F32 || A.type == T_F16 || A.type == T_BF16) for (int i = 0; i < kc; i += 8) _mm256_store_ps(x + i, load8(p, A.type, c0 + i));
    else ref::dequant(A.type, p + A.rb / (size_t) (A.K / 256) * (size_t) (c0 / 256), x, (uint64_t) kc);
    const float mx = vmaxabs(x, kc);
    if (!(mx > 0.0f)) { std::memset(out, 0, sizeof(int16_t) * (size_t) kc); return 0.0f; }
    const __m256 s = _mm256_set1_ps(2047.0f / mx);
    for (int i = 0; i < kc; i += 16) _mm256_store_si256((__m256i*) (out + i), to16(x + i, s));
    return mx / 2047.0f;
}
// 16 rows from r0 on (rows past the end: zero), columns [c0, c0 + kc): w[kc / 2][16][2], rs[16]
static void pack_panel(const Mat& A, int r0, int c0, int kc, int16_t* w, float* rs) {
    if (A.type == T_Q8_0 && r0 + 16 <= A.M) {   // straight from the file, 16 columns at a time
        const int nb = kc / 32;
        const uint8_t* b[16]; alignas(32) uint16_t hd[KC / 32][16]; alignas(32) __m256i f[KC / 32][2];
        for (int r = 0; r < 16; ++r) b[r] = A.row(r0 + r) + (size_t) c0 / 32 * 34;
        __m256 D0 = _mm256_setzero_ps(), D1 = D0;
        for (int i = 0; i < nb; ++i) {
            for (int r = 0; r < 16; ++r) std::memcpy(&hd[i][r], b[r] + i * 34, 2);
            D0 = _mm256_max_ps(D0, vabs(_mm256_cvtph_ps(_mm_load_si128((const __m128i*) hd[i])))); D1 = _mm256_max_ps(D1, vabs(_mm256_cvtph_ps(_mm_load_si128((const __m128i*) (hd[i] + 8)))));
        }
        const __m256 u = _mm256_set1_ps(128.0f / 2047.0f), tiny = _mm256_set1_ps(1e-30f), top = _mm256_set1_ps(32767.0f);
        _mm256_storeu_ps(rs, _mm256_mul_ps(D0, u)); _mm256_storeu_ps(rs + 8, _mm256_mul_ps(D1, u));
        const __m256 i0 = _mm256_div_ps(_mm256_set1_ps(2048.0f), _mm256_max_ps(_mm256_mul_ps(D0, u), tiny)), i1 = _mm256_div_ps(_mm256_set1_ps(2048.0f), _mm256_max_ps(_mm256_mul_ps(D1, u), tiny));
        // q * d / rs with |d / rs| <= 16: q * 16 times the ratio's 16th in 15 bits; a row's factor twice, for its pairs
        const auto twice = [&](__m128i h, __m256 in) __attribute__((always_inline)) {
            const __m256i v = _mm256_cvtps_epi32(_mm256_max_ps(_mm256_min_ps(_mm256_mul_ps(_mm256_cvtph_ps(h), in), top), _mm256_sub_ps(_mm256_setzero_ps(), top)));
            return _mm256_blend_epi16(v, _mm256_slli_epi32(v, 16), 0xaa);
        };
        for (int i = 0; i < nb; ++i) { f[i][0] = twice(_mm_load_si128((const __m128i*) hd[i]), i0); f[i][1] = twice(_mm_load_si128((const __m128i*) (hd[i] + 8)), i1); }
        for (int i = 0; i < nb; ++i)
            for (int k = 0; k < 2; ++k) {
                __m256i x[8], t[8]; alignas(32) __m256i y[8];
                const size_t at = (size_t) i * 34 + 2 + 16 * (size_t) k;
                for (int r = 0; r < 8; ++r) x[r] = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*) (b[r] + at))), _mm_loadu_si128((const __m128i*) (b[r + 8] + at)), 1);
                for (int r = 0; r < 4; ++r) { t[2 * r] = _mm256_unpacklo_epi16(x[2 * r], x[2 * r + 1]); t[2 * r + 1] = _mm256_unpackhi_epi16(x[2 * r], x[2 * r + 1]); }
                for (int r = 0; r < 2; ++r) {
                    x[4 * r] = _mm256_unpacklo_epi32(t[4 * r], t[4 * r + 2]); x[4 * r + 1] = _mm256_unpackhi_epi32(t[4 * r], t[4 * r + 2]);
                    x[4 * r + 2] = _mm256_unpacklo_epi32(t[4 * r + 1], t[4 * r + 3]); x[4 * r + 3] = _mm256_unpackhi_epi32(t[4 * r + 1], t[4 * r + 3]);
                }
                for (int r = 0; r < 4; ++r) { _mm256_store_si256(y + 2 * r, _mm256_unpacklo_epi64(x[r], x[r + 4])); _mm256_store_si256(y + 2 * r + 1, _mm256_unpackhi_epi64(x[r], x[r + 4])); }
                SIMD_MEM(y);
                int16_t* o = w + (size_t) (16 * i + 8 * k) * 32;
                for (int j = 0; j < 8; ++j)
                    for (int h = 0; h < 2; ++h) _mm256_store_si256((__m256i*) (o + 32 * j + 16 * h), _mm256_mulhrs_epi16(_mm256_slli_epi16(_mm256_cvtepi8_epi16(_mm_load_si128((const __m128i*) (y + j) + h)), 4), f[i][h]));
            }
        return;
    }
    alignas(32) int16_t q[16][KC];
    for (int r = 0; r < 16; ++r) {
        if (r0 + r < A.M) rs[r] = pack_row(A, r0 + r, c0, kc, q[r]);
        else { rs[r] = 0.0f; std::memset(q[r], 0, sizeof(int16_t) * (size_t) kc); }
    }
    for (int h = 0; h < 2; ++h)
        for (int i = 0; i < kc; i += 16) {
            __m256i x[8];
            for (int r = 0; r < 8; ++r) x[r] = _mm256_load_si256((const __m256i*) (q[8 * h + r] + i));
            tr8(x);
            for (int k = 0; k < 8; ++k) _mm256_store_si256((__m256i*) (w + (i / 2 + k) * 32 + 16 * h), x[k]);
        }
}

// ---- the activations of T tokens, K columns: [block of 512 columns][tile of 6 tokens][256][6]
struct Act {
    int32_t* a = nullptr; float* ts = nullptr;
    int T = 0, K = 0;
    int tiles() const { return (T + MR - 1) / MR; }
    static size_t ints(int T, int K) { return (size_t) ((T + MR - 1) / MR) * (size_t) ((K + KC - 1) / KC) * (KC / 2) * AS; }
    static size_t scales(int T, int K) { return (size_t) ((T + MR - 1) / MR) * (size_t) ((K + KC - 1) / KC) * AS; }
    int32_t* at(int b, int tile) const { return a + ((size_t) b * tiles() + tile) * (KC / 2) * AS; }
    float* sc(int b, int tile) const { return ts + ((size_t) b * tiles() + tile) * AS; }
    int count(int tile) const { return std::min(MR, T - tile * MR); }
    void tile(int i, const float* x, size_t stride) const {   // pack tile i of x[T][stride]
        const float* r[MR];
        for (int c = 0, b = 0; c < K; c += KC, ++b) {
            for (int m = 0; m < count(i); ++m) r[m] = x + (size_t) (i * MR + m) * stride + c;
            pack_act(r, count(i), std::min(KC, K - c), 2047, at(b, i), sc(b, i));
        }
    }
};
// out[t][0 .. 16 np) = np panels of rows from r0 on times every token.  The columns go 512 at a time: one block of every token's (T up to ~190:
// 1 KB each) stays in the core's L2 cache while all the panels read it, a panel's 16 KB of weights in L1.  w: 16 x 512 16-bit places of scratch
// Tiles [i0, i1) of the tokens only, out from token 6 i0 on.  The weights of the next panel are fetched from RAM during this one's products.
static void panel_gemm(const Mat& A, int r0, int np, const Act& x, int i0, int i1, float* out, size_t os, int16_t* w) {
    for (int t = i0 * MR; t < std::min(x.T, i1 * MR); ++t) std::memset(out + (size_t) (t - i0 * MR) * os, 0, 64 * (size_t) np);
    float rs[16];
    for (int c = 0, b = 0; c < A.K; c += KC, ++b) {
        const int kc = std::min(KC, A.K - c);
        for (int p = 0; p < np; ++p) {
            pack_panel(A, r0 + 16 * p, c, kc, w, rs);
            const bool down = p + 1 < np;
            const int nr = down ? r0 + 16 * (p + 1) : r0, nc = down ? c : c + KC, rows = std::min(16, A.M - nr);
            const size_t at = A.rb * (size_t) nc / (size_t) A.K, len = nc < A.K ? A.rb * (size_t) std::min(KC, A.K - nc) / (size_t) A.K : 0;
            const int lines = (int) ((len + 63) / 64), all = lines * rows, per = (all + i1 - i0 - 1) / (i1 - i0);
            int f = 0;
            for (int i = i0; i < i1; ++i) {
                for (const int e = std::min(all, f + per); f < e; ++f) _mm_prefetch((const char*) A.row(nr + f / lines) + at + 64 * (size_t) (f % lines), _MM_HINT_T1);
                kern(x.count(i), w, x.at(b, i), kc / 2, rs, x.sc(b, i), out + (size_t) ((i - i0) * MR) * os + 16 * p, os);
            }
        }
    }
}
static void panel_gemm(const Mat& A, int r0, int np, const Act& x, float* out, size_t os, int16_t* w) { panel_gemm(A, r0, np, x, 0, x.tiles(), out, os, w); }

// ---- one token: a row times a vector
// the vector for Q8_0 rows: 16-bit integers, one scale
static float vec16(const float* x, int n, int16_t* out) {
    const float mx = vmaxabs(x, n);
    if (!(mx > 1e-30f)) { std::memset(out, 0, sizeof(int16_t) * (size_t) n); return mx == mx ? 0.0f : NAN; }
    const __m256 s = _mm256_set1_ps(32767.0f / mx);
    for (int i = 0; i < n; i += 16) _mm256_storeu_si256((__m256i*) (out + i), to16(x + i, s));
    return mx / 32767.0f;
}
SIMD_INL float dot_q8(const uint8_t* b, const int16_t* a, int nb) {
    __m256 s0 = _mm256_setzero_ps(), s1 = s0;
    const auto block = [](const uint8_t* q, const int16_t* v) __attribute__((always_inline)) {
        const __m256i u = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*) (q + 2))), _mm256_loadu_si256((const __m256i*) v));
        const __m256i w = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*) (q + 18))), _mm256_loadu_si256((const __m256i*) (v + 16)));
        return _mm256_cvtepi32_ps(_mm256_add_epi32(u, w));
    };
    const auto scale = [](const uint8_t* q) __attribute__((always_inline)) { uint16_t h; std::memcpy(&h, q, 2); return _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128(h))); };
    for (int i = 0; i < nb; i += 2, b += 68, a += 64) {
        _mm_prefetch((const char*) b + 1024, _MM_HINT_T0); _mm_prefetch((const char*) b + 1088, _MM_HINT_T0);
        s0 = _mm256_fmadd_ps(block(b, a), scale(b), s0);
        s1 = _mm256_fmadd_ps(block(b + 34, a + 32), scale(b + 34), s1);
    }
    return hsum(_mm256_add_ps(s0, s1));
}
SIMD_INL float dot_f(const uint8_t* p, int type, const float* x, int n) {
    __m256 a = _mm256_setzero_ps(), b = a, c = a, d = a;
    for (int i = 0; i < n; i += 32) {
        a = _mm256_fmadd_ps(load8(p, type, i), _mm256_loadu_ps(x + i), a); b = _mm256_fmadd_ps(load8(p, type, i + 8), _mm256_loadu_ps(x + i + 8), b);
        c = _mm256_fmadd_ps(load8(p, type, i + 16), _mm256_loadu_ps(x + i + 16), c); d = _mm256_fmadd_ps(load8(p, type, i + 24), _mm256_loadu_ps(x + i + 24), d);
    }
    return hsum(_mm256_add_ps(_mm256_add_ps(a, b), _mm256_add_ps(c, d)));
}

// ---- floats: C[m][n] += A[m][k] B[k][n], rows side by side, n a multiple of 16
template <int M> SIMD_INL void fker(float* C, const float* A, const float* B, int k, int n, int lda) {
    __m256 s0[M], s1[M];
#pragma clang loop unroll(full)
    for (int m = 0; m < M; ++m) { s0[m] = _mm256_loadu_ps(C + m * n); s1[m] = _mm256_loadu_ps(C + m * n + 8); }
    for (int p = 0; p < k; ++p) {
        const __m256 b0 = _mm256_loadu_ps(B + p * n), b1 = _mm256_loadu_ps(B + p * n + 8);
#pragma clang loop unroll(full)
        for (int m = 0; m < M; ++m) { const __m256 a = _mm256_broadcast_ss(A + m * lda + p); s0[m] = _mm256_fmadd_ps(a, b0, s0[m]); s1[m] = _mm256_fmadd_ps(a, b1, s1[m]); }
    }
#pragma clang loop unroll(full)
    for (int m = 0; m < M; ++m) { _mm256_storeu_ps(C + m * n, s0[m]); _mm256_storeu_ps(C + m * n + 8, s1[m]); }
}
static void fgemm(float* C, const float* A, const float* B, int m, int k, int n) {
    for (int i = 0; i < m;) {
        const int l = m - i, M = l >= 12 || l == 6 ? 6 : l > 6 ? (l + 1) / 2 : l;
        for (int j = 0; j < n; j += 16)
            switch (M) {
                case 6: fker<6>(C + i * n + j, A + i * k, B + j, k, n, k); break;
                case 5: fker<5>(C + i * n + j, A + i * k, B + j, k, n, k); break;
                case 4: fker<4>(C + i * n + j, A + i * k, B + j, k, n, k); break;
                case 3: fker<3>(C + i * n + j, A + i * k, B + j, k, n, k); break;
                case 2: fker<2>(C + i * n + j, A + i * k, B + j, k, n, k); break;
                case 1: fker<1>(C + i * n + j, A + i * k, B + j, k, n, k); break;
            }
        i += M;
    }
}
static void ftr(const float* a, int r, int c, float* b) {   // a[r][c] -> b[c][r], multiples of 8
    for (int i = 0; i < r; i += 8)
        for (int j = 0; j < c; j += 8) {
            __m256i x[8];
            for (int l = 0; l < 8; ++l) x[l] = _mm256_loadu_si256((const __m256i*) (a + (i + l) * c + j));
            tr8(x);
            for (int l = 0; l < 8; ++l) _mm256_storeu_si256((__m256i*) (b + (j + l) * r + i), x[l]);
        }
}

// ---- the recurrence of one value head (gdn.metal), its state as M[j][i] (value, key): n tokens in order
//   kv = S k;  e = (v - g kv) beta;  S = g S + e k;  o = S q / sqrt(128)
// Written as S = G (M + sum_u e_u k_u) over a block of up to 16 tokens, where G is the product of the decays: a block then needs M [k | q] and the
// products of its own k and q, and updates M once.
constexpr int GS = 128, GB = 16;
static void gdn_head(int n, float* M, const float* decay, const float* beta, const float* q, const float* k, const float* v, size_t stride, float* out, size_t os, float* tmp) {
    float *KQ = tmp, *KQT = KQ + 2 * GB * GS, *P = KQT + 2 * GB * GS, *PT = P + 2 * GB * GS, *E = PT + 2 * GB * GS, *W = E + GB * GS;
    const float scale = 1.0f / std::sqrt((float) GS);
    const auto ok = [](float g) { return g > 1e-25f && g < 1e25f; };
    const auto mul = [&](float g) { const __m256 s = _mm256_set1_ps(g); for (int i = 0; i < GS * GS; i += 8) _mm256_storeu_ps(M + i, _mm256_mul_ps(_mm256_loadu_ps(M + i), s)); };
    for (int tb = 0; tb < n;) {
        float G[GB];
        int m = 1;
        G[0] = decay[tb];
        if (!ok(G[0])) { mul(G[0] < 1.0f ? 0.0f : G[0]); G[0] = 1.0f; }
        while (m < GB && tb + m < n && ok(G[m - 1] * decay[tb + m])) { G[m] = G[m - 1] * decay[tb + m]; ++m; }
        const int m8 = (m + 7) / 8 * 8, w = 2 * m8;   // columns of the products: k then q, in eights
        std::memset(KQ, 0, sizeof(float) * (size_t) (w * GS));
        for (int t = 0; t < m; ++t) { std::memcpy(KQ + t * GS, k + (size_t) (tb + t) * stride, 4 * GS); std::memcpy(KQ + (m8 + t) * GS, q + (size_t) (tb + t) * stride, 4 * GS); }
        ftr(KQ, w, GS, KQT);
        std::memset(P, 0, sizeof(float) * (size_t) (w * GS)); fgemm(P, M, KQT, GS, GS, w);
        std::memset(W, 0, sizeof(float) * (size_t) (m * w)); fgemm(W, KQ, KQT, m, GS, w);
        ftr(P, GS, w, PT);
        std::memset(E + m * GS, 0, sizeof(float) * (size_t) ((m8 - m) * GS));
        for (int t = 0; t < m; ++t) {
            const float* vt = v + (size_t) (tb + t) * stride; float* o = out + (size_t) (tb + t) * os;
            const __m256 g = _mm256_set1_ps(G[t]), be = _mm256_set1_ps(beta[tb + t] / G[t]), gs = _mm256_set1_ps(G[t] * scale), wt = _mm256_set1_ps(W[t * w + m8 + t]);
            for (int j = 0; j < GS; j += 8) {
                __m256 a = _mm256_loadu_ps(PT + t * GS + j), b = _mm256_loadu_ps(PT + (m8 + t) * GS + j);
                for (int u = 0; u < t; ++u) { const __m256 e = _mm256_loadu_ps(E + u * GS + j); a = _mm256_fmadd_ps(e, _mm256_broadcast_ss(W + u * w + t), a); b = _mm256_fmadd_ps(e, _mm256_broadcast_ss(W + u * w + m8 + t), b); }
                const __m256 e = _mm256_mul_ps(_mm256_fnmadd_ps(g, a, _mm256_loadu_ps(vt + j)), be);
                _mm256_storeu_ps(E + t * GS + j, e);
                _mm256_storeu_ps(o + j, _mm256_mul_ps(gs, _mm256_fmadd_ps(e, wt, b)));
            }
        }
        ftr(E, m8, GS, P);   // P[j][u]
        fgemm(M, P, KQ, GS, m8, GS);
        mul(G[m - 1]);
        tb += m;
    }
}
// the same for one token: a pass that reads and writes the state once
static void gdn_head1(float* M, float g, float beta, const float* q, const float* k, const float* v, float* out) {
    const float scale = 1.0f / std::sqrt((float) GS);
    const __m256 vg = _mm256_set1_ps(g);
    for (int j = 0; j < GS; j += 2) {
        float *m0 = M + j * GS, *m1 = m0 + GS;
        _mm_prefetch((const char*) (m0 + 4 * GS), _MM_HINT_T0);
        __m256 a = _mm256_setzero_ps(), b = a, c = a, d = a;
        for (int i = 0; i < GS; i += 16) {
            const __m256 k0 = _mm256_loadu_ps(k + i), k1 = _mm256_loadu_ps(k + i + 8);
            a = _mm256_fmadd_ps(k0, _mm256_loadu_ps(m0 + i), a); b = _mm256_fmadd_ps(k1, _mm256_loadu_ps(m0 + i + 8), b);
            c = _mm256_fmadd_ps(k0, _mm256_loadu_ps(m1 + i), c); d = _mm256_fmadd_ps(k1, _mm256_loadu_ps(m1 + i + 8), d);
        }
        const __m256 e0 = _mm256_set1_ps((v[j] - g * hsum(_mm256_add_ps(a, b))) * beta), e1 = _mm256_set1_ps((v[j + 1] - g * hsum(_mm256_add_ps(c, d))) * beta);
        a = b = c = d = _mm256_setzero_ps();
        for (int i = 0; i < GS; i += 16) {
            const __m256 k0 = _mm256_loadu_ps(k + i), k1 = _mm256_loadu_ps(k + i + 8), q0 = _mm256_loadu_ps(q + i), q1 = _mm256_loadu_ps(q + i + 8);
            const __m256 x0 = _mm256_fmadd_ps(vg, _mm256_loadu_ps(m0 + i), _mm256_mul_ps(k0, e0)), y0 = _mm256_fmadd_ps(vg, _mm256_loadu_ps(m0 + i + 8), _mm256_mul_ps(k1, e0));
            const __m256 x1 = _mm256_fmadd_ps(vg, _mm256_loadu_ps(m1 + i), _mm256_mul_ps(k0, e1)), y1 = _mm256_fmadd_ps(vg, _mm256_loadu_ps(m1 + i + 8), _mm256_mul_ps(k1, e1));
            _mm256_storeu_ps(m0 + i, x0); _mm256_storeu_ps(m0 + i + 8, y0); _mm256_storeu_ps(m1 + i, x1); _mm256_storeu_ps(m1 + i + 8, y1);
            a = _mm256_fmadd_ps(x0, q0, a); b = _mm256_fmadd_ps(y0, q1, b); c = _mm256_fmadd_ps(x1, q0, c); d = _mm256_fmadd_ps(y1, q1, d);
        }
        out[j] = hsum(_mm256_add_ps(a, b)) * scale; out[j + 1] = hsum(_mm256_add_ps(c, d)) * scale;
    }
}
}  // namespace strata::metal_engine::simd
