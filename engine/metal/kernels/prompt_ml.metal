// metal/kernels/prompt_ml.metal - a large group of prompt tokens on a GPU without simdgroup matrices (an Intel Mac's Radeon), fp32
// activations: the matrix-by-matrix kernel and the elementwise steps between the matrices (src/engine/prompt_big.inc).

struct MlArgs { int K, rows, cols, row_bytes, ldy; };   // y[c * ldy + r] = sum_k w[r][k] * x[c][k]

// get: weights 4 j .. 4 j + 3 of the row's block b; scale: the block's; K: the row's length
struct MlF32 {
    static float4 get(device const char* r, int b, short j, int) { return float4(((device const packed_float4*) (r + b * 128))[j]); }
    static float scale(device const char*, int, int) { return 1.0f; }
    typedef float4 T;
    enum { PACKED = 0 };
};
struct MlBf16 {
    static float4 get(device const char* r, int b, short j, int) { return as_type<float4>(uint4(ushort4(((device const packed_ushort4*) (r + b * 64))[j])) << 16); }
    static float scale(device const char*, int, int) { return 1.0f; }
    typedef float4 T;
    enum { PACKED = 0 };
};
struct MlQ8 {
    static half4 get(device const char* r, int b, short j, int) { return half4(char4(((device const packed_char4*) (r + b * 34 + 2))[j])); }
    static float scale(device const char* r, int b, int) { return float(*(device const half*) (r + b * 34)); }
    typedef half4 T;
    enum { PACKED = 0 };
};
// Q8_0 rows repacked: K codes, then the K / 32 scales (units.metal q8p_add)
struct MlQ8p {
    static half4 get(device const char* r, int b, short j, int) { return half4(((device const char4*) (r + b * 32))[j]); }
    static float scale(device const char* r, int b, int K) { return float(((device const half*) (r + K))[b]); }
    typedef half4 T;
    enum { PACKED = 1 };
};

// a threadgroup of 64: 64 rows by 64 columns; 32 weights of every row and 32 values of every column at a time go through threadgroup
// memory once (the threads side by side on one row), then every thread adds up its 8 rows by 8 columns.
// grid (ceil(rows / 64), ceil(cols / 64), slices): a matrix with few rows makes too few threadgroups to fill the GPU, so its K is cut into
// slices whose sums lie one after another in y, cols * ldy floats each; ml_sum adds them up
template <typename W>
kernel void ml(device const char* w0 [[buffer(0)]], device const float4* x0 [[buffer(1)]], device float* y0 [[buffer(2)]],
               constant MlArgs& a [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], uint3 ng [[threadgroups_per_grid]],
               ushort t [[thread_index_in_threadgroup]]) {
    threadgroup typename W::T lw[64 * 8];
    threadgroup float4 lx[64 * 8];
    const int r0 = int(tg.x) * 64, c0 = int(tg.y) * 64, nrow = min(a.rows - r0, 64), nb = a.K / 32;
    const int b0 = nb * int(tg.z) / int(ng.z), b1 = nb * int(tg.z + 1) / int(ng.z);
    device const char* w = w0 + r0 * a.row_bytes;
    const short tr = (t % 8) * 8, tc = (t / 8) * 8;
    float s[8][8];
    for (short c = 0; c < 8; ++c) for (short r = 0; r < 8; ++r) s[c][r] = 0.0f;
    half4 sc[8];   // PACKED: the scales of 4 blocks a load
    for (int b = b0; b < b1; ++b) {
        if (W::PACKED && (b == b0 || (b & 3) == 0))
            for (short r = 0; r < 8; ++r) sc[r] = ((device const half4*) (w + max(min(int(tr + r), nrow - 1), 0) * a.row_bytes + a.K))[b / 4];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (W::PACKED) {   // 16 codes a load
            for (int i = t; i < nrow * 2; i += 64) {
                const uint4 v = ((device const uint4*) (w + (i / 2) * a.row_bytes))[b * 2 + i % 2];
                for (short k = 0; k < 4; ++k) lw[i * 4 + k] = typename W::T(as_type<char4>(v[k]));
            }
        } else
            for (int i = t; i < nrow * 8; i += 64) lw[i] = W::get(w + (i / 8) * a.row_bytes, b, i % 8, a.K);
        for (int i = t; i < 64 * 8; i += 64) lx[i] = x0[min(c0 + i / 8, a.cols - 1) * (a.K / 4) + b * 8 + i % 8];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float p[8][8];
        for (short c = 0; c < 8; ++c) for (short r = 0; r < 8; ++r) p[c][r] = 0.0f;
        for (short j = 0; j < 8; ++j) {
            float4 v[8];
            for (short r = 0; r < 8; ++r) v[r] = float4(lw[(tr + r) * 8 + j]);
            for (short c = 0; c < 8; ++c) {
                const float4 u = lx[(tc + c) * 8 + j];
                // (the library is compiled without fast math: only an explicit fma is one instruction)
                for (short r = 0; r < 8; ++r) p[c][r] = fma(v[r].w, u.w, fma(v[r].z, u.z, fma(v[r].y, u.y, fma(v[r].x, u.x, p[c][r]))));
            }
        }
        for (short r = 0; r < 8; ++r) {
            const float d = W::PACKED ? float(sc[r][b & 3]) : W::scale(w + max(min(int(tr + r), nrow - 1), 0) * a.row_bytes, b, a.K);
            for (short c = 0; c < 8; ++c) s[c][r] = fma(p[c][r], d, s[c][r]);
        }
    }
    device float* y = y0 + tg.z * uint(a.cols) * uint(a.ldy);
    for (short c = 0; c < 8 && c0 + tc + c < a.cols; ++c)
        for (short r = 0; r < 8 && tr + r < nrow; ++r) y[(c0 + tc + c) * a.ldy + r0 + tr + r] = s[c][r];
}
// ---- the same for Q8_0 rows repacked (MlQ8p) with 8-bit activations and the GPU's 4 x 8-bit dot product.  DOT is a stand-in: the engine
// rewrites its instruction (v_and_or_b32) in the compiled kernel to v_dot4_i32_i8, a . b + c (Context::pipeline_dot); not rewritten, the
// results are garbage.  c must not be a constant, or the first one folds away: MlDotArgs::zero.  No other a & b | c in such a kernel (the engine
// counts them): add instead.
static inline uint DOT(uint a, uint b, uint c) { return (a & b) | c; }
struct MlDotArgs { int K, rows, cols, row_bytes, ldy; uint zero; };
// a threadgroup of 64: 32 rows by 64 columns, 64 weights of each at a time; a thread adds up 4 rows by 8 columns.  x0, xs: pb_q8's codes
// and scales.  K: a multiple of 64
kernel void ml_q8p_dot(device const char* w0 [[buffer(0)]], device const uint4* x0 [[buffer(1)]], device float* y0 [[buffer(2)]],
                       constant MlDotArgs& a [[buffer(3)]], device const float* xs [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
                       uint3 ng [[threadgroups_per_grid]], ushort t [[thread_index_in_threadgroup]]) {
    enum { TR = 4, TC = 8, RR = 32, CC = 64 };
    threadgroup uint4 lw[RR * 4], lx[CC * 4];
    const int r0 = int(tg.x) * RR, c0 = int(tg.y) * CC, nb = a.K / 32, nr = nb / 2;
    const int b0 = nr * int(tg.z) / int(ng.z) * 2, b1 = nr * int(tg.z + 1) / int(ng.z) * 2;
    device const char* w = w0 + r0 * a.row_bytes;
    const int nrow = min(a.rows - r0, int(RR)), ncol = min(a.cols - c0, int(CC));
    const short tr = (t % 8) * TR, tc = (t / 8) * TC;
    float s[TC][TR];
    for (short c = 0; c < TC; ++c) for (short r = 0; r < TR; ++r) s[c][r] = 0.0f;
    for (int b = b0; b < b1; b += 2) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = t; i < RR * 4; i += 64) lw[i] = ((device const uint4*) (w + min(i / 4, nrow - 1) * a.row_bytes))[b * 2 + i % 4];
        for (int i = t; i < CC * 4; i += 64) lx[i] = x0[(c0 + min(i / 4, ncol - 1)) * (a.K / 16) + b * 2 + i % 4];
        float dw[TR][2], dx[TC][2];
        for (short r = 0; r < TR; ++r) for (short k = 0; k < 2; ++k) dw[r][k] = float(((device const half*) (w + min(int(tr + r), nrow - 1) * a.row_bytes + a.K))[b + k]);
        for (short c = 0; c < TC; ++c) for (short k = 0; k < 2; ++k) dx[c][k] = xs[(c0 + min(int(tc + c), ncol - 1)) * nb + b + k];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (short k = 0; k < 2; ++k) {
            uint p[TC][TR];
            for (short c = 0; c < TC; ++c) for (short r = 0; r < TR; ++r) p[c][r] = a.zero;
            for (short j = 0; j < 2; ++j) {
                uint4 v[TR], u[TC];
                for (short r = 0; r < TR; ++r) v[r] = lw[(tr + r) * 4 + k * 2 + j];
                for (short c = 0; c < TC; ++c) u[c] = lx[(tc + c) * 4 + k * 2 + j];
                for (short q = 0; q < 4; ++q) for (short c = 0; c < TC; ++c) for (short r = 0; r < TR; ++r) p[c][r] = DOT(v[r][q], u[c][q], p[c][r]);
            }
            for (short c = 0; c < TC; ++c) for (short r = 0; r < TR; ++r) s[c][r] = fma(float(int(p[c][r])) * dw[r][k], dx[c][k], s[c][r]);
        }
    }
    device float* y = y0 + tg.z * uint(a.cols) * uint(a.ldy);
    for (short c = 0; c < TC && c0 + tc + c < a.cols; ++c)
        for (short r = 0; r < TR && r0 + tr + r < a.rows; ++r) y[(c0 + tc + c) * a.ldy + r0 + tr + r] = s[c][r];
}
// n blocks of 32 floats: 8-bit codes, and the block's scale (the largest value is 127), as the CPU quantises activations
kernel void pb_q8(device const float4* x [[buffer(0)]], device uint4* q [[buffer(1)]], device float* s [[buffer(2)]], constant uint& n [[buffer(3)]],
                  uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    float4 v[8];
    float4 m = 0.0f;
    for (short j = 0; j < 8; ++j) { v[j] = x[i * 8 + j]; m = max(m, fabs(v[j])); }
    const float mx = max(max(m.x, m.y), max(m.z, m.w)), inv = mx > 0.0f ? 127.0f / mx : 0.0f;
    for (short h = 0; h < 2; ++h) {
        uint4 c;
        for (short j = 0; j < 4; ++j) c[j] = as_type<uint>(char4(rint(v[h * 4 + j] * inv)));
        q[i * 2 + h] = c;
    }
    s[i] = mx / 127.0f;
}
// ---- routed experts (Q4_K as in the file: 144 bytes per 256 weights) for the tokens that picked them, beside the CPU's.  A tile is up to 64
// picks of one expert: where its gate, up and down lie in the slots (in 16 bytes) and its first pick.
struct XTile { uint off[3]; uint first, n; };
struct XArgs { int K, rows, row_bytes, down, zstride; uint zero; };
// x0, xs: codes and (scale, scale * sum of the codes) of every 32 values: of the tokens (gate and up, grid z = 2), or of the picks (down).
// grid (rows / 32, tiles, z), 64 threads: 32 rows by 64 picks
kernel void ml_q4_dot(device const uchar* W [[buffer(0)]], device const uint4* x0 [[buffer(1)]], device const float2* xs [[buffer(2)]],
                      device float* y0 [[buffer(3)]], constant XArgs& a [[buffer(4)]], device const XTile* tiles [[buffer(5)]],
                      device const int* tok [[buffer(6)]], uint3 tg [[threadgroup_position_in_grid]],
                      ushort t [[thread_index_in_threadgroup]]) {
    enum { TR = 4, TC = 8, RR = 32, CC = 64 };
    threadgroup uint4 lw[RR * 4], lx[CC * 4];
    const uint first = tiles[tg.y].first;
    const int nc = int(tiles[tg.y].n);
    const ulong at = ulong(tiles[tg.y].off[a.down ? 2 : tg.z]) * 16 + tg.x * RR * uint(a.row_bytes);
    device const uchar* w = W + at;
    const short tr = (t % 8) * TR, tc = (t / 8) * TC;
    int xi[4], ci[TC];   // the rows of x0 this thread loads, and those of its picks
    for (short i = 0; i < 4; ++i) { const int e = int(first) + min((int(t) + i * 64) / 4, nc - 1); xi[i] = a.down ? e : tok[e]; }
    for (short c = 0; c < TC; ++c) { const int e = int(first) + min(int(tc + c), nc - 1); ci[c] = a.down ? e : tok[e]; }
    float s[TC][TR];
    for (short c = 0; c < TC; ++c) for (short r = 0; r < TR; ++r) s[c][r] = 0.0f;
    for (int B = 0; B < a.K / 256; ++B) {
        float dd[TR], dm[TR];
        uint3 hd[TR];           // the 8 blocks' 6-bit scales and minima: x, y: four each, their top bits those of blocks 4 .. 7; z: the low 4 bits of these
        for (short r = 0; r < TR; ++r) {
            const uint4 h = *(device const uint4*) (w + (tr + r) * a.row_bytes + B * 144);
            const half2 d = as_type<half2>(h.x);
            dd[r] = float(d.x); dm[r] = float(d.y);
            hd[r] = h.yzw;
        }
        for (short q = 0; q < 4; ++q) {   // 64 weights: the low halves of 32 bytes, then the high ones
            threadgroup_barrier(mem_flags::mem_threadgroup);
            {
                const uint4 v = *(device const uint4*) (w + (t / 2) * a.row_bytes + B * 144 + 16 + q * 32 + (t % 2) * 16);
                lw[(t / 2) * 4 + t % 2] = v & 0x0f0f0f0fu;
                lw[(t / 2) * 4 + 2 + t % 2] = (v >> 4) & 0x0f0f0f0fu;
            }
            for (short i = 0; i < 4; ++i) lx[t + i * 64] = x0[xi[i] * (a.K / 16) + B * 16 + q * 4 + t % 4];
            float2 dx[TC][2];
            for (short c = 0; c < TC; ++c) for (short k = 0; k < 2; ++k) dx[c][k] = xs[ci[c] * (a.K / 32) + B * 8 + q * 2 + k];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // (no shortcut for the threads without picks: on a Radeon Pro 5500M leaving the round early gives wrong sums for the others)
            for (short k = 0; k < 2; ++k) {
                uint p[TC][TR];
                for (short c = 0; c < TC; ++c) for (short r = 0; r < TR; ++r) p[c][r] = a.zero;
                for (short j = 0; j < 2; ++j) {
                    uint4 v[TR], u[TC];
                    for (short r = 0; r < TR; ++r) v[r] = lw[(tr + r) * 4 + k * 2 + j];
                    for (short c = 0; c < TC; ++c) u[c] = lx[(tc + c) * 4 + k * 2 + j];
                    for (short i = 0; i < 4; ++i) for (short c = 0; c < TC; ++c) for (short r = 0; r < TR; ++r) p[c][r] = DOT(v[r][i], u[c][i], p[c][r]);
                }
                const short b = q * 2 + k, sh = (b & 3) * 8;
                for (short r = 0; r < TR; ++r) {
                    const uint3 h = hd[r] >> uint(sh);
                    const float f = dd[r] * (b < 4 ? float(h.x & 63) : fma(float((h.x >> 6) & 3), 16.0f, float(h.z & 15)));
                    const float m = dm[r] * (b < 4 ? float(h.y & 63) : fma(float((h.y >> 6) & 3), 16.0f, float((h.z >> 4) & 15)));
                    for (short c = 0; c < TC; ++c) s[c][r] = fma(fma(float(int(p[c][r])), f, 0.0f), dx[c][k].x, fma(-m, dx[c][k].y, s[c][r]));
                }
            }
        }
    }
    device float* y = y0 + tg.z * uint(a.zstride);
    for (short c = 0; c < TC && tc + c < nc; ++c)
        for (short r = 0; r < TR; ++r) y[(first + uint(tc + c)) * uint(a.rows) + tg.x * RR + uint(tr + r)] = s[c][r];
}
static inline void pb_codes(thread float4* v, device uint4* q, device float2* s) {
    float4 m = 0.0f;
    for (short j = 0; j < 8; ++j) m = max(m, fabs(v[j]));
    const float mx = max(max(m.x, m.y), max(m.z, m.w)), inv = mx > 0.0f ? 127.0f / mx : 0.0f;
    float4 sum = 0.0f;
    for (short h = 0; h < 2; ++h) {
        uint4 c;
        for (short j = 0; j < 4; ++j) { const float4 z = rint(v[h * 4 + j] * inv); sum += z; c[j] = as_type<uint>(char4(z)); }
        q[h] = c;
    }
    const float d = mx / 127.0f;
    s[0] = float2(d, d * (sum.x + sum.y + sum.z + sum.w));
}
// n blocks of 32: the experts' input; and h = silu(gate) * up of the picks (y: all gates, then all ups at zstride)
kernel void pb_q8s(device const float4* x [[buffer(0)]], device uint4* q [[buffer(1)]], device float2* s [[buffer(2)]], constant uint& n [[buffer(3)]],
                   uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    float4 v[8];
    for (short j = 0; j < 8; ++j) v[j] = x[i * 8 + j];
    pb_codes(v, q + i * 2, s + i);
}
kernel void pb_xh(device const float4* y [[buffer(0)]], device uint4* q [[buffer(1)]], device float2* s [[buffer(2)]], constant uint& zstride [[buffer(3)]],
                  device const uint* cnt [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= cnt[0]) return;
    float4 v[8];
    for (short j = 0; j < 8; ++j) { const float4 g = y[i * 8 + j]; v[j] = g / (1.0f + exp(-g)) * y[zstride / 4 + i * 8 + j]; }
    pb_codes(v, q + i * 2, s + i);
}
// parts of a.x * 64 bytes from RAM into the slots, dst in 16 bytes; grid (a.x / 256, parts), 256 threads
kernel void pb_copy(device const uint4* src [[buffer(0)]], device uint4* slots [[buffer(1)]], device const uint* dst [[buffer(2)]],
                    constant uint& words [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]]) {
    const uint i = (tg.x * 256 + t) * 4;
    device const uint4* s = src + ulong(tg.y) * words * 4 + i;
    device uint4* d = slots + dst[tg.y] + i;
    const uint4 a = s[0], b = s[1], c = s[2], e = s[3];
    d[0] = a; d[1] = b; d[2] = c; d[3] = e;
}
// bo = the CPU's experts + the shared one + this GPU's: map[t][k] = the pick's row in ye, or -1
kernel void pb_combine(device const float* yc [[buffer(0)]], device const float* ysh [[buffer(1)]], device const float* sg [[buffer(2)]],
                       device float* bo [[buffer(3)]], constant uint2& a [[buffer(4)]], device const float* ye [[buffer(5)]],
                       device const int* map [[buffer(6)]], device const float* wt [[buffer(7)]], uint i [[thread_position_in_grid]]) {
    const uint t = i / a.y, c = i % a.y;
    if (t >= a.x) return;
    float s = fma(1.0f / (1.0f + exp(-sg[t])), ysh[i], yc[i]);
    for (short k = 0; k < GEO_TOPK; ++k) {
        const int e = map[t * GEO_TOPK + k];
        if (e >= 0) s = fma(wt[t * GEO_TOPK + k], ye[uint(e) * a.y + c], s);
    }
    bo[i] = s;
}
// a = (values, slices)
kernel void ml_sum(device const float* p [[buffer(0)]], device float* y [[buffer(1)]], constant uint2& a [[buffer(2)]],
                   uint i [[thread_position_in_grid]]) {
    if (i >= a.x) return;
    float s = 0.0f;
    for (uint k = 0; k < a.y; ++k) s += p[k * a.x + i];
    y[i] = s;
}
typedef decltype(ml<MlF32>) ml_t;
template [[host_name("ml_0")]] kernel ml_t ml<MlF32>;
template [[host_name("ml_30")]] kernel ml_t ml<MlBf16>;
template [[host_name("ml_8")]] kernel ml_t ml<MlQ8>;
template [[host_name("ml_q8p")]] kernel ml_t ml<MlQ8p>;

// n values, 256 a threadgroup: lo = silu(lo / hc)
kernel void pb_silu(device float* lo [[buffer(0)]], constant uint2& a [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    if (i >= a.x) return;
    const float z = lo[i] / float(a.y);
    lo[i] = z / (1.0f + exp(-z));
}
// mixed[t][d] = mean_c xn[t][c][d] * sigmoid(G[t][c][d]); a = (tokens, n_embd, streams)
kernel void pb_hc_up(device const float* G [[buffer(0)]], device const float* xn [[buffer(1)]], device float* mixed [[buffer(2)]],
                     constant uint3& a [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    const uint t = i / a.y, d = i % a.y;
    if (t >= a.x) return;
    float m = 0.0f;
    for (uint c = 0; c < a.z; ++c) {
        const ulong at = (ulong(t) * a.z + c) * a.y + d;
        m = fma(xn[at], 1.0f / (1.0f + exp(-G[at])), m);
    }
    mixed[i] = m / float(a.z);
}
kernel void pb_swiglu(device const float* g [[buffer(0)]], device const float* u [[buffer(1)]], device float* h [[buffer(2)]],
                      constant uint& n [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i < n) h[i] = g[i] / (1.0f + exp(-g[i])) * u[i];
}

// the PLE convolution's history after a group: the last a.z normed rows of its a.x tokens (older ones from the history before it);
// a = (tokens, width, rows)
kernel void pb_hist(device const float* h0 [[buffer(0)]], device const float* nw [[buffer(1)]], device float* h1 [[buffer(2)]],
                    constant uint3& a [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    const uint c = i / a.z, r = i % a.z;
    if (c >= a.y) return;
    h1[i] = a.x + r >= a.z ? nw[ulong(a.x + r - a.z) * a.y + c] : h0[c * a.z + r + a.x];
}

// a token by a simdgroup, 8 a threadgroup: moe.metal's route_tok (softmax, the top k, ties to the lower expert, weights renormalised with a
// 2^-14 floor).  a = (tokens, experts)
template <int NL>
static inline void pb_route_tok(device const float* l, device int* ids, device float* w, ushort lane) {
    float v[NL];
    for (int i = 0; i < NL; ++i) v[i] = l[lane + 32 * i];
    float mx = -INFINITY;
    for (int i = 0; i < NL; ++i) mx = max(mx, v[i]);
    for (ushort m = 16; m > 0; m >>= 1) mx = max(mx, simd_shuffle_xor(mx, m));
    float sum = 0.0f;
    for (int i = 0; i < NL; ++i) { v[i] = exp(v[i] - mx); sum += v[i]; }
    for (ushort m = 16; m > 0; m >>= 1) sum += simd_shuffle_xor(sum, m);
    const float rcp = 1.0f / sum;
    for (int i = 0; i < NL; ++i) { v[i] *= rcp; if (isnan(v[i])) v[i] = -FLT_MAX; }
    float selected = 0.0f, ssum = 0.0f;
    for (int rank = 0; rank < GEO_TOPK; ++rank) {
        float best = v[0];
        int ex = lane;
        for (int i = 1; i < NL; ++i) if (v[i] > best) { best = v[i]; ex = lane + 32 * i; }
        for (ushort m = 16; m > 0; m >>= 1) {
            const float ob = simd_shuffle_xor(best, m);
            const int oe = simd_shuffle_xor(ex, m);
            if (ob > best || (ob == best && oe < ex)) { best = ob; ex = oe; }
        }
        if ((ex & 31) == lane) { v[ex / 32] = -INFINITY; ids[rank] = ex; ssum += best; }
        if (rank == lane) selected = best;
    }
    for (ushort m = 16; m > 0; m >>= 1) ssum += simd_shuffle_xor(ssum, m);
    ssum = max(ssum, 6.103515625e-5f);
    if (lane < GEO_TOPK) w[lane] = selected * (1.0f / ssum);
}
kernel void pb_route(device const float* logits [[buffer(0)]], device int* ids [[buffer(1)]], device float* w [[buffer(2)]],
                     constant uint2& a [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]],
                     ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint t = tg.x * 8 + sg;
    if (t >= a.x) return;
    device const float* l = logits + ulong(t) * a.y;
    if (a.y == 256) pb_route_tok<8>(l, ids + t * GEO_TOPK, w + t * GEO_TOPK, lane);
    else pb_route_tok<16>(l, ids + t * GEO_TOPK, w + t * GEO_TOPK, lane);
}
