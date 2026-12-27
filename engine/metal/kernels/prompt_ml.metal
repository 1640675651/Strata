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
