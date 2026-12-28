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
// The columns' codes and scales lie side by side in groups of 8 (pb_q8): x[c / 8][16 values][c % 8], xs[c / 8][32 values][c % 8].
struct X8 { uint4 v[8]; };
struct S8 { float v[8]; };
struct F8 { float2 v[8]; };
// a threadgroup of 128: 64 rows by 32 columns, 128 weights of each row at a time through threadgroup memory.  A simdgroup has 8 of the columns, read
// through `constant` as scalars (simd_broadcast_first makes their index one), and each of its lanes two rows: nothing is added up across lanes, and
// a value loaded once serves 64 rows.  Radeon Pro 5500M: 4.1 T multiply-adds a second (2048 x 8192 by 512), 2.3 with both sides in threadgroup
// memory; the instruction alone 8.7.  Indices that are sums of disjoint bits would become v_and_or_b32: `+ a.zero` keeps them additions.
// K: a multiple of 128.  grid (ceil(cols / 32), ceil(rows / 64), slices)
kernel void ml_q8p_dot(device const char* w0 [[buffer(0)]], constant X8* x0 [[buffer(1)]], device float* y0 [[buffer(2)]],
                       constant MlDotArgs& a [[buffer(3)]], constant S8* xs [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
                       uint3 ng [[threadgroups_per_grid]], ushort t [[thread_index_in_threadgroup]]) {
    enum { TR = 2, TC = 8, RR = 64, RB = 4, H = 8 };
    threadgroup uint4 lw[H * RR];
    const ushort lane = t & 31;
    const uint cg = simd_broadcast_first(tg.x * 4 + t / 32), nb = uint(a.K) / 32, nr = nb / RB;
    const uint b0 = nr * tg.z / ng.z * RB, b1 = nr * (tg.z + 1) / ng.z * RB;
    const uint r0 = tg.y * RR, last = uint(a.rows) - 1;
    const uint cgx = min(cg, (uint(a.cols) - 1) / TC);
    constant X8* x = x0 + cgx * nb * 2;
    constant S8* xd = xs + cgx * nb;
    float s[TR][TC];
    for (short r = 0; r < TR; ++r) for (short c = 0; c < TC; ++c) s[r][c] = 0.0f;
    for (uint b = b0; b < b1; b += RB) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (ushort i = 0; i < 4; ++i) {   // a row's 128 bytes by 8 threads side by side
            const ushort n = t + i * 128, r = n / H, h = n % H;
            lw[(h * TR + (r % TR + a.zero)) * 32 + (r / TR + a.zero)] = ((device const uint4*) (w0 + min(r0 + r, last) * uint(a.row_bytes)))[b * 2 + h];
        }
        half4 dw[TR];
        for (short r = 0; r < TR; ++r) dw[r] = ((device const half4*) (w0 + min(r0 + lane * TR + r, last) * uint(a.row_bytes) + a.K))[b / 4];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (short k = 0; k < RB; ++k) {
            uint p[TR][TC];
            for (short r = 0; r < TR; ++r) for (short c = 0; c < TC; ++c) p[r][c] = a.zero;
            const X8 u0 = x[(b + k) * 2], u1 = x[(b + k) * 2 + 1];
            const S8 dx = xd[b + k];
            uint4 v0[TR], v1[TR];
            for (short r = 0; r < TR; ++r) { v0[r] = lw[(k * 2 * TR + r) * 32 + lane]; v1[r] = lw[((k * 2 + 1) * TR + r) * 32 + lane]; }
            for (short q = 0; q < 4; ++q) for (short c = 0; c < TC; ++c) for (short r = 0; r < TR; ++r) p[r][c] = DOT(v0[r][q], u0.v[c][q], p[r][c]);
            for (short q = 0; q < 4; ++q) for (short c = 0; c < TC; ++c) for (short r = 0; r < TR; ++r) p[r][c] = DOT(v1[r][q], u1.v[c][q], p[r][c]);
            for (short r = 0; r < TR; ++r) {
                const float d = float(dw[r][k]);
                for (short c = 0; c < TC; ++c) s[r][c] = fma(float(int(p[r][c])) * d, dx.v[c], s[r][c]);
            }
        }
    }
    device float* y = y0 + tg.z * uint(a.cols) * uint(a.ldy);
    for (short r = 0; r < TR; ++r) if (r0 + lane * TR + r <= last)
        for (short c = 0; c < TC; ++c) if (cg * TC + c < uint(a.cols)) y[(cg * TC + c) * uint(a.ldy) + r0 + lane * TR + r] = s[r][c];
}
// a.x blocks of 32 floats, a.y a column: 8-bit codes, and the block's scale (the largest value is 127), as the CPU quantises activations; laid
// out as ml_q8p_dot reads them
kernel void pb_q8(device const float4* x [[buffer(0)]], device uint4* q [[buffer(1)]], device float* s [[buffer(2)]], constant uint2& a [[buffer(3)]],
                  uint i [[thread_position_in_grid]]) {
    if (i >= a.x) return;
    float4 v[8];
    float4 m = 0.0f;
    for (short j = 0; j < 8; ++j) { v[j] = x[i * 8 + j]; m = max(m, fabs(v[j])); }
    const float mx = max(max(m.x, m.y), max(m.z, m.w)), inv = mx > 0.0f ? 127.0f / mx : 0.0f;
    const uint c = i / a.y, at = (c / 8 * a.y + i % a.y) * 8 + c % 8;
    for (short h = 0; h < 2; ++h) {
        uint4 z;
        for (short j = 0; j < 4; ++j) z[j] = as_type<uint>(char4(rint(v[h * 4 + j] * inv)));
        q[(at / 8 * 2 + h) * 8 + at % 8] = z;
    }
    s[at] = mx / 127.0f;
}
// ---- routed experts (as in the file, 256 weights a block) for the tokens that picked them, beside the CPU's.  A tile is up to 32
// picks of one expert: where its gate, up and down lie in the slots (in 16 bytes) and its first pick, a multiple of 8.
struct XTile { uint off[3]; uint first, n; };
struct XArgs { int K, rows, row_bytes, down, zstride; uint zero; };
// The formats.  get: 32 weights as signed bytes, 16 a word, out of half a block's 128 (h: which 32), and what their sum is scaled by: (scale, minus
// the minimum), or Q6_K's two scales, one for each 16.
struct XQ4K {   // d, dm | 8 scales and minima in 6 bits | 4-bit codes: 32 bytes hold 64, the low halves first
    enum { BB = 144, TAB = 1, TWO = 0 };
    static inline float2 head(uint4 hd, uint H, uint h) {
        const half2 d = as_type<half2>(hd.x);
        const uint3 g = hd.yzw >> uint(h * 8);
        const float f = float(d.x) * (H == 0 ? float(g.x & 63) : fma(float((g.x >> 6) & 3), 16.0f, float(g.z & 15)));
        const float m = float(d.y) * (H == 0 ? float(g.y & 63) : fma(float((g.y >> 6) & 3), 16.0f, float((g.z >> 4) & 15)));
        return float2(f, -m);
    }
    static inline float2 get(device const uchar* p, uint H, uint h, uint z, thread uint4& lo, thread uint4& hi, threadgroup const uint*) {
        device const uint4* q = (device const uint4*) p;
        const uint4 hd = q[0], v = q[1 + H * 4 + h];
        lo = v & 0x0f0f0f0fu;
        hi = (v >> 4) & 0x0f0f0f0fu;
        return head(hd, H, h);
    }
};
struct XQ5K {   // as Q4_K, the codes' fifth bits before them: 32 bytes, one bit for each 32 weights
    enum { BB = 176, TAB = 1, TWO = 0 };
    static inline float2 get(device const uchar* p, uint H, uint h, uint z, thread uint4& lo, thread uint4& hi, threadgroup const uint*) {
        device const uint4* q = (device const uint4*) p;
        const uint4 hd = q[0], v = q[3 + H * 4 + h], t = q[1 + h % 2] >> uint((H * 2 + h / 2) * 2);
        lo = (v & 0x0f0f0f0fu) + z + (t & 0x01010101u) * 16u;
        hi = ((v >> 4) & 0x0f0f0f0fu) + z + ((t >> 1) & 0x01010101u) * 16u;
        return XQ4K::head(hd, H, h);
    }
};
struct XQ6K {   // 64 bytes hold the low 4 bits of 128 codes, the low halves first; 32 bytes their upper 2; 16 scales; d.  A block is 210 bytes: its words may
    // lie across the 4-byte ones a buffer is read in
    enum { BB = 210, TAB = 1, TWO = 1 };
    static inline uint4 at16(device const uchar* p, uint o) {   // 16 bytes at p + o; p a multiple of 2
        const uint s = uint(ulong(p) & 2);
        device const uint* q = (device const uint*) (p - s + o);
        const uint4 a = *(device const packed_uint4*) q;
        if (s == 0) return a;
        return (a >> 16) + (uint4(a.yzw, q[4]) << 16);
    }
    static inline float2 get(device const uchar* p, uint H, uint h, uint z, thread uint4& lo, thread uint4& hi, threadgroup const uint*) {
        const uint4 v = at16(p, H * 64 + h * 16), t = at16(p, 128 + H * 32 + (h % 2) * 16) >> uint((h / 2) * 2);
        // code - 32: + 0x60, then the top bit turned, stays inside its byte
        lo = ((v & 0x0f0f0f0fu) + z + (t & 0x03030303u) * 16u + 0x60606060u) ^ 0x80808080u;
        hi = (((v >> 4) & 0x0f0f0f0fu) + z + ((t >> 4) & 0x03030303u) * 16u + 0x60606060u) ^ 0x80808080u;
        const float d = float(as_type<half>(*(device const ushort*) (p + 208)));
        return d * float2(as_type<char2>(*(device const ushort*) (p + 192 + H * 8 + h * 2)));
    }
};
struct XIQ4 {   // d, 8 scales in 4 + 2 bits | 4-bit codes of a table of values: 16 bytes hold 32, the low halves first
    enum { BB = 136, TAB = 256, TWO = 0 };
    static inline uint4 look(uint4 v, uint z, threadgroup const uint* tab) {   // 4 codes a word -> 4 values
        const uint4 w = v + z + (v >> 4);   // two codes in a byte
        return uint4(tab[w.x & 255], tab[w.y & 255], tab[w.z & 255], tab[w.w & 255])
             + (uint4(tab[(w.x >> 16) & 255], tab[(w.y >> 16) & 255], tab[(w.z >> 16) & 255], tab[(w.w >> 16) & 255]) << 16);
    }
    static inline float2 get(device const uchar* p, uint H, uint h, uint z, thread uint4& lo, thread uint4& hi, threadgroup const uint* tab) {
        const uint2 hd = *(device const packed_uint2*) p;
        const uint4 v = *(device const packed_uint4*) (p + 8 + H * 64 + h * 16);
        lo = look(v & 0x0f0f0f0fu, z, tab);
        hi = look((v >> 4) & 0x0f0f0f0fu, z, tab);
        const uint i = H * 4 + h;
        return float2(float(as_type<half2>(hd.x).x) * (fma(float((hd.x >> (16 + 2 * i)) & 3), 16.0f, float((hd.y >> (4 * i)) & 15)) - 32.0f), 0.0f);
    }
};
constant char kIq4[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
// x0, xs: codes and (scale, scale * sum of the codes) of every 32 values of the picks, in groups of 8 as for ml_q8p_dot (pb_xq, pb_xh).
// As ml_q8p_dot: 64 rows by 32 picks, 128 weights a round, and the blocks' scales and minima through threadgroup memory too.
// grid (rows / 64, tiles, z = 2: gate and up), 128 threads
template <typename W>
kernel void ml_x_dot(device const uchar* W0 [[buffer(0)]], constant X8* x0 [[buffer(1)]], constant F8* xs [[buffer(2)]],
                     device float* y0 [[buffer(3)]], constant XArgs& a [[buffer(4)]], constant XTile* tiles [[buffer(5)]],
                     uint3 tg [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]]) {
    enum { TR = 2, TC = 8, RR = 64 };
    threadgroup uint4 lw[RR * 8];
    threadgroup float2 lf[RR * 4];      // the scales and minima of the round's 4 blocks
    threadgroup uint tab[W::TAB];
    if (W::TAB > 1) for (ushort i = 0; i < 2; ++i) {   // two codes (the second in the upper half byte) -> two values
        const ushort k = t * 2 + i;
        tab[k + a.zero] = uint(uchar(kIq4[k & 15])) + a.zero + uint(uchar(kIq4[k >> 4])) * 256u;
    }
    const ushort lane = t & 31;
    const uint sg = simd_broadcast_first(uint(t / 32));
    const uint first = tiles[tg.y].first, nc = tiles[tg.y].n;
    device const uchar* w = W0 + ulong(tiles[tg.y].off[a.down ? 2 : tg.z]) * 16 + tg.x * RR * uint(a.row_bytes);
    const uint g8 = first / 8 + min(sg, (nc - 1) / 8), nb = uint(a.K) / 32;
    constant X8* x = x0 + g8 * (nb * 2);
    constant F8* xd = xs + g8 * nb;
    float s[TR][TC];
    for (short r = 0; r < TR; ++r) for (short c = 0; c < TC; ++c) s[r][c] = 0.0f;
    for (uint B = 0; B < uint(a.K) / 256; ++B) {
        for (uint H = 0; H < 2; ++H) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (ushort i = 0; i < 2; ++i) {
                const uint n = uint(t) + i * 128, r = n / 4 + a.zero, h = n % 4 + a.zero;   // 32 weights of a row
                uint4 v0, v1;
                const float2 f = W::get(w + r * uint(a.row_bytes) + B * W::BB, H, h, a.zero, v0, v1, tab);
                lf[((h + a.zero) * 2 + (r % 2 + a.zero)) * 32 + (r / 2 + a.zero)] = f;
                // lw: 16 weights each, in their order.  IQ4_XS keeps 32 together, Q6_K 128, the others 64
                const uint j0 = W::TAB > 1 ? h * 2 : W::TWO ? h : (h / 2) * 4 + h % 2, j1 = W::TAB > 1 ? h * 2 + 1 : W::TWO ? h + 4 : j0 + 2;
                lw[((j0 + a.zero) * 2 + (r % 2 + a.zero)) * 32 + (r / 2 + a.zero)] = v0;
                lw[((j1 + a.zero) * 2 + (r % 2 + a.zero)) * 32 + (r / 2 + a.zero)] = v1;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint k = 0; k < 4; ++k) {
                uint p[TR][TC], p1[TR][TC];
                for (short r = 0; r < TR; ++r) for (short c = 0; c < TC; ++c) p[r][c] = a.zero;
                const uint bb = B * 8 + H * 4 + k;
                const X8 u0 = x[bb * 2], u1 = x[bb * 2 + 1];
                const F8 dx = xd[bb];
                uint4 v0[TR], v1[TR];
                for (short r = 0; r < TR; ++r) { v0[r] = lw[(k * 2 * 2 + r) * 32 + lane]; v1[r] = lw[((k * 2 + 1) * 2 + r) * 32 + lane]; }
                for (short q = 0; q < 4; ++q) for (short c = 0; c < TC; ++c) for (short r = 0; r < TR; ++r) p[r][c] = DOT(v0[r][q], u0.v[c][q], p[r][c]);
                if (W::TWO) for (short c = 0; c < TC; ++c) for (short r = 0; r < TR; ++r) { p1[r][c] = p[r][c]; p[r][c] = a.zero; }
                for (short q = 0; q < 4; ++q) for (short c = 0; c < TC; ++c) for (short r = 0; r < TR; ++r) p[r][c] = DOT(v1[r][q], u1.v[c][q], p[r][c]);
                for (short r = 0; r < TR; ++r) {
                    const float2 f = lf[(k * 2 + r) * 32 + lane];
                    if (W::TWO) for (short c = 0; c < TC; ++c) s[r][c] = fma(fma(float(int(p1[r][c])), f.x, float(int(p[r][c])) * f.y), dx.v[c].x, s[r][c]);
                    else if (W::TAB > 1) for (short c = 0; c < TC; ++c) s[r][c] = fma(float(int(p[r][c])) * f.x, dx.v[c].x, s[r][c]);
                    else for (short c = 0; c < TC; ++c) s[r][c] = fma(float(int(p[r][c])) * f.x, dx.v[c].x, fma(f.y, dx.v[c].y, s[r][c]));
                }
            }
        }
    }
    device float* y = y0 + tg.z * uint(a.zstride);
    for (short c = 0; c < TC; ++c) if (sg * TC + c < nc)
        for (short r = 0; r < TR; ++r) y[(first + sg * TC + c) * uint(a.rows) + tg.x * RR + (lane + a.zero) * TR + r] = s[r][c];
}
template [[host_name("ml_x12_dot")]] kernel decltype(ml_x_dot<XQ4K>) ml_x_dot<XQ4K>;
template [[host_name("ml_x13_dot")]] kernel decltype(ml_x_dot<XQ5K>) ml_x_dot<XQ5K>;
template [[host_name("ml_x14_dot")]] kernel decltype(ml_x_dot<XQ6K>) ml_x_dot<XQ6K>;
template [[host_name("ml_x23_dot")]] kernel decltype(ml_x_dot<XIQ4>) ml_x_dot<XIQ4>;
// 32 values: codes, and (scale, scale * their sum)
static inline float2 pb_codes(thread float4* v, thread uint4* w) {
    float4 m = 0.0f;
    for (short j = 0; j < 8; ++j) m = max(m, fabs(v[j]));
    const float mx = max(max(m.x, m.y), max(m.z, m.w)), inv = mx > 0.0f ? 127.0f / mx : 0.0f;
    float4 sum = 0.0f;
    for (short h = 0; h < 2; ++h)
        for (short j = 0; j < 4; ++j) { const float4 z = rint(v[h * 4 + j] * inv); sum += z; w[h][j] = as_type<uint>(char4(z)); }
    const float d = mx / 127.0f;
    return float2(d, d * (sum.x + sum.y + sum.z + sum.w));
}
// block b of nb of column c, into the groups of 8 columns
static inline void pb_put(device uint4* q, device float2* s, uint c, uint b, uint nb, uint4 w0, uint4 w1, float2 d) {
    const uint at = c / 8 * nb + b, l = c % 8;
    q[at * 16 + l] = w0;
    q[at * 16 + 8 + l] = w1;
    s[at * 8 + l] = d;
}
// the experts' input, n blocks of 32 token after token; its columns for the picks (tok: their tokens; a.x = blocks a column, cnt[0] = blocks); and
// h = silu(gate) * up of the picks (y: all gates, then all ups at a.y)
kernel void pb_q8s(device const float4* x [[buffer(0)]], device uint4* q [[buffer(1)]], device float2* s [[buffer(2)]], constant uint& n [[buffer(3)]],
                   uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    float4 v[8];
    uint4 w[2];
    for (short j = 0; j < 8; ++j) v[j] = x[i * 8 + j];
    s[i] = pb_codes(v, w);
    q[i * 2] = w[0];
    q[i * 2 + 1] = w[1];
}
kernel void pb_xq(device const uint4* q0 [[buffer(0)]], device const float2* s0 [[buffer(1)]], device uint4* q [[buffer(2)]], device float2* s [[buffer(3)]],
                  constant uint2& a [[buffer(4)]], device const uint* cnt [[buffer(5)]], device const int* tok [[buffer(6)]],
                  uint i [[thread_position_in_grid]]) {
    if (i >= cnt[0]) return;
    const uint c = i / a.x, b = i % a.x, from = uint(tok[c]) * a.x + b;
    pb_put(q, s, c, b, a.x, q0[from * 2], q0[from * 2 + 1], s0[from]);
}
kernel void pb_xh(device const float4* y [[buffer(0)]], device uint4* q [[buffer(1)]], device float2* s [[buffer(2)]], constant uint2& a [[buffer(3)]],
                  device const uint* cnt [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= cnt[0]) return;
    float4 v[8];
    for (short j = 0; j < 8; ++j) { const float4 g = y[i * 8 + j]; v[j] = fast::divide(g, 1.0f + fast::exp(-g)) * y[a.y / 4 + i * 8 + j]; }
    uint4 w[2];
    const float2 d = pb_codes(v, w);
    pb_put(q, s, i / a.x, i % a.x, a.x, w[0], w[1], d);
}
// what the CPU's turn reads: the experts' input in 16 bits, the picks and their weights; a = (values / 4, picks); 256 threads
kernel void pb_export(device const float4* x [[buffer(0)]], device const int* ids [[buffer(1)]], device const float* w [[buffer(2)]],
                      device half4* xo [[buffer(3)]], device int* io [[buffer(4)]], device float* wo [[buffer(5)]], constant uint2& a [[buffer(6)]],
                      uint i [[thread_position_in_grid]]) {
    if (i < a.x) xo[i] = half4(clamp(x[i], -65504.0f, 65504.0f));
    if (i < a.y) { io[i] = ids[i]; wo[i] = w[i]; }
}
// bo = the CPU's experts + the shared one + this GPU's: map[t][k] = the pick's row in ye, or -1
kernel void pb_combine(device const half* yc [[buffer(0)]], device const float* ysh [[buffer(1)]], device const float* sg [[buffer(2)]],
                       device float* bo [[buffer(3)]], constant uint2& a [[buffer(4)]], device const float* ye [[buffer(5)]],
                       device const int* map [[buffer(6)]], device const float* wt [[buffer(7)]], uint i [[thread_position_in_grid]]) {
    const uint t = i / a.y, c = i % a.y;
    if (t >= a.x) return;
    float s = fma(fast::divide(1.0f, 1.0f + fast::exp(-sg[t])), ysh[i], float(yc[i]));
    for (short k = 0; k < GEO_TOPK; ++k) {
        const int e = map[t * GEO_TOPK + k];
        if (e >= 0) s = fma(wt[t * GEO_TOPK + k], ye[uint(e) * a.y + c], s);
    }
    bo[i] = s;
}
// the same without experts on this GPU
kernel void pb_combine0(device const half* yc [[buffer(0)]], device const float* ysh [[buffer(1)]], device const float* sg [[buffer(2)]],
                        device float* bo [[buffer(3)]], constant uint2& a [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    const uint t = i / a.y;
    if (t < a.x) bo[i] = fma(fast::divide(1.0f, 1.0f + fast::exp(-sg[t])), ysh[i], float(yc[i]));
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

// ml for the few float matrices with few rows (the router, gates, the indexer's), F32 or BF16.  A simdgroup has 8 rows, their weights read through
// `constant` as scalars (simd_broadcast_first makes the index one), a lane two of the threadgroup's 64 tokens, whose values go through
// threadgroup memory 32 at a time.  32 threads for every 8 rows of a threadgroup; grid (ceil(rows / those rows), ceil(cols / 64), slices)
struct WsF32 { typedef float4 V; static float4 get(V v) { return v; } };
struct WsBf16 { typedef uint2 V; static float4 get(V v) { return as_type<float4>(uint4(v.x << 16, v.x & 0xffff0000u, v.y << 16, v.y & 0xffff0000u)); } };
template <typename W>
kernel void mls(constant typename W::V* w0 [[buffer(0)]], device const float4* x0 [[buffer(1)]], device float* y0 [[buffer(2)]],
                constant MlArgs& a [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], uint3 ng [[threadgroups_per_grid]],
                uint t [[thread_index_in_threadgroup]], uint3 nt [[threads_per_threadgroup]]) {
    enum { TC = 2, TR = 8 };
    threadgroup float4 lx[64 * 8];
    const uint lane = t & 31, k4 = uint(a.K) / 4, nb = uint(a.K) / 32;
    const uint r0 = simd_broadcast_first(tg.x * (nt.x / 4) + t / 32 * TR), last = uint(a.rows) - 1, c0 = tg.y * 64;
    const uint b0 = nb * tg.z / ng.z, b1 = nb * (tg.z + 1) / ng.z;
    float s[TC][TR];
    for (short c = 0; c < TC; ++c) for (short r = 0; r < TR; ++r) s[c][r] = 0.0f;
    for (uint b = b0; b < b1; ++b) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = t; i < 64 * 8; i += nt.x) { const uint c = i / 8, j = i % 8; lx[(j * 2 + c % 2) * 32 + c / 2] = x0[min(c0 + c, uint(a.cols) - 1) * k4 + b * 8 + j]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0; j < 8; ++j) {
            float4 u[TC];
            for (short c = 0; c < TC; ++c) u[c] = lx[(j * 2 + c) * 32 + lane];
            for (uint r = 0; r < TR; ++r) {
                const float4 v = W::get(w0[min(r0 + r, last) * k4 + b * 8 + j]);
                for (short c = 0; c < TC; ++c) s[c][r] = fma(u[c].w, v.w, fma(u[c].z, v.z, fma(u[c].y, v.y, fma(u[c].x, v.x, s[c][r]))));
            }
        }
    }
    device float* y = y0 + tg.z * uint(a.cols) * uint(a.ldy);
    for (uint c = 0; c < TC; ++c) if (c0 + lane * TC + c < uint(a.cols))
        for (uint r = 0; r < TR; ++r) if (r0 + r <= last) y[(c0 + lane * TC + c) * uint(a.ldy) + r0 + r] = s[c][r];
}
template [[host_name("mls_0")]] kernel decltype(mls<WsF32>) mls<WsF32>;
template [[host_name("mls_30")]] kernel decltype(mls<WsBf16>) mls<WsBf16>;

// n values, 256 a threadgroup: lo = silu(lo / hc)
kernel void pb_silu(device float* lo [[buffer(0)]], constant uint2& a [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    if (i >= a.x) return;
    const float z = lo[i] / float(a.y);
    lo[i] = fast::divide(z, 1.0f + fast::exp(-z));
}
// mixed[t][d] = mean_c xn[t][c][d] * sigmoid(G[t][c][d]); a = (tokens, n_embd, streams)
kernel void pb_hc_up(device const float* G [[buffer(0)]], device const float* xn [[buffer(1)]], device float* mixed [[buffer(2)]],
                     constant uint3& a [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    const uint t = i / a.y, d = i % a.y;
    if (t >= a.x) return;
    float m = 0.0f;
    for (uint c = 0; c < a.z; ++c) {
        const ulong at = (ulong(t) * a.z + c) * a.y + d;
        m = fma(xn[at], fast::divide(1.0f, 1.0f + fast::exp(-G[at])), m);
    }
    mixed[i] = m / float(a.z);
}
// gr.metal's gr_norm for a large group: R += bo * gate, xn = R * w * rms^-1 - in 16 bits for pb_hc_upv, and in 8 bits as pb_q8 leaves them for the
// matrices, so that nothing is read back from VRAM.  A threadgroup of 64 has one stream of one token, a thread 32 values of it.
// a = (tokens, n_embd, streams, apply); grid (streams, tokens)
kernel void pb_hc_norm(device float4* R [[buffer(0)]], device const float4* bo [[buffer(1)]], device const float* inj [[buffer(2)]],
                       device const float4* wn [[buffer(3)]], device half4* xn [[buffer(4)]], constant uint4& a [[buffer(5)]],
                       constant float& eps [[buffer(6)]], device uint4* q [[buffer(7)]], device float* s [[buffer(8)]],
                       uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                       ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[2];
    const uint c = tg.x, t = tg.y, n4 = a.y / 4, at = (t * a.z + c) * n4;
    float4 v[8], w[8];
    for (uint j = 0; j < 8; ++j) v[j] = R[at + tid * 8 + j];
    for (uint j = 0; j < 8; ++j) w[j] = wn[c * n4 + tid * 8 + j];
    if (a.w) {
        const float g = fast::divide(2.0f, 1.0f + fast::exp(-inj[t * a.z + c] / float(a.z)));
        float4 b[8];
        for (uint j = 0; j < 8; ++j) b[j] = bo[t * n4 + tid * 8 + j];
        for (uint j = 0; j < 8; ++j) v[j] = fma(b[j], g, v[j]);
        for (uint j = 0; j < 8; ++j) R[at + tid * 8 + j] = v[j];
    }
    float4 z = 0.0f;
    for (short j = 0; j < 8; ++j) z = fma(v[j], v[j], z);
    const float ss = simd_sum(z.x + z.y + z.z + z.w);
    if (simd_is_first()) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rs = rsqrt((part[0] + part[1]) / float(a.y) + eps);
    float4 m = 0.0f;
    for (short j = 0; j < 8; ++j) { v[j] = v[j] * w[j] * rs; m = max(m, fabs(v[j])); }
    for (uint j = 0; j < 8; ++j) xn[at + tid * 8 + j] = half4(clamp(v[j], -65504.0f, 65504.0f));
    const float mx = max(max(m.x, m.y), max(m.z, m.w)), inv = mx > 0.0f ? 127.0f / mx : 0.0f;
    const uint nb = a.y * a.z / 32, k = (t / 8 * nb + c * (a.y / 32) + tid) * 8 + t % 8;
    for (short h = 0; h < 2; ++h) {
        uint4 u;
        for (short j = 0; j < 4; ++j) u[j] = as_type<uint>(char4(rint(v[h * 4 + j] * inv)));
        q[(k / 8 * 2 + h) * 8 + k % 8] = u;
    }
    s[k] = mx / 127.0f;
}
// pb_hc_up on that xn, 4 values a thread; a = (values / 4, n_embd / 4, streams)
kernel void pb_hc_upv(device const float4* G [[buffer(0)]], device const half4* xn [[buffer(1)]], device float4* mixed [[buffer(2)]],
                      constant uint3& a [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i >= a.x) return;
    const uint at = i / a.y * a.z * a.y + i % a.y;
    float4 g[4], x[4];
    for (uint c = 0; c < 4; ++c) { g[c] = G[at + c * a.y]; x[c] = float4(xn[at + c * a.y]); }
    float4 m = 0.0f;
    for (uint c = 0; c < 4; ++c) m = fma(x[c], fast::divide(1.0f, 1.0f + fast::exp(-g[c])), m);
    mixed[i] = m * 0.25f;
}
kernel void pb_swiglu(device const float* g [[buffer(0)]], device const float* u [[buffer(1)]], device float* h [[buffer(2)]],
                      constant uint& n [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i < n) h[i] = fast::divide(g[i], 1.0f + fast::exp(-g[i])) * u[i];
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
