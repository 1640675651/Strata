// tools/vision/own/vit_metal_vram.metal - the matrix products and the attention of the vision tower for a GPU with its own memory and no simdgroup matrices
// (an Intel Mac's Radeon; vit_metal_vram.mm).  Compiled behind vit_metal.metal, whose elementwise kernels it uses.  Written for simdgroups of 32.
//
// Nothing is added up across lanes: every lane has a tile of sums in registers, and what a whole simdgroup shares (rows of X, queries, V) is read through
// `constant` at an index that is the same for all lanes: scalar loads.  Those are the slow part, so the operands lie in memory as the tiles read them.
// Radeon Pro 5500M (peak 2,135 GMAC/s): weights 1.4 T, scores 1.5 T, values 1.1 T.

struct VmArgs { uint rows, in, out, ldy; };
// y[r][o] = sum_k x[r][k] w[o][k], x float32, w as WT.  A threadgroup of 256: 64 rows (8 a simdgroup) by 64 outputs (2 a lane).  in: a multiple of 16.
// grid (ceil(out / 64), ceil(rows / 64))
inline float4 vm_get(ushort4 v) { return as_type<float4>(uint4(v) << 16); }      // BF16
inline float4 vm_get(half4 v) { return float4(v); }
inline float4 vm_get(float4 v) { return v; }
template <typename WT>
kernel void vm_gemm(constant float4* x0 [[buffer(0)]], device const WT* w0 [[buffer(1)]], device float* y0 [[buffer(2)]], constant VmArgs& a [[buffer(15)]],
                    uint3 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    enum { TR = 8, TO = 2, KS = 4 };
    threadgroup float4 lw[KS * TO * 32];
    const uint lane = t & 31, r0 = simd_broadcast_first(tg.y * 64 + t / 32 * TR), last = a.rows - 1, o0 = tg.x * 64, lo = a.out - 1, k4 = a.in / 4;
    float s[TO][TR];
    for (short o = 0; o < TO; ++o) for (short r = 0; r < TR; ++r) s[o][r] = 0.0f;
    for (uint k = 0; k < k4; k += KS) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t < KS * TO * 32) {
            const uint o = t / KS, j = t % KS;
            lw[(j * TO + o % TO) * 32 + o / TO] = vm_get(w0[min(o0 + o, lo) * k4 + k + j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0; j < KS; ++j) {
            float4 u[TO], v[TR];
            for (short o = 0; o < TO; ++o) u[o] = lw[(j * TO + o) * 32 + lane];
            for (short r = 0; r < TR; ++r) v[r] = x0[min(r0 + r, last) * k4 + k + j];
            for (short e = 0; e < 4; ++e) for (short o = 0; o < TO; ++o) for (short r = 0; r < TR; ++r) s[o][r] = fma(u[o][e], v[r][e], s[o][r]);
        }
    }
    for (short o = 0; o < TO; ++o) if (o0 + lane * TO + o <= lo)
        for (short r = 0; r < TR; ++r) if (r0 + r <= last) y0[(r0 + r) * a.ldy + o0 + lane * TO + o] = s[o][r];
}
template [[host_name("vm_gemm_f32")]] kernel decltype(vm_gemm<float4>) vm_gemm<float4>;
template [[host_name("vm_gemm_f16")]] kernel decltype(vm_gemm<half4>) vm_gemm<half4>;
template [[host_name("vm_gemm_bf16")]] kernel decltype(vm_gemm<ushort4>) vm_gemm<ushort4>;

// ---- attention.  Np: the tokens rounded up to a multiple of 32; what lies behind the last token is zero in Q, K and V, and P is made zero there.
//   Q [head][t / 8][d][t % 8] float32        K [head][t / 32][d / 8][t % 32][d % 8] F16        V [head][d / 8][t][d % 8] float32
//   S, P [head][key / 8][query][key % 8] F16: a chunk of qc queries from q0 on, both multiples of 32
struct VmRope { int row0, nbx, heads, hd, Np; float theta_scale, qscale; };
// vk_qkv_rope into that layout.  One group a row.
kernel void vm_qkv_rope(device const float* y [[buffer(0)]], device const float* bias [[buffer(1)]], device float* q [[buffer(2)]],
                        device half* k [[buffer(3)]], device float* v [[buffer(4)]], constant VmRope& a [[buffer(15)]],
                        uint gr [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort nt [[threads_per_threadgroup]]) {
    const int t = a.row0 + int(gr), heads = a.heads, hd = a.hd, D = heads * hd, half_ = hd / 2, quarter = hd / 4;
    const int b = t / 4, r = t % 4;
    const int ty = 2 * (b / a.nbx) + r / 2, tx = 2 * (b % a.nbx) + r % 2;
    device const float* yr = y + (ulong) gr * 3 * D;
    for (int i = tid; i < 2 * heads * half_; i += nt) {
        const int part = i / (heads * half_), rem = i % (heads * half_), h = rem / half_, j = rem % half_;
        const int base = part * D + h * hd;
        const float av = yr[base + j] + bias[base + j], cv = yr[base + j + half_] + bias[base + j + half_];
        const float freq = precise::pow(a.theta_scale, (float) (j % quarter));
        float cs;
        const float sn = precise::sincos((float) (j < quarter ? ty : tx) * freq, cs);
        const float o0 = av * cs - cv * sn, o1 = av * sn + cv * cs;
        if (part == 0) {
            const int at = (h * (a.Np / 8) + t / 8) * hd;
            q[(at + j) * 8 + t % 8] = o0 * a.qscale;
            q[(at + j + half_) * 8 + t % 8] = o1 * a.qscale;
        } else {
            const int at = (h * (a.Np / 32) + t / 32) * (hd / 8), e = j + half_;
            k[((at + j / 8) * 32 + t % 32) * 8 + j % 8] = half(o0);
            k[((at + e / 8) * 32 + t % 32) * 8 + e % 8] = half(o1);
        }
    }
    for (int e = tid; e < D; e += nt) {
        const int h = e / hd, d = e % hd;
        v[((h * (hd / 8) + d / 8) * a.Np + t) * 8 + d % 8] = yr[2 * D + e] + bias[2 * D + e];
    }
}

struct VmAtt { uint N, Np, qc, q0, hd, heads; };
struct Vm8 { float v[8]; };
// S = Q K^T: a lane has 4 keys by 8 queries.  grid (ceil(Np / 128), qc / 8, heads), 32 threads
kernel void vm_scores(constant Vm8* q0 [[buffer(0)]], device const uint4* k0 [[buffer(1)]], device half* s0 [[buffer(2)]], constant VmAtt& a [[buffer(15)]],
                      uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    enum { TQ = 8, TK = 4 };
    const uint h8 = a.hd / 8, qr = tg.y * TQ, nb = a.Np / 32, b0 = tg.x * TK;
    float s[TK][TQ];
    for (short c = 0; c < TK; ++c) for (short i = 0; i < TQ; ++i) s[c][i] = 0.0f;
    device const uint4* kk = k0 + tg.z * nb * h8 * 32 + lane;
    constant Vm8* q = q0 + (tg.z * (a.Np / 8) + a.q0 / 8 + tg.y) * a.hd;
    for (uint j = 0; j < h8; ++j) {
        float4 u[TK][2];
        for (uint c = 0; c < TK; ++c) {
            const uint4 w = kk[(min(b0 + c, nb - 1) * h8 + j) * 32];
            u[c][0] = float4(as_type<half4>(w.xy)); u[c][1] = float4(as_type<half4>(w.zw));
        }
        for (short e = 0; e < 8; ++e) {
            const Vm8 v = q[j * 8 + e];
            for (short c = 0; c < TK; ++c) for (short i = 0; i < TQ; ++i) s[c][i] = fma(u[c][e >> 2][e & 3], v.v[i], s[c][i]);
        }
    }
    for (uint c = 0; c < TK && b0 + c < nb; ++c) {
        const uint k = (b0 + c) * 32 + lane;
        for (uint i = 0; i < TQ; ++i) s0[((tg.z * (a.Np / 8) + k / 8) * a.qc + qr + i) * 8 + k % 8] = half(s[c][i]);
    }
}
// S -> P = softmax over the keys, in place: a lane has a query, a simdgroup every 8th block of 8 keys.  Pass 1: the maximum and the sum in units of it (rescaled
// whenever it grows).  grid (qc / 32, heads), 256 threads
kernel void vm_softmax(device half4* s0 [[buffer(0)]], constant VmAtt& a [[buffer(15)]], uint2 tg [[threadgroup_position_in_grid]],
                       uint t [[thread_index_in_threadgroup]]) {
    threadgroup float M[8][32], L[8][32];
    const uint lane = t & 31, sg = t >> 5, nb = a.Np / 8;
    device half4* s = s0 + (tg.y * nb * a.qc + tg.x * 32 + lane) * 2;
    const uint4 i0(0, 1, 2, 3), i1(4, 5, 6, 7);
    float m = -1e30f, l = 0.0f;
    for (uint b = sg; b < nb; b += 8) {
        float4 v0 = float4(s[b * a.qc * 2]), v1 = float4(s[b * a.qc * 2 + 1]);
        v0 = select(float4(-1e30f), v0, b * 8 + i0 < a.N);
        v1 = select(float4(-1e30f), v1, b * 8 + i1 < a.N);
        const float4 x = max(v0, v1);
        const float n = max(m, max(max(x.x, x.y), max(x.z, x.w)));
        l = fma(l, fast::exp(m - n), dot(fast::exp(v0 - n) + fast::exp(v1 - n), float4(1.0f)));
        m = n;
    }
    M[sg][lane] = m;
    L[sg][lane] = l;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m = M[0][lane];
    for (uint g = 1; g < 8; ++g) m = max(m, M[g][lane]);
    l = 0.0f;
    for (uint g = 0; g < 8; ++g) l = fma(L[g][lane], fast::exp(M[g][lane] - m), l);
    const float inv = 1.0f / l;
    for (uint b = sg; b < nb; b += 8) {
        const float4 v0 = float4(s[b * a.qc * 2]), v1 = float4(s[b * a.qc * 2 + 1]);
        s[b * a.qc * 2] = half4(select(float4(0.0f), fast::exp(v0 - m) * inv, b * 8 + i0 < a.N));
        s[b * a.qc * 2 + 1] = half4(select(float4(0.0f), fast::exp(v1 - m) * inv, b * 8 + i1 < a.N));
    }
}
// out[query][head][d] = P V: a lane has 4 queries by 8 values.  grid (ceil(qc / 128), hd / 8, heads), 32 threads
kernel void vm_values(device const uint4* p0 [[buffer(0)]], constant Vm8* v0 [[buffer(1)]], device float* o0 [[buffer(2)]], constant VmAtt& a [[buffer(15)]],
                      uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    enum { TD = 8, TQ = 4 };
    const uint q = tg.x * 32 * TQ + lane, d0 = tg.y * TD, nb = a.Np / 8;
    float s[TQ][TD];
    for (short c = 0; c < TQ; ++c) for (short i = 0; i < TD; ++i) s[c][i] = 0.0f;
    device const uint4* p = p0 + tg.z * nb * a.qc + q;
    constant Vm8* v = v0 + (tg.z * (a.hd / TD) + tg.y) * a.Np;
    for (uint k = 0; k < nb; ++k) {
        float4 u[TQ][2];
        for (uint c = 0; c < TQ; ++c) {
            const uint4 w = p[k * a.qc + min(c * 32, a.qc - 1 - q)];
            u[c][0] = float4(as_type<half4>(w.xy)); u[c][1] = float4(as_type<half4>(w.zw));
        }
        for (short e = 0; e < 8; ++e) {
            const Vm8 x = v[8 * k + e];
            for (short c = 0; c < TQ; ++c) for (short i = 0; i < TD; ++i) s[c][i] = fma(u[c][e >> 2][e & 3], x.v[i], s[c][i]);
        }
    }
    for (uint c = 0; c < TQ; ++c) if (q + c * 32 < a.qc)
        for (uint i = 0; i < TD; ++i) o0[((a.q0 + q + c * 32) * a.heads + tg.z) * a.hd + d0 + i] = s[c][i];
}
