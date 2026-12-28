// metal/kernels/glue.metal - small elementwise steps between the big kernels (after quant/units/moe.metal).
//
//   swiglu_prep    h = silu(g) * u for the shared expert, written as prepared activations (xprep layout)
//   moe_combine_sh bo[t] = sum_k ye[entry(t, k)] + sigmoid(sg[t]) * ysh[t]   (k in order)

// experts per token (Flash-Next 10); the host prelude (engine/geo.h) defines GEO_TOPK for another shape
#ifndef ROUTE_K
#ifdef GEO_TOPK
#define ROUTE_K GEO_TOPK
#else
#define ROUTE_K 10
#endif
#endif

struct GlueArgs {
    uint n;        // vector width
    uint n_tok;
    uint n_embd;
    uint topk;
};

// grid (n / 16, n_tok), 16 threads: one group of 16 values
kernel void swiglu_prep(device const float* g [[buffer(0)]], device const float* u [[buffer(1)]],
                        device float* xp [[buffer(2)]], constant GlueArgs& a [[buffer(3)]],
                        uint3 tg [[threadgroup_position_in_grid]], ushort j [[thread_index_in_threadgroup]]) {
    threadgroup float v[16];
    const uint t = tg.y, d = tg.x * 16 + j, plane = a.n_tok * a.n;
    const float gv = g[t * a.n + d];
    const float h = gv / (1.0f + exp(-gv)) * u[t * a.n + d];
    const float q2s[8] = {1.0f, 0.25f, 0.0625f, 0.015625f, 0.00390625f, 0.0009765625f, 0.000244140625f, 0.00006103515625f};
    const float p4s[4] = {1.0f, 0.00390625f, 1.52587890625e-05f, 5.9604644775390625e-08f};
    device float* raw = xp + t * a.n + d;
    raw[0] = h;
    raw[plane] = h * q2s[j & 7];
    raw[2 * plane] = h * p4s[j & 3];
    raw[3 * plane] = (j & 1) ? h * 0.00390625f : h;
    if (xh16) put_x16(xp, plane, t * a.n + d, j, h);
    v[j] = h;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (j == 0) {
        float s0 = 0.0f, s1 = 0.0f;
        for (int k = 0; k < 16; k += 2) { s0 += v[k]; s1 += v[k + 1]; }
        xp[4 * plane + t * (a.n / 16) + tg.x] = s0 + s1;
    }
}

kernel void moe_combine_sh(device const float* ye [[buffer(0)]], device const int* plan [[buffer(1)]],
                           device const float* ysh [[buffer(2)]], device const float* sg [[buffer(3)]],
                           device float* bo [[buffer(4)]], constant GlueArgs& a [[buffer(5)]],
                           uint gid [[thread_position_in_grid]]) {
    const uint t = gid / a.n_embd, k = gid % a.n_embd;
    if (t >= a.n_tok) return;
    float s = 0.0f;
    for (uint j = 0; j < a.topk; ++j) s += ye[plan[P_TOKENT + t * a.topk + j] * int(a.n_embd) + k];
    const float gs = 1.0f / (1.0f + exp(-sg[t]));
    bo[gid] = fma(gs, ysh[gid], s);
}

// moe_combine_sh with the ten experts' plan entries and rows loaded together before they are summed (topk 10): the same
// sum in the same order, one memory latency for the plan and one for the rows instead of ten each.
kernel void moe_combine_sh2(device const float* ye [[buffer(0)]], device const int* plan [[buffer(1)]],
                            device const float* ysh [[buffer(2)]], device const float* sg [[buffer(3)]],
                            device float* bo [[buffer(4)]], constant GlueArgs& a [[buffer(5)]],
                            uint gid [[thread_position_in_grid]]) {
    constexpr int TK = ROUTE_K;
    const uint t = gid / a.n_embd, k = gid % a.n_embd;
    if (t >= a.n_tok) return;
    int e[TK];
    for (int j = 0; j < TK; ++j) e[j] = plan[P_TOKENT + t * TK + j];
    const float gs = 1.0f / (1.0f + exp(-sg[t]));
    const float sh = ysh[gid];
    float y[TK];
    for (int j = 0; j < TK; ++j) y[j] = ye[e[j] * int(a.n_embd) + k];
    float s = 0.0f;
    for (int j = 0; j < TK; ++j) s += y[j];
    bo[gid] = fma(gs, sh, s);
}

// The routed experts on the CPU (src/engine/cpu_moe.hpp).  moe_export: the FFN input's rows, the picks and their weights into the RAM the
// host reads; grid ceil(max(n_tok * n_embd) / 256), 256 threads.  moe_combine_cpu: bo = the host's sum + sigmoid(sg) * shared expert.
kernel void moe_export(device const float* x [[buffer(0)]], device const int* ids [[buffer(1)]], device const float* w [[buffer(2)]],
                       device float* xo [[buffer(3)]], device int* io [[buffer(4)]], device float* wo [[buffer(5)]],
                       constant GlueArgs& a [[buffer(6)]], uint gid [[thread_position_in_grid]]) {
    if (gid < a.n_tok * a.n_embd) xo[gid] = x[gid];
    if (gid < a.n_tok * a.topk) { io[gid] = ids[gid]; wo[gid] = w[gid]; }
}
// moe_export of one token by one group of 256 threads, with two sums over all it wrote and then a flag: a host that finds the flag and gets the
// same sums from its memory has everything, before the event that says so
static inline uint2 export_term(uint i, uint v) { return uint2(v * (2 * i + 1), (v ^ (v >> 15)) * (2 * i + 0x9e3779b1u)); }
kernel void moe_export_sum(device const uint* x [[buffer(0)]], device const uint* ids [[buffer(1)]], device const uint* w [[buffer(2)]],
                           device uint* xo [[buffer(3)]], device uint* io [[buffer(4)]], device uint* wo [[buffer(5)]],
                           constant GlueArgs& a [[buffer(6)]], device uint* mark [[buffer(7)]], uint t [[thread_position_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint2 part[8];
    uint2 s = 0;
    for (uint i = t; i < a.n_embd; i += 256) { const uint v = x[i]; xo[i] = v; s += export_term(i, v); }
    if (t < a.topk) {
        const uint p = ids[t], q = w[t];
        io[t] = p; wo[t] = q;
        s += export_term(a.n_embd + t, p) + export_term(a.n_embd + a.topk + t, q);
    }
    const uint2 r = uint2(simd_sum(s.x), simd_sum(s.y));
    if (lane == 0) part[sg] = r;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
        uint2 z = 0;
        for (int k = 0; k < 8; ++k) z += part[k];
        mark[0] = z.x; mark[1] = z.y; mark[2] = 1;
    }
}
kernel void moe_combine_cpu(device const float* yc [[buffer(0)]], device const float* ysh [[buffer(1)]], device const float* sg [[buffer(2)]],
                            device float* bo [[buffer(3)]], constant GlueArgs& a [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
    const uint t = gid / a.n_embd;
    if (t >= a.n_tok) return;
    const float gs = 1.0f / (1.0f + exp(-sg[t]));
    bo[gid] = fma(gs, ysh[gid], yc[gid]);
}

// slc_touch: reads n16 16-byte words (a weight range the next kernels will need) so they sit in the SLC; the xor is
// written only if it equals a value it never takes (keeps the loads alive).  grid (ceil(n16 / 1024)), 256 threads,
// 4 words a thread.
kernel void slc_touch(device const uint4* src [[buffer(0)]], device uint* sink [[buffer(1)]], constant uint& n16 [[buffer(2)]],
                      uint gid [[thread_position_in_grid]]) {
    uint s = 0;
    for (uint k = 0; k < 4; ++k) {
        const uint j = (gid >> 8) * 1024 + k * 256 + (gid & 255);
        if (j < n16) {
            const uint4 v = src[j];
            s ^= v.x ^ v.y ^ v.z ^ v.w;
        }
    }
    if (s == 0x9e3779b9u) sink[0] = s;
}
