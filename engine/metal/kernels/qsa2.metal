// metal/kernels/qsa2.metal - QSA decode v2 (after qsa.metal): the same selection and attention math, more parallel.
//
//   qsa_attn2   chunks of 32 cells, the query heads of a kv head in 2 groups (12 -> 6, 8 -> 4): 4x the threadgroups of
//               qsa_attn (at a 1K context 128 instead of 32); V loads 8 cells at a time.
//   qsa_merge2  qsa_merge for that chunking.
//   qsa_topk2   the digit of each radix pass found by a parallel suffix scan of the 256 bins (simdgroup prefix
//               sums) instead of one thread; cells emitted from contiguous block ranges per thread after one scan.

#define QCH2 32
#define QHG 2

// partials: [n_tok][chunks2][QH][QD + 2].  grid (chunks2, QKV * QHG, n_tok), 256 threads.
kernel void qsa_attn2(device const float* qcur [[buffer(0)]], device const char* kq [[buffer(1)]],
                      device const char* vq [[buffer(2)]], device const half* ksc [[buffer(3)]],
                      device const half* vsc [[buffer(4)]], device const int* ids [[buffer(5)]],
                      device float* part [[buffer(6)]], constant QsaArgs& a [[buffer(7)]],
                      uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                      ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int HPG = QH / QKV / QHG;   // 6 (Flash-Next 24:2), 4 (q4_lite 16:2)
    static_assert(QH % (QKV * QHG) == 0 && HPG <= 8, "qsa_attn2: the head groups must divide the heads, at most 8 (one simdgroup each)");
    threadgroup float qs[HPG][QD];
    threadgroup float s[HPG][QCH2];
    threadgroup float mh[HPG], lh[HPG];
    threadgroup int cid[QCH2];
    const int chunk = int(tg.x), g = int(tg.y) / QHG, hg = int(tg.y) % QHG, t = int(tg.z);
    const int h0 = g * (QH / QKV) + hg * HPG;
    const uint n_kv = a.pos0 + uint(t) + 1, width = min(n_kv, uint(QBUDGET));
    const int c0 = chunk * QCH2;
    const int nchunks = (QBUDGET + QCH2 - 1) / QCH2;
    if (uint(c0) >= width) return;
    device float* pp = part + ((uint(t) * nchunks + chunk) * QH) * (QD + 2);
    const int nc = min(QCH2, int(width) - c0);
    for (int h = 0; h < HPG; ++h) qs[h][tid] = qcur[(t * QH + h0 + h) * QD + tid];
    if (tid < QCH2) cid[tid] = tid < nc ? ids[t * QBUDGET + c0 + tid] : 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int c = sg; c < nc; c += 8) {
        const uint rowi = KV_ROW(cid[c], g);
        device const char4* kr = (device const char4*)(kq + rowi * QD + lane * 8);
        const char4 k0 = kr[0], k1 = kr[1];
        const float scl = float(ksc[rowi * 4 + (lane >> 3)]);
        const float kv[8] = {float(k0.x) * scl, float(k0.y) * scl, float(k0.z) * scl, float(k0.w) * scl,
                             float(k1.x) * scl, float(k1.y) * scl, float(k1.z) * scl, float(k1.w) * scl};
        for (int h = 0; h < HPG; ++h) {
            float d = 0.0f;
            for (int i = 0; i < 8; ++i) d = fma(qs[h][lane * 8 + i], kv[i], d);
            d = simd_sum(d);
            if (lane == 0) s[h][c] = d * 0.0625f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < HPG) {
        const int h = sg;
        const float sv = lane < nc ? s[h][lane] : -INFINITY;
        const float m = simd_max(sv);
        const float p = lane < nc ? exp(sv - m) : 0.0f;
        const float l = simd_sum(p);
        if (lane < nc) s[h][lane] = p;
        if (lane == 0) { mh[h] = m; lh[h] = l; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float acc[HPG];
    for (int h = 0; h < HPG; ++h) acc[h] = 0.0f;
    for (int cb = 0; cb < nc; cb += 8) {
        float v[8];
        const int m = min(8, nc - cb);
        for (int c = 0; c < 8; ++c) {
            v[c] = 0.0f;
            if (c < m) {
                const uint rowi = KV_ROW(cid[cb + c], g);
                v[c] = float(vq[rowi * QD + tid]) * float(vsc[rowi * 4 + (tid >> 6)]);
            }
        }
        for (int c = 0; c < m; ++c)
            for (int h = 0; h < HPG; ++h) acc[h] = fma(s[h][cb + c], v[c], acc[h]);
    }
    for (int h = 0; h < HPG; ++h) {
        device float* o = pp + (h0 + h) * (QD + 2);
        o[tid] = acc[h];
        if (tid == 0) { o[QD] = mh[h]; o[QD + 1] = lh[h]; }
    }
}

kernel void qsa_merge2(device const float* part [[buffer(0)]], device const float* qfull [[buffer(1)]],
                       device float* xp [[buffer(2)]], constant QsaArgs& a [[buffer(3)]],
                       uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                       ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int MAXCHUNKS = (QBUDGET + QCH2 - 1) / QCH2;
    threadgroup float2 ebuf[8][MAXCHUNKS];
    threadgroup float msum[256];
    const int h = int(tg.x), t = int(tg.y);
    const int nchunks = (QBUDGET + QCH2 - 1) / QCH2;
    const uint n_kv = a.pos0 + uint(t) + 1, width = min(n_kv, uint(QBUDGET));
    const int nc = int((width + QCH2 - 1) / QCH2);
    device const float* pp = part + (uint(t) * nchunks * QH + uint(h)) * (QD + 2);
    float M = -INFINITY;
    for (int k = int(lane); k < nc; k += 32) M = max(M, pp[k * QH * (QD + 2) + QD]);
    M = simd_max(M);
    for (int k = int(lane); k < nc; k += 32) {
        device const float* q = pp + k * QH * (QD + 2);
        ebuf[sg][k] = float2(exp(q[QD] - M), q[QD + 1]);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float L = 0.0f;
    if (lane == 0)
        for (int k = 0; k < nc; ++k) L = fma(ebuf[sg][k].y, ebuf[sg][k].x, L);
    L = simd_shuffle(L, 0);
    float o = 0.0f;
    for (int k = 0; k < nc; ++k) {
        device const float* q = pp + k * QH * (QD + 2);
        o = fma(q[tid], ebuf[sg][k].x, o);
    }
    o = (L > 0.0f) ? o / L : 0.0f;   // an empty row (M stays -INFINITY) makes exp(-inf - -inf) NaN; see qsa.metal
    const float gate = qfull[(t * QH + h) * 2 * QD + QD + tid];
    const float y = o * (1.0f / (1.0f + exp(-gate)));
    const uint n = QH * QD, plane = a.n_tok * n, d = uint(h) * QD + tid;
    const int j = tid & 15;
    const float q2s[8] = {1.0f, 0.25f, 0.0625f, 0.015625f, 0.00390625f, 0.0009765625f, 0.000244140625f, 0.00006103515625f};
    const float p4s[4] = {1.0f, 0.00390625f, 1.52587890625e-05f, 5.9604644775390625e-08f};
    device float* raw = xp + uint(t) * n + d;
    raw[0] = y;
    raw[plane] = y * q2s[j & 7];
    raw[2 * plane] = y * p4s[j & 3];
    raw[3 * plane] = (j & 1) ? y * 0.00390625f : y;
    msum[tid] = y;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (j == 0) {
        float s0 = 0.0f, s1 = 0.0f;
        for (int k = 0; k < 16; k += 2) { s0 += msum[tid + k]; s1 += msum[tid + k + 1]; }
        xp[4 * plane + uint(t) * (n / 16) + d / 16] = s0 + s1;
    }
}

kernel void qsa_topk2(device const float* scores [[buffer(0)]], device int* ids [[buffer(1)]],
                      constant QsaArgs& a [[buffer(2)]],
                      device const uint* rinfo [[buffer(3), function_constant(qsa_rows)]],
                      uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                      ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint hist[256];
    threadgroup uint sgs[32], sgs2[32];
    threadgroup uint sel[2];
    const int t = int(tg.x);
    const uint n_kv = (qsa_rows ? rinfo[8 + 4 * t + 1] : a.pos0 + uint(t)) + 1, n_bid = n_kv >> 2, nb = n_bid + 1;
    device int* out = ids + t * QBUDGET;
    device const float* sc = scores + uint(t) * (a.max_cells / 4 + 2);
    if (n_kv <= QBUDGET) {
        for (uint c = tid; c < n_kv; c += 1024) out[c] = int(c);
        return;
    }
    // At exactly one cell over budget, selection omits the highest-index cell belonging to
    // the lowest-scoring block. Reduce that block directly instead of running four radix passes.
    if (n_kv == QBUDGET + 1 && (n_kv & 3u) == 0u) {
        uint key = tid < n_bid ? okey(sc[tid]) : 0xFFFFFFFFu;
        key = simd_min(key);
        if (lane == 0) sgs[sg] = key;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            const uint m = simd_min(sgs[lane]);
            if (lane == 0) sel[0] = m;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint b = tid < n_bid && okey(sc[tid]) == sel[0] ? uint(tid) : 0u;
        const uint bm = simd_max(b);
        if (lane == 0) sgs2[sg] = bm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            const uint last = simd_max(sgs2[lane]);
            if (lane == 0) sel[1] = last;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint drop = 4u * sel[1] + 3u;
        for (uint c = tid; c < n_kv; c += 1024)
            if (c != drop) out[c - (c > drop)] = int(c);
        return;
    }
    uint prefix = 0, pmask = 0, need = QBUDGET;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        if (tid < 256) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint b = tid; b < nb; b += 1024) {
            const uint k = okey(sc[b]);
            if ((k & pmask) == prefix) {
                const uint w = b < n_bid ? 4u : (n_kv & 3u);
                if (w) atomic_fetch_add_explicit(&hist[(k >> shift) & 255u], w, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // thread i < 256 holds bin 255 - i: an exclusive prefix over i = the cells of the higher digits
        uint cnt = 0, ex = 0;
        if (tid < 256) {
            cnt = atomic_load_explicit(&hist[255 - tid], memory_order_relaxed);
            ex = simd_prefix_exclusive_sum(cnt);
            if (lane == 31) sgs[sg] = ex + cnt;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 256) {
            uint above = ex;
            for (int i = 0; i < int(sg); ++i) above += sgs[i];
            if (above < need && above + cnt >= need) { sel[0] = 255u - tid; sel[1] = need - above; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix |= sel[0] << shift;
        pmask |= 255u << shift;
        need = sel[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint T = prefix;
    const uint per = (nb + 1023) / 1024, b0 = min(nb, uint(tid) * per), b1 = min(nb, b0 + per);
    uint gt = 0, eq = 0;
    for (uint b = b0; b < b1; ++b) {
        const uint k = okey(sc[b]);
        const uint cells = b < n_bid ? 4u : (n_kv & 3u);
        if (k > T) gt += cells;
        else if (k == T) eq += cells;
    }
    const uint eqb = simd_prefix_exclusive_sum(eq);
    if (lane == 31) sgs2[sg] = eqb + eq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint eq_before = eqb;
    for (int i = 0; i < int(sg); ++i) eq_before += sgs2[i];
    const uint eq_take = eq_before >= need ? 0u : min(eq, need - eq_before);
    const uint mine = gt + eq_take;
    const uint mb = simd_prefix_exclusive_sum(mine);
    if (lane == 31) sgs[sg] = mb + mine;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint off = mb;
    for (int i = 0; i < int(sg); ++i) off += sgs[i];
    uint left = eq_take;
    for (uint b = b0; b < b1; ++b) {
        const uint k = okey(sc[b]);
        const uint cells = b < n_bid ? 4u : (n_kv & 3u);
        uint take = 0;
        if (k > T) take = cells;
        else if (k == T) { take = min(cells, left); left -= take; }
        for (uint c = 0; c < take; ++c) out[off + c] = int(4 * b + c);
        off += take;
    }
}

// qsa_attn3: qsa_attn's chunking and partial layout (qsa_merge reads it), without a reduction per (cell, head):
// for q.k a lane owns a cell (8 simdgroups = 2 halves of the 64 cells x 4 groups of HPG / 4 heads (3 for 24:2, 2 for 16:2); q from threadgroup
// memory, read by every lane alike), for p.v a thread owns a dimension.  grid (33, QKV, n_tok), 256 threads.
kernel void qsa_attn3(device const float* qcur [[buffer(0)]], device const char* kq [[buffer(1)]],
                      device const char* vq [[buffer(2)]], device const half* ksc [[buffer(3)]],
                      device const half* vsc [[buffer(4)]], device const int* ids [[buffer(5)]],
                      device float* part [[buffer(6)]], constant QsaArgs& a [[buffer(7)]],
                      uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                      ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int HPG = QH / QKV;   // 12 (Flash-Next), 8 (q4_lite)
    constexpr int HG = HPG / 4;     // heads per simdgroup pair: 3 / 2
    static_assert(QH % QKV == 0 && HPG % 4 == 0 && HPG <= 16, "qsa_attn3: heads per kv head must be a multiple of 4, at most 16");
    threadgroup float qs[HPG][QD];
    threadgroup float s[HPG][QCH];
    threadgroup float mh[HPG], lh[HPG];
    threadgroup int cid[QCH];
    const int chunk = int(tg.x), g = int(tg.y), t = int(tg.z);
    const uint n_kv = a.pos0 + uint(t) + 1, width = min(n_kv, uint(QBUDGET));
    const int c0 = chunk * QCH;
    const int nchunks = (QBUDGET + QCH - 1) / QCH;
    device float* pp = part + ((uint(t) * nchunks + chunk) * QH) * (QD + 2);
    if (uint(c0) >= width) return;
    const int nc = min(QCH, int(width) - c0);
    for (int h = 0; h < HPG; ++h) qs[h][tid] = qcur[(t * QH + g * HPG + h) * QD + tid];
    if (tid < QCH) cid[tid] = tid < nc ? ids[t * QBUDGET + c0 + tid] : 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        const int half_ = sg & 1, hgrp = sg >> 1;     // cells 32 * half_ + lane, heads HG * hgrp .. + HG
        const int c = 32 * half_ + lane;
        if (c < nc) {
            const uint rowi = KV_ROW(cid[c], g);
            device const char4* kr = (device const char4*)(kq + rowi * QD);
            float dd[HG];
            for (int j = 0; j < HG; ++j) dd[j] = 0.0f;
            for (int gq = 0; gq < 4; ++gq) {
                const float scl = float(ksc[rowi * 4 + gq]);
                float ee[HG];
                for (int j = 0; j < HG; ++j) ee[j] = 0.0f;
                for (int i = 0; i < 16; ++i) {
                    const char4 k4 = kr[gq * 16 + i];
                    const int base = gq * 64 + 4 * i;
                    const float kv[4] = {float(k4.x), float(k4.y), float(k4.z), float(k4.w)};
                    for (int e = 0; e < 4; ++e)
                        for (int j = 0; j < HG; ++j) ee[j] = fma(qs[HG * hgrp + j][base + e], kv[e], ee[j]);
                }
                for (int j = 0; j < HG; ++j) dd[j] = fma(ee[j], scl, dd[j]);
            }
            for (int j = 0; j < HG; ++j) s[HG * hgrp + j][c] = dd[j] * 0.0625f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int h = sg; h < HPG; h += 8) {
        float m = -INFINITY;
        for (int c = lane; c < nc; c += 32) m = max(m, s[h][c]);
        m = simd_max(m);
        float l = 0.0f;
        for (int c = lane; c < nc; c += 32) {
            const float p = exp(s[h][c] - m);
            s[h][c] = p;
            l += p;
        }
        l = simd_sum(l);
        if (lane == 0) { mh[h] = m; lh[h] = l; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float acc[HPG];
    for (int h = 0; h < HPG; ++h) acc[h] = 0.0f;
    for (int cb = 0; cb < nc; cb += 8) {
        float v[8];
        const int m = min(8, nc - cb);
        for (int c = 0; c < 8; ++c) {
            v[c] = 0.0f;
            if (c < m) {
                const uint rowi = KV_ROW(cid[cb + c], g);
                v[c] = float(vq[rowi * QD + tid]) * float(vsc[rowi * 4 + (tid >> 6)]);
            }
        }
        for (int c = 0; c < m; ++c)
            for (int h = 0; h < HPG; ++h) acc[h] = fma(s[h][cb + c], v[c], acc[h]);
    }
    for (int h = 0; h < HPG; ++h) {
        device float* o = pp + (g * HPG + h) * (QD + 2);
        o[tid] = acc[h];
        if (tid == 0) { o[QD] = mh[h]; o[QD + 1] = lh[h]; }
    }
}

// ---- the decode window's selection split over the context: qsa_topk2 ran one 1024-thread threadgroup a row, six
// passes over every block's score (at 917K: 229K scores a row, a 64-core GPU with 1-3 threadgroups busy).  Two dispatches:
//   qsa_topk_part  grid (TOPK_SPLIT, T): each threadgroup keeps its slice's best TOPK_SLOT blocks by (score desc, index asc)
//                  (blocks of no cell - the empty tail - left out), ascending, in cand[t][s][..], cnt[t][s] of them
//   qsa_topk_merge grid (T): qsa_topk2's selection (cells, ties to the lowest cell) over those candidates, emitted ascending
// Every block the full selection takes is among its slice's best TOPK_SLOT (a block it takes has at most
// ceil(QBUDGET / 4) + 1 taken blocks ahead of it in that order, all in the full selection), and the candidates keep the
// blocks' order, so the ids are bitwise qsa_topk2's.  Not for the batch rows (rinfo).
#define TOPK_SPLIT 32
#define TOPK_SLOT ((QBUDGET + 3) / 4 + 8)
#if __METAL_VERSION__ >= 320   // (lambdas: macOS 15; without them the window keeps qsa_topk2)
// the slice's / candidates' radix select: the `need`-th largest key, weights w(i) (0 = left out); returns T, *need_eq
template <typename WK>
static inline uint topk_radix(uint n, WK wk, uint need, threadgroup atomic_uint* hist, threadgroup uint* sgs,
                              threadgroup uint* sel, ushort tid, ushort sg, ushort lane, thread uint& need_eq) {
    uint prefix = 0, pmask = 0;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        if (tid < 256) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i0 = 0; i0 < n; i0 += 1024) {
            const uint i = i0 + tid;
            uint w = 0, bin = 0;
            if (i < n) {
                uint k;
                const uint wi = wk(i, k);
                if (wi && (k & pmask) == prefix) { w = wi; bin = (k >> shift) & 255u; }
            }
            if (w) atomic_fetch_add_explicit(&hist[bin], w, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint cnt = 0, ex = 0;
        if (tid < 256) {
            cnt = atomic_load_explicit(&hist[255 - tid], memory_order_relaxed);
            ex = simd_prefix_exclusive_sum(cnt);
            if (lane == 31) sgs[sg] = ex + cnt;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 256) {
            uint above = ex;
            for (int i = 0; i < int(sg); ++i) above += sgs[i];
            if (above < need && above + cnt >= need) { sel[0] = 255u - tid; sel[1] = need - above; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix |= sel[0] << shift;
        pmask |= 255u << shift;
        need = sel[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    need_eq = need;
    return prefix;
}
// emits, ascending, every i with key > T and the first need_eq (by i) weight units with key == T: emit(i, take) for each i
// that takes something (take = w, or a part of it for key == T); returns nothing, out offsets via the prefix sums
template <typename WK, typename EM>
static inline void topk_emit(uint n, WK wk, uint T, uint need_eq, EM emit, threadgroup uint* sgs, threadgroup uint* sgs2,
                             ushort tid, ushort sg, ushort lane) {
    const uint per = (n + 1023) / 1024, i0 = min(n, uint(tid) * per), i1 = min(n, i0 + per);
    uint gt = 0, eq = 0;
    for (uint i = i0; i < i1; ++i) {
        uint k;
        const uint w = wk(i, k);
        if (!w) continue;
        if (k > T) gt += w;
        else if (k == T) eq += w;
    }
    const uint eqb = simd_prefix_exclusive_sum(eq);
    if (lane == 31) sgs2[sg] = eqb + eq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint eq_before = eqb;
    for (int i = 0; i < int(sg); ++i) eq_before += sgs2[i];
    const uint eq_take = eq_before >= need_eq ? 0u : min(eq, need_eq - eq_before);
    const uint mine = gt + eq_take;
    const uint mb = simd_prefix_exclusive_sum(mine);
    if (lane == 31) sgs[sg] = mb + mine;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint off = mb;
    for (int i = 0; i < int(sg); ++i) off += sgs[i];
    uint left = eq_take;
    for (uint i = i0; i < i1; ++i) {
        uint k;
        const uint w = wk(i, k);
        if (!w) continue;
        uint take = 0;
        if (k > T) take = w;
        else if (k == T) { take = min(w, left); left -= take; }
        if (take) { emit(i, off, take); off += take; }
    }
}
kernel void qsa_topk_part(device const float* scores [[buffer(0)]], device int* cand [[buffer(1)]], device uint* ccnt [[buffer(2)]],
                          constant QsaArgs& a [[buffer(3)]],
                          uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                          ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint hist[256];
    threadgroup uint sgs[32], sgs2[32], sel[2];
    const int s = int(tg.x), t = int(tg.y);
    const uint n_kv = a.pos0 + uint(t) + 1, n_bid = n_kv >> 2, nb = n_bid + 1;
    if (n_kv <= QBUDGET) return;   // the merge writes the identity
    const uint span = (nb + TOPK_SPLIT - 1) / TOPK_SPLIT, lo = min(nb, uint(s) * span), hi = min(nb, lo + span), n = hi - lo;
    device const float* sc = scores + uint(t) * (a.max_cells / 4 + 2);
    device int* oc = cand + (uint(t) * TOPK_SPLIT + uint(s)) * TOPK_SLOT;
    const uint tail_w = n_kv & 3u;
    auto wk = [&](uint i, thread uint& k) -> uint {   // weight 1 a block of cells (the empty tail block: 0)
        const uint b = lo + i;
        k = okey(sc[b]);
        return (b < n_bid || tail_w) ? 1u : 0u;
    };
    uint n_valid = n;
    if (hi == nb && !tail_w && n) n_valid = n - 1;
    if (n_valid <= TOPK_SLOT) {   // the whole slice
        for (uint i = tid; i < n_valid; i += 1024) oc[i] = int(lo + i);
        if (tid == 0) ccnt[uint(t) * TOPK_SPLIT + uint(s)] = n_valid;
        return;
    }
    uint need_eq = 0;
    const uint T = topk_radix(n, wk, TOPK_SLOT, hist, sgs, sel, tid, sg, lane, need_eq);
    topk_emit(n, wk, T, need_eq, [&](uint i, uint off, uint) { oc[off] = int(lo + i); }, sgs, sgs2, tid, sg, lane);
    if (tid == 0) ccnt[uint(t) * TOPK_SPLIT + uint(s)] = TOPK_SLOT;
}
kernel void qsa_topk_merge(device const float* scores [[buffer(0)]], device const int* cand [[buffer(1)]],
                           device const uint* ccnt [[buffer(2)]], device int* ids [[buffer(3)]], constant QsaArgs& a [[buffer(4)]],
                           uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                           ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint hist[256];
    threadgroup uint sgs[32], sgs2[32], sel[2];
    const int t = int(tg.x);
    const uint n_kv = a.pos0 + uint(t) + 1, n_bid = n_kv >> 2;
    device int* out = ids + t * QBUDGET;
    if (n_kv <= QBUDGET) {
        for (uint c = tid; c < n_kv; c += 1024) out[c] = int(c);
        return;
    }
    device const float* sc = scores + uint(t) * (a.max_cells / 4 + 2);
    device const int* cd = cand + uint(t) * TOPK_SPLIT * TOPK_SLOT;
    device const uint* cn = ccnt + uint(t) * TOPK_SPLIT;
    const uint tail_w = n_kv & 3u;
    auto wk = [&](uint j, thread uint& k) -> uint {   // candidate j: slice j / TOPK_SLOT, its (j % TOPK_SLOT)-th block
        const uint s = j / TOPK_SLOT, p = j - s * TOPK_SLOT;
        if (p >= cn[s]) { k = 0; return 0u; }
        const uint b = uint(cd[j]);
        k = okey(sc[b]);
        return b < n_bid ? 4u : tail_w;
    };
    const uint n = TOPK_SPLIT * TOPK_SLOT;
    uint need_eq = 0;
    const uint T = topk_radix(n, wk, uint(QBUDGET), hist, sgs, sel, tid, sg, lane, need_eq);
    topk_emit(n, wk, T, need_eq, [&](uint j, uint off, uint take) {
        const uint b = uint(cd[j]);
        for (uint c = 0; c < take; ++c) out[off + c] = int(4 * b + c);
    }, sgs, sgs2, tid, sg, lane);
}
#endif

// qsa_score_t for a prompt's many rows on a GPU of 32 lanes (Radeon): 80-85% of the fp32 peak, qsa_score_t ~13%.  A thread has one block and 4
// rows x 4 heads in registers, so nothing is added up across lanes.  The rows are the same for the whole threadgroup and read through `constant`:
// scalar loads.  grid (rows / 4, blocks / 128 + 1), 128 threads; the last threadgroup of a column does the rows' tail blocks (the dead key).
// The terms are added in another order than in qsa_score_t: the scores differ in the last bits.
kernel void qsa_score_p(constant float4* qidx [[buffer(0)]], device const uint4* pooled [[buffer(1)]], constant float4* dead [[buffer(2)]],
                        device float* scores [[buffer(3)]], constant QsaArgs& a [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
                        uint3 ng [[threadgroups_per_grid]], ushort t [[thread_index_in_threadgroup]]) {
    enum { RW = 4, NQ = RW * IH, KV = ID / 4 };
    const uint last = (a.pos0 + a.n_tok) >> 2, b = tg.y * 128 + t, r0 = tg.x * RW, stride = a.max_cells / 4 + 2;
    threadgroup float part[NQ][8];
    if (tg.y + 1 == ng.y) {
        const uint q = t >> 3, i = t & 7;
        float d = 0.0f;
        for (uint k = 0; k < KV / 8; ++k) d += dot(qidx[(r0 * IH + q) * KV + i * (KV / 8) + k], dead[i * (KV / 8) + k]);
        part[q][i] = d;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint row = r0 + t, n_kv = a.pos0 + row + 1;
        if (t >= RW || row >= a.n_tok) return;
        float s = 0.0f;
        for (uint h = 0; h < IH; ++h) {
            float x = 0.0f;
            for (uint j = 0; j < 8; ++j) x += part[t * IH + h][j];
            s += max(x, 0.0f);
        }
        scores[row * stride + (n_kv >> 2)] = (n_kv & 3) != 0 ? s + 1e9f : s;
        return;
    }
    if (b >= last) return;   // no row reads the pooled table from there on
    float s[NQ];
    for (uint q = 0; q < NQ; ++q) s[q] = 0.0f;
    for (uint k = 0; k < KV / 2; ++k) {   // 8 values
        const uint4 u = pooled[b * (KV / 2) + k];
        const float4 p[2] = {float4(as_type<half4>(u.xy)), float4(as_type<half4>(u.zw))};
        for (uint q = 0; q < NQ; q += 8) {
            float4 w[8][2];
            for (uint i = 0; i < 8; ++i) { w[i][0] = qidx[(r0 * IH + q + i) * KV + 2 * k]; w[i][1] = qidx[(r0 * IH + q + i) * KV + 2 * k + 1]; }
            for (uint z = 0; z < 2; ++z) for (uint e = 0; e < 4; ++e) for (uint i = 0; i < 8; ++i) s[q + i] = fma(w[i][z][e], p[z][e], s[q + i]);
        }
    }
    for (uint i = 0; i < RW; ++i) {
        const uint row = r0 + i;
        if (row < a.n_tok && b < (a.pos0 + row + 1) >> 2) scores[row * stride + b] = max(s[4 * i], 0.0f) + max(s[4 * i + 1], 0.0f) + max(s[4 * i + 2], 0.0f) + max(s[4 * i + 3], 0.0f);
    }
}

// The attention of a prompt's rows on a GPU of 32 lanes (Radeon), 8 query heads a kv head: 2.3x qsa_attn + qsa_merge.  Nothing is added up across
// lanes; what a whole simdgroup shares (q, then p, and the cells' ids) is read through `constant`: scalar loads.  The tokens are the fastest grid
// axis: neighbours pick mostly the same cells, so their K and V come from the cache.
#if QH / QKV == 8
#define QPC 512   // cells of a part of the value step
// q.k / 16 -> S [t][kv head][cell][8 heads]: a thread has one cell and all heads.  grid (T, QKV, cells / 256), 256 threads
kernel void qsa_attn_s(constant float4* q [[buffer(0)]], device const uint4* kq [[buffer(1)]], device const half4* ksc [[buffer(2)]], constant int* ids [[buffer(3)]],
                       device float4* S [[buffer(4)]], constant QsaArgs& a [[buffer(5)]], uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const uint c = tg.z * 256 + tid, t = tg.x;
    if (c >= min(a.pos0 + t + 1, uint(QBUDGET))) return;
    const uint r = KV_ROW(ids[t * QBUDGET + c], tg.y), q0 = (t * QH + tg.y * 8) * 64;
    const float4 sc = float4(ksc[r]);
    float d[8], e[8];
    for (uint h = 0; h < 8; ++h) d[h] = 0.0f;
    for (uint z = 0; z < 4; ++z) {
        for (uint h = 0; h < 8; ++h) e[h] = 0.0f;
        for (uint i = 0; i < 4; ++i) {
            const uint4 u = kq[r * 16 + z * 4 + i];
            for (uint j = 0; j < 4; ++j) {
                const float4 k = float4(as_type<char4>(u[j]));
                float4 v[8];
                for (uint h = 0; h < 8; ++h) v[h] = q[q0 + h * 64 + z * 16 + i * 4 + j];
                for (uint x = 0; x < 4; ++x) for (uint h = 0; h < 8; ++h) e[h] = fma(v[h][x], k[x], e[h]);
            }
        }
        for (uint h = 0; h < 8; ++h) d[h] = fma(e[h], sc[z], d[h]);
    }
    device float4* o = S + ((t * QKV + tg.y) * QBUDGET + c) * 2;
    o[0] = float4(d[0], d[1], d[2], d[3]) * 0.0625f;
    o[1] = float4(d[4], d[5], d[6], d[7]) * 0.0625f;
}
// softmax over a row's cells, in place.  grid (QKV, T), 256 threads
kernel void qsa_attn_p(device float4* S [[buffer(0)]], constant QsaArgs& a [[buffer(1)]], uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                       ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    enum { NV = (QBUDGET + 255) / 256 };
    const uint w = min(a.pos0 + tg.y + 1, uint(QBUDGET));
    device float4* s = S + (tg.y * QKV + tg.x) * QBUDGET * 2;
    threadgroup float4 M[8][2], L[8][2];
    float4 m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f}, v[NV][2];
    uint n = 0;
    for (uint c = tid; c < w; c += 256, ++n) for (uint i = 0; i < 2; ++i) { v[n][i] = s[2 * c + i]; m[i] = max(m[i], v[n][i]); }
    for (uint i = 0; i < 2; ++i) { m[i] = simd_max(m[i]); if (lane == 0) M[sg][i] = m[i]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < 2; ++i) for (uint g = 0; g < 8; ++g) m[i] = max(m[i], M[g][i]);
    for (uint k = 0; k < n; ++k) for (uint i = 0; i < 2; ++i) { v[k][i] = fast::exp(v[k][i] - m[i]); l[i] += v[k][i]; }
    for (uint i = 0; i < 2; ++i) { l[i] = simd_sum(l[i]); if (lane == 0) L[sg][i] = l[i]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < 2; ++i) { l[i] = 0.0f; for (uint g = 0; g < 8; ++g) l[i] += L[g][i]; l[i] = 1.0f / l[i]; }
    for (uint k = 0; k < n; ++k) for (uint i = 0; i < 2; ++i) s[2 * (tid + 256 * k) + i] = v[k][i] * l[i];
}
// p.v over a part of the cells -> part [part][t][QH][QD]: a thread has 8 dimensions of all heads.  grid (T, QKV, QBUDGET / QPC), 32 threads
kernel void qsa_attn_v(constant float4* P [[buffer(0)]], device const uint2* vq [[buffer(1)]], constant half4* vsc [[buffer(2)]], constant int* ids [[buffer(3)]],
                       device float4* part [[buffer(4)]], constant QsaArgs& a [[buffer(5)]], uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const uint t = tg.x, w = min(a.pos0 + t + 1, uint(QBUDGET)), c0 = tg.z * QPC, c1 = tg.z + 1 == QBUDGET / QPC ? w : min(w, c0 + QPC);
    constant float4* p = P + (t * QKV + tg.y) * QBUDGET * 2;
    constant int* id = ids + t * QBUDGET;
    float4 y[2][8];
    for (uint n = 0; n < 2; ++n) for (uint h = 0; h < 8; ++h) y[n][h] = 0.0f;
    const uint z = tid >> 3;
    const bool z0 = z & 1, z1 = z & 2;
    uint c = c0;
    for (; c + 4 <= c1; c += 4) {
        uint2 raw[4]; half4 sc[4]; float4 pp[4][2];
        for (uint j = 0; j < 4; ++j) {
            const uint r = KV_ROW(id[c + j], tg.y);
            raw[j] = vq[r * 32 + tid]; sc[j] = vsc[r]; pp[j][0] = p[2 * (c + j)]; pp[j][1] = p[2 * (c + j) + 1];
        }
        for (uint j = 0; j < 4; ++j) {
            const float4 s4 = float4(sc[j]);
            const float s = select(select(s4.x, s4.y, z0), select(s4.z, s4.w, z0), z1);
            for (uint n = 0; n < 2; ++n) {
                const float4 v = float4(as_type<char4>(raw[j][n])) * s;
                for (uint x = 0; x < 4; ++x) for (uint h = 0; h < 8; ++h) y[n][h][x] = fma(pp[j][h >> 2][h & 3], v[x], y[n][h][x]);
            }
        }
    }
    for (; c < c1; ++c) {
        const uint r = KV_ROW(id[c], tg.y);
        const uint2 raw = vq[r * 32 + tid];
        const float s = float(vsc[r][z]);
        for (uint n = 0; n < 2; ++n) { const float4 v = float4(as_type<char4>(raw[n])) * s; for (uint h = 0; h < 8; ++h) y[n][h] = fma(float4(p[2 * c + (h >> 2)][h & 3]), v, y[n][h]); }
    }
    for (uint n = 0; n < 2; ++n) for (uint h = 0; h < 8; ++h) part[((tg.z * a.n_tok + t) * QH + tg.y * 8 + h) * 64 + tid * 2 + n] = y[n][h];
}
// the parts together, * sigmoid(gate) -> [t][QH][QD].  a thread a float4: grid (T * QH / 4), 256 threads
kernel void qsa_attn_g(device const float4* part [[buffer(0)]], device const float4* qfull [[buffer(1)]], device float4* out [[buffer(2)]], constant QsaArgs& a [[buffer(3)]],
                       uint i [[thread_position_in_grid]]) {
    float4 s = part[i];
    for (uint k = 1; k < QBUDGET / QPC; ++k) s += part[k * a.n_tok * QH * 64 + i];
    out[i] = s * fast::divide(1.0f, 1.0f + fast::exp(-qfull[(i >> 6) * 128 + 64 + (i & 63)]));
}
#endif

// The K/V of a long context stay in RAM: the pages of 4 cells that a slice of the prompt picked go to VRAM, and the picks are renumbered to that copy.
// The next slices of the group (fresh = 0) keep what is there and add what is new; a copy that is full starts over.
struct KvArgs { uint pos0, n_tok, n_blocks, fresh, cap; };
// grid (n_tok * QBUDGET / 256), 256 threads
kernel void qsa_kv_mark(device const int* ids [[buffer(0)]], device uint* flag [[buffer(1)]], constant KvArgs& a [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    const uint t = i / QBUDGET, c = i % QBUDGET;
    if (t < a.n_tok && c < min(a.pos0 + t + 1, uint(QBUDGET))) flag[uint(ids[i]) >> 2] = 1u;
}
// slot [page] (0: not in the copy, else 1 + its place), page [k] the k-th to copy, n {the first new place, how many are new, held}; the marks cleared.
// 1 threadgroup of 1024
kernel void qsa_kv_slots(device uint* flag [[buffer(0)]], device uint* slot [[buffer(1)]], device uint* page [[buffer(2)]], device uint* n [[buffer(3)]], device uint* stat [[buffer(4)]],
                         constant KvArgs& a [[buffer(5)]], ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]]) {
    enum { GS = 32 };   // simdgroups of 32 lanes.  A constant: with 1024 / threads_per_simdgroup the Radeon's compiler sums S wrongly
    threadgroup uint S[GS], A[GS];
    const uint k = (a.n_blocks + 1023) / 1024, id = uint(sg) * 32 + lane, b0 = min(id * k, a.n_blocks), b1 = min(b0 + k, a.n_blocks);
    const uint held = a.fresh ? 0u : n[2];
    uint add = 0, all = 0;
    for (uint b = b0; b < b1; ++b) { all += flag[b]; add += flag[b] != 0u && slot[b] == 0u; }
    const uint sall = simd_sum(all), sadd = simd_sum(add);
    if (lane == 0) { A[sg] = sall; S[sg] = sadd; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint tadd = 0;
    for (uint g = 0; g < GS; ++g) tadd += S[g];
    const bool over = a.fresh || held + tadd > a.cap;
    const uint first = over ? 0u : held;
    uint at = simd_prefix_exclusive_sum(over ? all : add), tot = 0;
    for (uint g = 0; g < GS; ++g) { const uint x = over ? A[g] : S[g]; if (g < sg) at += x; tot += x; }
    for (uint b = b0; b < b1; ++b) {
        if (over) slot[b] = 0u;
        if (flag[b] != 0u) {
            flag[b] = 0u;
            if (slot[b] == 0u) { page[at] = b; slot[b] = 1u + first + at++; }
        }
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0) {
        n[0] = first; n[1] = tot; n[2] = first + tot;
        stat[0] += tot; stat[1] = max(stat[1], first + tot); stat[2] += 1; stat[3] += !a.fresh && over;
    }
}
// a page a threadgroup.  grid (the most pages there can be), 128 threads
kernel void qsa_kv_copy(device const uint* n [[buffer(0)]], device const uint* page [[buffer(1)]], device const uint4* kq [[buffer(2)]], device const uint4* vq [[buffer(3)]],
                        device const half4* ksc [[buffer(4)]], device const half4* vsc [[buffer(5)]], device uint4* kq1 [[buffer(6)]], device uint4* vq1 [[buffer(7)]],
                        device half4* ksc1 [[buffer(8)]], device half4* vsc1 [[buffer(9)]], uint k [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    if (k >= n[1]) return;
    const uint b = page[k], s = n[0] + k, W = 4 * QKV * QD / 16;
    for (uint i = tid; i < W; i += 128) { kq1[s * W + i] = kq[b * W + i]; vq1[s * W + i] = vq[b * W + i]; }
    if (tid < 4 * QKV) { ksc1[s * 4 * QKV + tid] = ksc[b * 4 * QKV + tid]; vsc1[s * 4 * QKV + tid] = vsc[b * 4 * QKV + tid]; }
}
kernel void qsa_kv_renum(device int* ids [[buffer(0)]], device const uint* slot [[buffer(1)]], constant KvArgs& a [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    const uint t = i / QBUDGET, c = i % QBUDGET;
    if (t < a.n_tok && c < min(a.pos0 + t + 1, uint(QBUDGET))) { const uint x = uint(ids[i]); ids[i] = int((slot[x >> 2] - 1u) * 4 + (x & 3u)); }
}
