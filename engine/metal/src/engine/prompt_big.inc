// metal/src/engine/prompt_big.inc (included by window.cpp) - prompts in large groups of tokens (STRATA_METAL_PROMPT_CHUNK, 512) on a Mac whose
// GPU has its own memory (cpu_moe_): prompt_chunk()'s layer chain in fp32 with a matrix-by-matrix kernel that needs no simdgroup matrices
// (kernels/prompt_ml.metal) and all routed experts on the CPU (cpu_gemm.hpp).  The GDN state, the conv history, the K/V and indexer cells
// and the PLE history are the decode window's own, so decoding goes on from them.  STRATA_METAL_PROMPT_CHUNK=0: windows of 8 tokens.

struct Window::BigPrompt {
    int MT = 0, QS = 64, lib = -1, lgdn = -1;
    // What a group keeps while the other one is on the GPU.  Two groups run at once: the GPU works on one while the CPU has the other's
    // experts; every other buffer lives only between a host turn's end and the next one's start.
    struct Group {
        mtl::Buffer R;                               // the host writes it
        mtl::Buffer emb, emb1;                       // the PLE rows, in RAM: written while layer 0 runs; and the next chunk's
        mtl::Buffer cx, ci, cw, cy;                  // the hand-over, in RAM: x and y in 16 bits
        mtl::Buffer vx, vi, vw, vy, vt, vtok, vmap, vg;   // and in VRAM, for two groups: copied beside the kernels
        mtl::Buffer inj[2], ys, sgv;
        mtl::Buffer xq, xqs;                         // the experts' input in 8 bits, token after token, for the picks the GPU does
        mtl::Buffer xt, xtok, xmap, xg;              // written by the host's turn, in RAM: tiles, the picks' tokens, the picks' rows, the grids
        std::vector<uint8_t> uses;                   // the slots its last turn gave the GPU work on
        int T = 0;
    } g[2];
    mtl::Buffer normW, hist;                         // the PLE's normed rows (the host reads the last ones), and the history between the groups
    // work buffers in VRAM.  big: the HC up product | the GDN's qkv | the attention's q and gate - never two of them at a time
    mtl::Buffer bo, xn, big, lo, mixed, z, al, be, gqn, gkn, gvc, ggb, gkq, go, yh, y, kcur, vcur, iqr, ikr, qcur, qidx, scores,
        qids, part, XQ, logits, ids, wts, gsh, ush, hh, pkey, pval, keyn, qn, gated;
    mtl::Buffer xq, xqs;                             // the 8-bit copy of the matrix input at hand and its scales (pb_q8)
    mtl::Pipeline dot;                               // ml_q8p_dot, if this GPU runs it
    bool dp4a = false;
    // The routed experts the GPU holds (expert_slots.hpp) do their picks on the GPU, at the start of the group's next segment; and in its turn
    // the host hands over up to xup of the layer's busiest experts, into the slots of the least used ones.  The copies run during
    // the turn on a queue of their own, straight from the mapped model file: the Radeon copies beside its kernels at no cost to them.  A slot the
    // other group's running segment reads is never overwritten, and the turn ends after its copies have landed.
    std::map<int, mtl::Pipeline> xk;                  // ml_x_dot for each of the experts' formats
    bool xs = false;
    int xup = 40, xmin = 8, xumin = 16, xcap = 0;   // copies a turn; a held expert's fewest picks, a copied one's; picks a turn
    size_t roll = 0;
    std::vector<float> score;                        // a layer and expert's picks, halved a chunk
    std::vector<int32_t> left;                       // the CPU's picks
    std::vector<mtl::Context::CopyFrom> cp;
    std::vector<mtl::Buffer> xw;                     // gate, up and down of every layer as buffers over the file's pages
    // The cost rule (STRATA_METAL_PROMPT_COSTS=file, off by default): no limits, but this machine's speeds, measured once and read from the file,
    // so that one prompt always gives one result (=auto: measured at the first start on this Mac, big_measure).  A turn runs beside the GPU's segment; its length is that of the slowest of the CPU's work,
    // the copies and the segment, and big_split takes the split whose length is least.
    struct Costs {
        bool on = false;
        double cpu0 = 0, cpu1 = 0;                   // ms a turn, ms a token
        std::map<int, std::array<double, 3>> cpu;    // by format: ms an expert, ms a pick, ms a pick more for the experts of <= 12
        std::array<double, 4> seg[4] = {};           // the GPU's other work in a segment: ms, ms a token; before a GDN layer, before a QSA layer, behind layer 0, behind the last
        std::map<int, std::array<double, 2>> gpu;    // by format: ms a tile of 32 picks, ms a pick
        double cp0 = 0, cp1 = 0;                     // copies: ms a turn, ms a MB
        double slow = 0;                             // ms a ms of copies costs the segment beside it
        double eps = 0.02;                           // what a ms of the ones that are not the slowest counts
        int mode = 0;
    } cost;
    struct TurnLog { bool part = false; int at = 0, kind = 0, l, T, fmt, ncp, gexp, gpicks, gtiles, cexp, cpicks, cfew, held; double mb, split_ms, cpu_ms, cp_ms, wait_ms, seg_ms, idle_ms, want_cpu, want_gpu, want_cp; };
    std::vector<TurnLog> tlog;                       // STRATA_METAL_PROMPT_TURNS=file: every turn's work and times
    std::vector<TurnLog> seen;                       // the turns big_measure() learns from
    bool log = std::getenv("STRATA_METAL_PROMPT_TURNS") != nullptr;
    int cal = std::getenv("STRATA_METAL_PROMPT_CAL") ? std::atoi(std::getenv("STRATA_METAL_PROMPT_CAL")) : 0;   // measuring this machine: a share of its own a turn
    float cpu_most = -1;                             // big_measure(): the CPU leaves the picks beyond this many a token out (-1: does all)
    std::string cost_file, cost_key;                 // =auto: where the speeds are kept, and what they were measured on; cost_file set and cost.on false: to be measured
    double ran[2] = {0, 0};                          // the segment's time each group's last split expects
    double cpu_avg = 0, want[3] = {};
    int start = 0;                                   // the cells before the first group
    double cp_ms = 0;                                // waiting for copies at the end of a turn
    int64_t xpicks = 0, xall = 0, xcopied = 0;
    // The PLE rows come from the SSD: a thread of its own reads a chunk's while layer 0 runs, and the next chunk's behind the layers after it.
    struct Ahead {
        std::vector<uint32_t> rows;
        int T[2] = {0, 0};
        std::shared_future<std::string> got[2];      // the error, empty: none
        void wait() { for (auto& g : got) if (g.valid()) g.wait(); }
    } now, nxt;
    std::vector<int32_t> ntok;                       // the two tokens before the next chunk, and its own
    int nT[2] = {0, 0};
    double rows_ms = 0;                              // waiting for them
    CpuGemm cpu;
    int ng = 1;
    mtl::Buffer kq1, vq1, ksc1, vsc1, kflag, kslot, kpage, kn, kstat;   // the K/V in RAM: the pages a slice picked, in VRAM
    size_t kcap = 0;                                 // their most
    const std::vector<int>* layers = nullptr;
    double cpu_ms = 0;
};

int Window::big_rows() {
    static const int want = [] { const char* e = std::getenv("STRATA_METAL_PROMPT_CHUNK"); return e ? std::atoi(e) : 1024; }();
    if (!cpu_moe_ || lp_ || want < 16) return 0;
    if (bp_ == nullptr) {
        for (const auto& L : cm_.layers) if (!CpuGemm::supported(L.f.gu_type, L.f.d_type, N, NFF)) return 0;
        for (const auto& [nm, t] : f_.tensors)   // the matrices the kernel reads
            if (nm.rfind("blk.", 0) == 0 && t.shape.size() == 2 && nm.find("_exps.") == std::string::npos && nm.find("_conv1d.") == std::string::npos && !q8off_.count(nm) &&
                T(nm).type != ref::Q8_0 && T(nm).type != ref::BF16 && T(nm).type != ref::F32) {
                static bool said = false;
                if (!said) std::fprintf(stderr, "strata metal: prompts in small groups: %s has type %d, the prompt's kernels read Q8_0, BF16 and F32\n", nm.c_str(), (int) T(nm).type);
                said = true;
                return 0;
            }
        int r = std::min(want, 4096);
        const double kv_gather = kv_ram_ ? 134e6 : 0;   // big_init: kq1 .. vsc1
        if (std::getenv("STRATA_METAL_PROMPT_CHUNK") == nullptr)   // smaller groups (0.61 to 0.66 MB a token) when a long context leaves little VRAM: decoding slows to half once it is full
            while (r > 64 && (double) cx_->vram_left() - 0.66e6 * r - kv_gather < 450e6) r /= 2;
        big_init(r);
    }
    return bp_->MT;
}

// The model file's experts as buffers the GPU copies from.  After the slots are made: Metal counts them as memory in use.
void Window::big_map() {
    if (!bp_ || !bp_->xs || xs_n_ == 0) return;
    BigPrompt& p = *bp_;
    for (const auto& L : cm_.layers) for (int k = 0; k < 3; ++k) {
        const uint8_t* w = k == 0 ? L.gate : k == 1 ? L.up : L.down;
        const uintptr_t pg = 16384, a = (uintptr_t) w / pg * pg, z = ((uintptr_t) w + (size_t) nexp_ * (k == 2 ? L.ds : L.gs) + pg - 1) / pg * pg;
        p.xw.push_back(cx_->wrap_map((void*) a, z - a));
    }
    xs_.fill_max = 64;
    cx_->touch_host(p.xw);   // macOS wires a buffer at its first use, 5 ms each: here (0.6 s) and not in the first prompt's turns
}

// more experts than the staging block takes: straight from the mapped file, beside the next window
void Window::big_fill(const std::vector<ExpertSlots::Swap>& v) {
    BigPrompt& p = *bp_;
    std::vector<mtl::Context::CopyFrom> c;
    for (const auto& x : v) {
        const size_t l = (size_t) (x.pair / nexp_), e = (size_t) (x.pair % nexp_);
        const auto& L = cm_.layers[l];
        for (size_t k = 0; k < 3; ++k) {
            const mtl::Buffer& w = p.xw[3 * l + k];
            c.push_back({&w, (size_t) ((k == 0 ? L.gate : k == 1 ? L.up : L.down) - (const uint8_t*) w.ptr) + e * (k == 2 ? L.ds : L.gs), xs_off(x.slot) + k * L.gs, k == 2 ? L.ds : L.gs});
        }
    }
    cx_->copy_commit(XS_, c);
}

int Window::big_slots() const { return bp_ && bp_->xs && bp_->xup > 0 ? 2 * bp_->xup + 4 : 0; }

void Window::big_init(int rows) {
    const double t0 = now_ms();
    bp_ = std::make_shared<BigPrompt>();
    BigPrompt& p = *bp_;
    p.MT = rows;
    p.QS = std::min(rows, 64);
    const strata_metal::MslLib a = strata_metal::lib_prompt_ml(), g = strata_metal::lib_prompt_gdn();
    p.lib = cx_->compile(a.files, a.prelude);
    p.lgdn = cx_->compile(g.files, g.prelude);
    const size_t MT = (size_t) rows, QS = (size_t) p.QS;
    const int MB = (int) max_cells_ / 4 + 2;
    size_t tot = 0;
    const int XC = std::any_of(cm_.layers.begin(), cm_.layers.end(), [](const auto& L) { return L.f.gu_type != ref::Q4_K || L.f.d_type != ref::Q4_K; }) ? 6 : 5;   // picks a token the GPU has room for (big_split's share)
    const size_t XW = (size_t) XC * (2 * NFF + NFF / 4 + NFF / 16 + N / 4 + N / 16) + 64;   // their work space in p.xn (big_chunk: oq, os, ox, oxs)
    // V: the GPU's own work space.  It lies behind the expert slots, in their block, and holds more experts while the model writes
    // (xs_lend).  First a round that only counts (real = false), then the block, then the buffers.
    bool real = false, lent = false;
    size_t priv = 0;
    auto V = [&](size_t n) {
        const size_t at = priv;
        priv += (4 * n + 255) / 256 * 256;
        if (!real) return mtl::Buffer();
        tot += 4 * n;
        if (lent) { mtl::Buffer v = XS_; v.bias = xs_lent_at_ + at; v.bytes = 4 * n; return v; }
        mtl::Buffer b = cx_->alloc_private(4 * n);
        if (!b.handle) { std::fprintf(stderr, "strata metal: no %zu bytes of VRAM for the prompt\n", 4 * n); std::exit(4); }
        return b;
    };
    auto H = [&](size_t n) { tot += 4 * n; return real ? cx_->alloc(4 * n) : mtl::Buffer(); };
    const auto S = [&](size_t n) { tot += n; return real ? cx_->alloc_shared(n) : mtl::Buffer(); };
    const auto U = [&](size_t n) { tot += n; if (!real) return mtl::Buffer(); mtl::Buffer b = cx_->alloc_private(n, true); if (!b.handle) { std::fprintf(stderr, "strata metal: no %zu bytes of VRAM for the prompt\n", n); std::exit(4); } return b; };
    p.cpu.init(cm_.layers[0].f, TOPK, rows);
    std::string why = "no repacked matrices";
    p.dp4a = !packed_.empty() && cx_->pipeline_dot(p.lib, "ml_q8p_dot", 512, p.dot, why) && big_dot_check(why);
    if (p.dp4a) pkey_of_[&p.dot] = "pb:ml_q8p_dot";
    const char* xe = std::getenv("STRATA_METAL_PROMPT_EXPERTS");   // copies a turn, fewest picks (held, copied); 0,0,0: all on the CPU
    if (xe) std::sscanf(xe, "%d,%d,%d", &p.xup, &p.xmin, &p.xumin);
    p.xup = std::clamp(p.xup, 0, 64);
    if (const char* f = std::getenv("STRATA_METAL_PROMPT_COSTS"); f && *f && std::string(f) != "0") {
        std::string file = f;
        const bool own = file == "auto";
        if (own) file = big_cost_file();
        if (!own || !file.empty()) p.cost.on = big_cost_read(file, own ? p.cost_key : "");
        if (own && !p.cost.on) p.cost = {};
        if (!own && !p.cost.on) { std::fprintf(stderr, "strata metal: cannot read %s\n", f); std::exit(4); }
        if (own && p.cost.on) std::fprintf(stderr, "strata metal: this Mac's speeds for the prompt's experts: %s\n", file.c_str());
        if (const char* m = std::getenv("STRATA_METAL_PROMPT_MODE")) std::sscanf(m, "%d,%lf", &p.cost.mode, &p.cost.eps);
    }
    p.xcap = XC * rows / 8 * 8;
    std::string wx;
    std::set<int> types;
    bool fit = cm_.blob() % 256 == 0 && 4 * NFF <= N && NFF % 256 == 0 && N % 256 == 0;
    for (const auto& L : cm_.layers) { types.insert({L.f.gu_type, L.f.d_type}); fit = fit && L.gs % 16 == 0 && L.ds % 16 == 0; }
    if (p.dp4a && p.xmin > 0 && fit && std::all_of(types.begin(), types.end(), [&](int t) {
            const std::string fn = "ml_x" + std::to_string(t) + "_dot";
            if (!cx_->pipeline_dot(p.lib, fn, 512, p.xk[t], wx) || !big_x_check(t, wx)) { wx = fn + ": " + wx; return false; }
            pkey_of_[&p.xk[t]] = "pb:" + fn;
            return true;
        })) {
        p.xs = true;
        p.score.assign((size_t) G_NL * nexp_, 0.0f);
        p.left.resize(MT * TOPK);
    }
    const auto make = [&] {
    tot = priv = 0;
    for (auto& g : p.g) {
        g.R = H(MT * HC * N);
        if (ple_on_) { g.emb = S(4 * MT * N); g.emb1 = S(4 * MT * N); }
        g.cx = S(2 * MT * N); g.cy = S(2 * MT * N);
        g.vx = U(2 * MT * N); g.vy = U(2 * MT * N); g.vi = U(4 * MT * TOPK); g.vw = U(4 * MT * TOPK);
        g.ci = S(4 * MT * TOPK); g.cw = S(4 * MT * TOPK);
        g.inj[0] = V(MT * HC); g.inj[1] = V(MT * HC); g.ys = V(MT * N); g.sgv = V(MT);
    }
    if (ple_on_) { p.hist = V((size_t) G_HCD * strata::kernels::NG_HIST); p.normW = H(MT * G_HCD); p.pkey = V(MT * G_HCD); p.pval = V(MT * N); p.keyn = V(MT * G_HCD); p.qn = V(MT * G_HCD); p.gated = V(MT * G_HCD); }
    p.bo = V(MT * N); p.xn = V(MT * std::max((size_t) HC * N, XW)); p.big = std::getenv("STRATA_METAL_EXPERT_CHECK") ? H(MT * (size_t) std::max({HC * N, G_CONV, G_QFULL, XC * N})) : V(MT * (size_t) std::max({HC * N, G_CONV, G_QFULL, XC * N}));
    p.lo = V(MT * LR); p.mixed = V(MT * N); p.z = V(MT * G_ZV); p.al = V(MT * G_HV); p.be = V(MT * G_HV);
    p.gqn = V(MT * G_HK * G_SS); p.gkn = V(MT * G_HK * G_SS); p.gvc = V(MT * G_ZV); p.ggb = V(MT * G_HV * 2); p.gkq = V(MT * G_HK);
    p.go = V(MT * G_ZV); p.yh = V(MT * G_ZV / 2); p.y = V(MT * G_ZV); p.kcur = V(MT * G_KV); p.vcur = V(MT * G_KV); p.iqr = V(MT * G_IQR); p.ikr = V(MT * G_ID);
    p.qcur = V(MT * G_QOUT); p.qidx = V(MT * G_IH * G_ID); p.scores = V(QS * (size_t) MB); p.qids = V(QS * G_BUD);
    p.part = V(QS * G_QCHUNKS * G_QH * (G_QD + 2)); p.XQ = V((MT + 4 * QS) * G_QOUT);
    if (kv_ram_ && !(std::getenv("STRATA_METAL_KV_GATHER") && std::getenv("STRATA_METAL_KV_GATHER")[0] == '0') && P(lqsa_, "qsa_kv_slots", {}, "qsa_kv_slots")->simd_width == 32) {   // 0: the attention reads RAM
        p.kcap = std::min((size_t) MB, QS * (G_BUD / 4 + 1));
        const size_t cells = p.kcap * 4 * G_QKV;
        p.kq1 = V(cells * G_QD / 4); p.vq1 = V(cells * G_QD / 4); p.ksc1 = V(cells * 2); p.vsc1 = V(cells * 2);
        p.kflag = H((size_t) MB + 1024); p.kslot = V((size_t) MB + 1024); p.kpage = V(p.kcap); p.kn = V(4); p.kstat = S(64);
    }
    p.logits = V(MT * nexp_); p.ids = V(MT * TOPK); p.wts = V(MT * TOPK); p.gsh = V(MT * NFF); p.ush = V(MT * NFF); p.hh = V(MT * NFF);
    if (p.dp4a) {
        p.xq = V((MT + 7) / 8 * 8 * HC * N / 4);
        p.xqs = V((MT + 7) / 8 * 8 * HC * N / 32);
    }
    if (p.xs) {
        for (auto& g : p.g) {
            g.xq = V(MT * N / 4); g.xqs = V(MT * N / 16);
            g.xt = S(20 * (size_t) (p.xcap / 32 + nexp_)); g.xtok = S(4 * (size_t) p.xcap); g.xmap = S(4 * MT * TOPK); g.xg = S(80);
            if (real) { g.vt = U(g.xt.bytes); g.vtok = U(g.xtok.bytes); g.vmap = U(g.xmap.bytes); g.vg = U(80); }
        }
    }
    };
    make();
    lent = p.xs && !(std::getenv("STRATA_METAL_EXPERT_LEND") && std::getenv("STRATA_METAL_EXPERT_LEND")[0] == '0') && xs_alloc(priv, tot);
    real = true;
    make();
    if (!wx.empty()) std::fprintf(stderr, "strata metal: the prompt's routed experts stay on the CPU (%s)\n", wx.c_str());
    std::fprintf(stderr, "strata metal: 8-bit dot products for the prompt: %s\n", p.dp4a ? "on" : ("off (" + why + ")").c_str());
    std::fprintf(stderr, "strata metal: prompts in groups of %d tokens (%.0f MB of buffers), set up in %.0f ms\n", rows, tot / 1e6, now_ms() - t0);
}

// the rewritten kernel on a small matrix, against the CPU: rows and columns that do not fill the last threadgroup, sliced and not
bool Window::big_dot_check(std::string& why) {
    const int K = 512, R = 71, C = 77, CG = 80, nb = K / 32, rb = K + 2 * nb;
    mtl::Buffer w = cx_->alloc_shared((size_t) rb * R), q = cx_->alloc_shared((size_t) K * CG), xs = cx_->alloc_shared(4 * (size_t) nb * CG), y = cx_->alloc_shared(4 * (size_t) R * C * 2);
    uint32_t z = 12345;
    const auto rnd = [&] { z = z * 1664525u + 1013904223u; return (int) (z >> 12); };
    for (int r = 0; r < R; ++r) {
        for (int k = 0; k < K; ++k) w.as<int8_t>()[r * rb + k] = (int8_t) (rnd() % 255 - 127);
        for (int b = 0; b < nb; ++b) ((uint16_t*) (w.as<uint8_t>() + r * rb + K))[b] = (uint16_t) (0x3c00 + rnd() % 1024);   // halves in 1 .. 2
    }
    for (int i = 0; i < K * CG; ++i) q.as<int8_t>()[i] = (int8_t) (rnd() % 255 - 127);
    for (int i = 0; i < nb * CG; ++i) xs.as<float>()[i] = 1.0f + (float) (rnd() % 1000) / 1000.0f;
    // value k of column c, and its block's scale: the columns in groups of 8, 16 values of each side by side
    const auto qv = [&](int c, int k) { return (int) q.as<int8_t>()[((c / 8 * (K / 16) + k / 16) * 8 + c % 8) * 16 + k % 16]; };
    const auto sv = [&](int c, int b) { return (double) xs.as<float>()[(c / 8 * nb + b) * 8 + c % 8]; };
    struct { int K, rows, cols, row_bytes, ldy; uint32_t zero; } a{K, R, C, rb, R, 0};
    for (uint32_t sl = 1; sl <= 2; ++sl) {
        std::memset(y.ptr, 0x7f, 4 * (size_t) R * C * 2);
        mtl::Dispatch d;
        d.p = &bp_->dot;
        d.args = {mtl::Arg::B(w), mtl::Arg::B(q), mtl::Arg::B(y), mtl::Arg::V(a), mtl::Arg::B(xs)};
        d.grid[0] = (uint32_t) (C + 31) / 32; d.grid[1] = (uint32_t) (R + 63) / 64; d.grid[2] = sl;
        d.tg[0] = 128;
        mtl::require_fit(d, "dot check");
        cx_->run_graph({d});
        for (int c = 0; c < C; ++c)
            for (int r = 0; r < R; ++r) {
                double want = 0, mag = 0, got = 0;
                for (int b = 0; b < nb; ++b) {
                    int v = 0;
                    for (int k = 0; k < 32; ++k) v += w.as<int8_t>()[r * rb + b * 32 + k] * qv(c, b * 32 + k);
                    const double x = v * (1.0 + (((const uint16_t*) (w.as<uint8_t>() + r * rb + K))[b] - 0x3c00) / 1024.0) * sv(c, b);
                    want += x; mag += std::fabs(x);
                }
                for (uint32_t s = 0; s < sl; ++s) got += y.as<float>()[(size_t) s * R * C + (size_t) c * R + r];
                if (!(std::fabs(got - want) <= 1e-5 * mag)) { why = "wrong results"; return false; }
            }
    }
    return true;
}

// the same for the experts' kernel: a full tile and two that are not
bool Window::big_x_check(int type, std::string& why) {
    const int K = 512, R = 128, bb = (int) ref::row_bytes(type, 256), rb = K / 256 * bb, n[3] = {32, 9, 21}, NT = 32 + 16 + 24, P = NT;   // (the picks of a tile start at a multiple of 8)
    mtl::Buffer w = cx_->alloc_shared((size_t) rb * R * 3), x = cx_->alloc_shared((size_t) K * NT), xs = cx_->alloc_shared(8 * (size_t) K / 32 * NT),
                y = cx_->alloc_shared(4 * (size_t) R * P), tl = cx_->alloc_shared(20 * 3);
    uint32_t z = 54321;
    const auto rnd = [&] { z = z * 1664525u + 1013904223u; return (int) (z >> 12); };
    for (size_t i = 0; i < (size_t) rb * R * 3; ++i) w.as<uint8_t>()[i] = (uint8_t) rnd();
    for (size_t b = 0; b < (size_t) rb * R * 3; b += (size_t) bb)
        for (int k = 0; k < (type == ref::Q4_K || type == ref::Q5_K ? 2 : 1); ++k) *(uint16_t*) (w.as<uint8_t>() + b + (type == ref::Q6_K ? 208 : 2 * k)) = (uint16_t) (0x3c00 + rnd() % 1024);
    std::vector<float> xf((size_t) K * NT), wf((size_t) K);
    for (int b = 0; b < K / 32 * NT; ++b) {
        const float d = 1.0f + (float) (rnd() % 1000) / 1000.0f;
        int sum = 0;
        const int c = b / (K / 32), at = (c / 8 * (K / 32) + b % (K / 32)) * 8 + c % 8;   // the columns in groups of 8
        for (int k = 0; k < 32; ++k) { const int v = rnd() % 255 - 127; x.as<int8_t>()[((at / 8 * 2 + k / 16) * 8 + at % 8) * 16 + k % 16] = (int8_t) v; xf[(size_t) b * 32 + k] = d * v; sum += v; }
        xs.as<float>()[2 * at] = d; xs.as<float>()[2 * at + 1] = d * sum;
    }
    struct Tile { uint32_t off[3], first, n; };
    for (int i = 0, at = 0; i < 3; at += (n[i++] + 7) / 8 * 8) { const uint32_t o = (uint32_t) (rb * R * i / 16); tl.as<Tile>()[i] = {{o, o, o}, (uint32_t) at, (uint32_t) n[i]}; }
    struct { int K, rows, row_bytes, down, zstride; uint32_t zero; } a{K, R, rb, 0, 0, 0};
    mtl::Dispatch d;
    d.p = &bp_->xk.at(type);
    d.args = {mtl::Arg::B(w), mtl::Arg::B(x), mtl::Arg::B(xs), mtl::Arg::B(y), mtl::Arg::V(a), mtl::Arg::B(tl)};
    d.grid[0] = (uint32_t) R / 64; d.grid[1] = 3;
    d.tg[0] = 128;
    mtl::require_fit(d, "expert check");
    cx_->run_graph({d});
    for (int i = 0, at = 0; i < 3; at += (n[i++] + 7) / 8 * 8)
        for (int r = 0; r < R; ++r) {
            ref::dequant(type, w.as<uint8_t>() + (size_t) rb * (R * i + r), wf.data(), K);
            for (int c = 0; c < n[i]; ++c) {
                const float* v = xf.data() + (size_t) (at + c) * K;
                double want = 0, mag = 0;
                for (int k = 0; k < K; ++k) { want += (double) wf[(size_t) k] * v[k]; mag += std::fabs((double) wf[(size_t) k] * v[k]); }
                if (!(std::fabs(y.as<float>()[(at + c) * R + r] - want) <= 1e-5 * mag)) { why = "wrong results"; return false; }
            }
        }
    return true;
}

// Where =auto keeps the speeds: a file of its own for each GPU, CPU, number of CPU threads, group size and model (its experts' formats and size).
std::string Window::big_cost_file() {
    BigPrompt& p = *bp_;
    std::string dir;
    if (const char* d = std::getenv("STRATA_METAL_ARCHIVE_DIR"); d && *d) dir = d;
    else if (const char* h = std::getenv("HOME"); h && *h) dir = std::string(h) + "/.cache/strata-metal";
    if (dir.empty()) return "";
    char cpu[128] = {};
    size_t len = sizeof cpu - 1;
    (void) sysctlbyname("machdep.cpu.brand_string", cpu, &len, nullptr, 0);
    uint64_t h = 14695981039346656037ull;
    const auto mix = [&](uint64_t v) { for (int i = 0; i < 8; ++i) { h ^= v >> (8 * i) & 255; h *= 1099511628211ull; } };
    mix((uint64_t) f_.file_bytes);
    for (const auto& L : cm_.layers) { mix((uint64_t) L.f.gu_type); mix((uint64_t) L.f.d_type); mix(L.gs); mix(L.ds); }
    char m[32];
    std::snprintf(m, sizeof m, "%016llx", (unsigned long long) h);
    p.cost_key = "# strata speeds 1 | " + cx_->device_name() + " | " + cpu + " | " + std::to_string(cm_.threads()) + " threads | groups of " + std::to_string(p.MT) + " | model " + m;
    h = 14695981039346656037ull;
    for (unsigned char c : p.cost_key) { h ^= c; h *= 1099511628211ull; }
    std::snprintf(m, sizeof m, "%016llx", (unsigned long long) h);
    return p.cost_file = dir + "/speeds-" + m + ".txt";
}

// key: the first line it must have (empty: any file)
bool Window::big_cost_read(const std::string& file, const std::string& key) {
    std::FILE* in = std::fopen(file.c_str(), "r");
    if (!in) return false;
    std::string text;
    char line[512];
    while (std::fgets(line, sizeof line, in)) text += line;
    std::fclose(in);
    return big_cost_parse(text, key);
}

bool Window::big_cost_parse(const std::string& text, const std::string& key) {
    auto& c = bp_->cost;
    char line[512], k[32];
    double v[5];
    bool ok = key.empty(), cpu = false, gpu = false;
    for (size_t at = 0, z; at < text.size(); at = z + 1) {
        z = std::min(text.find('\n', at), text.size());
        std::snprintf(line, sizeof line, "%s", text.substr(at, z - at).c_str());
        if (line[0] == '#') { ok = ok || std::string(line).substr(0, std::strcspn(line, "\r\n")) == key; continue; }
        if (std::sscanf(line, "%31s %lf %lf %lf %lf %lf", k, &v[0], &v[1], &v[2], &v[3], &v[4]) != 6) continue;
        const std::string w = k;
        if (w == "cpu") { c.cpu[(int) v[0]] = {v[1], v[2], v[3]}; cpu = true; }
        else if (w == "gpu") { c.gpu[(int) v[0]] = {v[1], v[2]}; gpu = true; }
        else if (w == "seg" && v[0] >= 0 && v[0] < 4) c.seg[(int) v[0]] = {v[1], v[2], v[3], v[4]};
        else if (w == "turn") { c.cpu0 = v[0]; c.cpu1 = v[1]; }
        else if (w == "copy") { c.cp0 = v[0]; c.cp1 = v[1]; c.slow = v[2]; }
        else if (w == "rule") { c.eps = v[0]; c.mode = (int) v[1]; }
    }
    return ok && cpu && gpu;
}

// y = X b with b >= 0, robust: rows far off count less.  X by rows, n columns; err: the median error over the median y
static std::vector<double> big_fit(const std::vector<double>& X, const std::vector<double>& y, size_t n, double& err) {
    const size_t m = y.size();
    std::vector<double> s(n, 0.0), w(m, 1.0), b(n, 0.0), r(m);
    for (size_t i = 0; i < m; ++i) for (size_t j = 0; j < n; ++j) s[j] = std::max(s[j], std::fabs(X[i * n + j]));
    std::vector<uint8_t> act(n);
    for (size_t j = 0; j < n; ++j) act[j] = s[j] > 0;
    const auto median = [](std::vector<double> v) { std::nth_element(v.begin(), v.begin() + (ptrdiff_t) (v.size() / 2), v.end()); return v[v.size() / 2]; };
    for (int it = 0; it < 40; ++it) {
        std::vector<size_t> c;
        for (size_t j = 0; j < n; ++j) if (act[j]) c.push_back(j);
        const size_t k = c.size();
        std::vector<double> A(k * (k + 1), 0.0);   // the normal equations, their right side behind each row
        for (size_t i = 0; i < m; ++i)
            for (size_t a = 0; a < k; ++a) {
                const double xa = w[i] * X[i * n + c[a]] / s[c[a]];
                for (size_t d = 0; d < k; ++d) A[a * (k + 1) + d] += xa * X[i * n + c[d]] / s[c[d]];
                A[a * (k + 1) + k] += xa * y[i];
            }
        for (size_t a = 0; a < k; ++a) A[a * (k + 1) + a] += 1e-9 * (double) m;
        for (size_t a = 0; a < k; ++a)   // (positive definite: no pivoting)
            for (size_t d = a + 1; d < k; ++d) {
                const double f = A[d * (k + 1) + a] / A[a * (k + 1) + a];
                for (size_t e = a; e <= k; ++e) A[d * (k + 1) + e] -= f * A[a * (k + 1) + e];
            }
        std::fill(b.begin(), b.end(), 0.0);
        for (size_t a = k; a-- > 0;) {
            double v = A[a * (k + 1) + k];
            for (size_t d = a + 1; d < k; ++d) v -= A[a * (k + 1) + d] * b[c[d]];
            b[c[a]] = v / A[a * (k + 1) + a];
        }
        bool neg = false;
        for (size_t j : c) if (b[j] < 0) { act[j] = 0; neg = true; }
        if (neg) continue;
        for (size_t i = 0; i < m; ++i) {
            double v = 0;
            for (size_t j : c) v += X[i * n + j] / s[j] * b[j];
            r[i] = std::fabs(y[i] - v);
        }
        const double mid = std::max(2 * median(r), 1e-3);
        for (size_t i = 0; i < m; ++i) w[i] = std::min(1.0, mid / std::max(r[i], 1e-9));
    }
    err = median(r) / std::max(1e-9, median(y));
    for (size_t j = 0; j < n; ++j) b[j] = s[j] > 0 ? std::max(0.0, b[j]) / s[j] : 0.0;
    return b;
}

// The speeds from the turns' logs: the CPU's work, the GPU's segments that never waited (an idle Radeon lowers its clock), the copies
bool Window::big_learn(std::string& o, std::string& why) {
    BigPrompt& p = *bp_;
    const auto& S = p.seen;
    std::map<int, size_t> fm;
    for (const auto& t : S) fm.emplace(t.fmt, 0);
    size_t nf = 0;
    for (auto& f : fm) f.second = nf++;
    std::vector<double> X, y;
    double e[3] = {};
    const size_t nc = 2 + 3 * nf;
    for (const auto& t : S) {
        if (t.part) continue;
        const size_t at = X.size();
        X.resize(at + nc, 0.0);
        double* x = X.data() + at;
        x[0] = 1; x[1] = t.T;
        x += 2 + 3 * fm[t.fmt];
        x[0] = t.cexp; x[1] = t.cpicks; x[2] = t.cfew;
        y.push_back(t.cpu_ms);
    }
    const auto c = big_fit(X, y, nc, e[0]);
    X.clear(); y.clear();
    int kinds[3] = {};
    for (size_t i = 0; i + 1 < S.size(); ++i) {
        const auto& t = S[i];
        if (!(t.seg_ms > 0) || t.idle_ms >= 1 || t.kind > 2) continue;
        ++kinds[t.kind];
        const double k = t.T / 1024.0, x[6] = {t.kind == 0 ? k : 0, t.kind == 1 ? k : 0, t.kind == 2 ? k : 0, (double) t.gtiles, S[i + 1].cp_ms, t.kind == 1 ? k * std::min(t.at, 3072) / 1024.0 : 0};
        X.insert(X.end(), x, x + 6);
        y.push_back(t.seg_ms);
    }
    const size_t ng = y.size();
    if (ng < 30 || kinds[0] < 8 || kinds[1] < 4) { why = "the GPU waited in too many steps"; return false; }
    const auto g = big_fit(X, y, 6, e[1]);
    X.clear(); y.clear();
    for (const auto& t : S) if (t.ncp > 0) { X.push_back(1); X.push_back(t.mb); y.push_back(t.cp_ms); }
    if (y.size() < 20) { why = "too few copies"; return false; }
    const auto cp = big_fit(X, y, 2, e[2]);
    std::fprintf(stderr, "strata metal: median error of the speeds: CPU %.1f%%, GPU %.1f%% (%zu steps), copies %.1f%%\n", 100 * e[0], 100 * e[1], ng, 100 * e[2]);
    if (e[0] > 0.1 || e[1] > 0.1 || e[2] > 0.2 || g[3] <= 0 || cp[1] <= 0) { why = "the times vary too much (is something else running?)"; return false; }
    for (const auto& f : fm) if (c[2 + 3 * f.second + 1] <= 0) { why = "no CPU speed for one of the formats"; return false; }
    o = p.cost_key + "\n";
    char b[256];
    const auto put = [&](const char* k, double v0, double v1, double v2, double v3, double v4) { std::snprintf(b, sizeof b, "%s %.6g %.6g %.6g %.6g %.6g\n", k, v0, v1, v2, v3, v4); o += b; };
    put("turn", c[0], c[1], 0, 0, 0);
    for (const auto& f : fm) { const double* x = c.data() + 2 + 3 * f.second; put("cpu", f.first, x[0], x[1], x[2], 0); }
    put("seg", 0, 0, g[0] / 1024, 0, 3072);
    put("seg", 1, 0, g[1] / 1024, g[5] / 1024, 3072);
    put("seg", 2, 0, (kinds[2] > 0 ? g[2] : 3 * g[0]) / 1024, 0, 3072);   // (behind layer 0: the PLE too, about three times the usual)
    put("seg", 3, 0, g[0] / 1024, 0, 0);
    for (const auto& f : fm) put("gpu", f.first, g[3], 0, 0, 0);
    put("copy", cp[0], cp[1], g[4], 0, 0);
    put("rule", 0.02, 1, 0, 0, 0);
    return true;
}

// a file of its own, then renamed: another start never reads half of it
static bool big_keep(const std::string& file, const std::string& text) {
    const std::string tmp = file + "." + std::to_string(getpid());
    std::error_code ec;
    std::filesystem::create_directories(std::filesystem::path(file).parent_path(), ec);
    std::FILE* f = std::fopen(tmp.c_str(), "w");
    bool ok = f && std::fwrite(text.data(), 1, text.size(), f) == text.size();
    if (f) ok = std::fclose(f) == 0 && ok;
    ok = ok && std::rename(tmp.c_str(), file.c_str()) == 0;
    if (!ok) std::remove(tmp.c_str());
    return ok;
}

// STRATA_METAL_PROMPT_COSTS=auto at the first start on this machine: a made-up prompt with a random share of the experts a turn, whose times
// give the speeds.  Then everything is as before it: the running state, the experts in the slots and their counts.
bool Window::big_measure(std::string& err) {
    if (!bp_ || bp_->cost.on || bp_->cost_file.empty()) return true;
    BigPrompt& p = *bp_;
    const int MT = p.MT;
    std::string why;
    if (!p.xs || xs_n_ == 0 || p.xup == 0) why = "no experts on the GPU";
    else if (max_cells_ < 2 * MT + 8) why = "the context is too short";
    if (!why.empty()) { std::fprintf(stderr, "strata metal: this Mac's speeds are not measured: %s\n", why.c_str()); return true; }
    std::fprintf(stderr, "strata metal: measuring this Mac's speeds for prompts, once ...\n");
    const double t0 = now_ms(), pg = pg_ms_;
    const int64_t pt = pg_tok_;
    strata::core::SessionState& ss = *ss_;
    const int32_t prev[2] = {ss.ple_prev[0], ss.ple_prev[1]};
    const ExpertSlots keep = xs_;
    const int cal = p.cal;
    const bool log = p.log;
    p.log = true;
    std::vector<int32_t> tok((size_t) (2 * MT));
    uint32_t z = 2463534242u;
    bool ok = true;
    xs_lend(false);
    // The first round only wakes everything up.  Then, from an empty context and from a longer one, the CPU's speed and the copies'; and the GPU's,
    // beside a CPU with little to do, less still if the GPU waited for it.
    const int64_t far = std::min<int64_t>(2 * MT, (max_cells_ - 2 * MT - 8) / 64 * 64);
    const struct { int64_t at; int cal; float most; } rounds[] = {{0, 1, -1}, {0, 7, -1}, {far, 3, -1}, {0, 5, 1}, {far, 9, 1}, {0, 5, 0}, {far, 9, 0}};
    int clean = 0;
    for (size_t i = 0; i < std::size(rounds) && ok; ++i) {
        if (i == 5 && clean >= 80) break;
        for (auto& t : tok) { z ^= z << 13; z ^= z >> 17; z ^= z << 5; t = (int32_t) (z % (uint32_t) std::min<int64_t>(n_vocab_, 100000)); }
        p.cal = rounds[i].cal;
        p.cpu_most = rounds[i].most;
        ok = big_chunk(tok.data(), MT, MT, rounds[i].at, err);
        if (i == 0) continue;
        p.seen.insert(p.seen.end(), p.tlog.begin(), p.tlog.end());
        for (const auto& t : p.tlog) clean += t.part && t.seg_ms > 0 && t.idle_ms < 1;
    }
    p.cpu_most = -1;
    big_read_end();
    p.cal = cal; p.log = log;
    pg_ms_ = pg; pg_tok_ = pt;
    if (!ok) return false;
    // back to the start
    reset();
    ss.ple_prev[0] = prev[0]; ss.ple_prev[1] = prev[1];
    if (xs_job_.valid()) xs_job_.get();
    cx_->copy_wait();
    xs_ = keep;
    std::vector<ExpertSlots::Swap> v;
    for (int s = 0; s < xs_n_; ++s) if (xs_.pair_of[(size_t) s] >= 0) v.push_back({xs_.pair_of[(size_t) s], s});
    for (size_t i = 0; i < v.size(); i += 32) xs_copy({v.begin() + (ptrdiff_t) i, v.begin() + (ptrdiff_t) std::min(v.size(), i + 32)}, false);
    cx_->copy_wait();
    xs_smap();
    std::fill(p.score.begin(), p.score.end(), 0.0f);
    p.roll = 0;
    for (auto& g : p.g) g.uses.clear();
    p.tlog.clear();
    std::string text;
    if (big_learn(text, why) && big_cost_parse(text, p.cost_key)) {
        p.cost.on = true;
        if (const char* m = std::getenv("STRATA_METAL_PROMPT_MODE")) std::sscanf(m, "%d,%lf", &p.cost.mode, &p.cost.eps);
        if (big_keep(p.cost_file, text)) std::fprintf(stderr, "strata metal: measured in %.1f s, kept in %s (delete it to measure again)\n", (now_ms() - t0) / 1e3, p.cost_file.c_str());
        else std::fprintf(stderr, "strata metal: measured in %.1f s, but %s cannot be written: the next start measures again\n", (now_ms() - t0) / 1e3, p.cost_file.c_str());
    } else {
        p.cost = {};
        std::fprintf(stderr, "strata metal: this Mac's speeds were not kept: %s; the prompt's usual limits are used, the next start tries again\n", why.c_str());
    }
    p.seen.clear();
    p.seen.shrink_to_fit();
    return true;
}

// The cost rule: the experts (of `order`, busiest first) the GPU does.  k = the missing ones copied, m = the held ones, each the busiest: the pair with
// the shortest turn, by this machine's speeds.  Nothing here depends on how large the VRAM is, only on what it holds.
std::vector<uint8_t> Window::big_cost(int l, int gi, const std::vector<int>& n, const std::vector<int>& order, int room) {
    BigPrompt& p = *bp_;
    const auto& L = cm_.layers[(size_t) l];
    const auto& c = p.cost;
    const int fmt = L.f.gu_type * 100 + L.f.d_type, T = p.g[gi].T;
    const auto cf = c.cpu.count(fmt) ? c.cpu.at(fmt) : c.cpu.begin()->second;
    const auto gf = c.gpu.count(fmt) ? c.gpu.at(fmt) : c.gpu.begin()->second;
    const double mb = (2.0 * L.gs + L.ds) / 1e6;
    const auto cpu_of = [&](int e) { const int x = n[(size_t) e]; return cf[0] + (cf[1] + (x <= 12 ? cf[2] : 0.0)) * x; };
    const auto gpu_of = [&](int e) { const int x = n[(size_t) e]; return gf[0] * ((x + 31) / 32) + gf[1] * x; };
    std::vector<int> in, out;   // held, missing
    double all = c.cpu0 + c.cpu1 * T;
    for (int e : order) { all += cpu_of(e); (xs_.slot_of[(size_t) l * nexp_ + e] >= 0 ? in : out).push_back(e); }
    if ((int) out.size() > p.xup) out.resize((size_t) p.xup);
    // what the CPU is rid of, what the GPU gets and the rows it takes, for the first i of a list
    struct Sum { double cpu = 0, gpu = 0; int rows = 0; };
    const auto sums = [&](const std::vector<int>& v) {
        std::vector<Sum> s(v.size() + 1);
        for (size_t i = 0; i < v.size(); ++i) s[i + 1] = {s[i].cpu + cpu_of(v[i]), s[i].gpu + gpu_of(v[i]), s[i].rows + (n[(size_t) v[i]] + 7) / 8 * 8};
        return s;
    };
    const auto a = sums(in), b = sums(out);
    const auto& sg = c.seg[l == G_NL - 1 ? 3 : l == 0 ? 2 : (l + 1) % G_QI == G_QI - 1 ? 1 : 0];
    const double at = std::min((double) (p.start + (gi ? p.g[0].T : 0) + T), sg[3]);   // cells the attention reaches
    const double base = sg[0] + (sg[1] + sg[2] * at / 1024) * T, beside = p.ran[1 - gi];   // beside: the segment that runs during this turn
    double best = 1e30, w[3] = {};
    size_t bm = 0, bk = 0;
    for (size_t k = 0; k < b.size(); ++k)
        for (size_t m = 0; m < a.size(); ++m) {
            if (a[m].rows + b[k].rows > room) break;
            const double cpu = all - a[m].cpu - b[k].cpu, gpu = base + a[m].gpu + b[k].gpu, cp = k ? c.cp0 + c.cp1 * mb * (double) k : 0.0;
            double t;
            if (c.mode == 0) t = std::max({cpu, gpu + c.slow * cp, cp});                                           // the turn and its own segment alike
            else t = std::max({cpu, cp, beside + c.slow * cp}) + std::max(gpu, p.cpu_avg > 0 ? p.cpu_avg : cpu);        // this turn, and the next one beside the segment
            t += c.eps * (cpu + gpu + cp);
            if (t < best) { best = t; bm = m; bk = k; w[0] = cpu; w[1] = gpu; w[2] = cp; }
        }
    std::vector<uint8_t> r((size_t) nexp_, 0);
    for (size_t i = 0; i < bm; ++i) r[(size_t) in[i]] = 1;
    for (size_t i = 0; i < bk; ++i) r[(size_t) out[i]] = 1;
    p.ran[gi] = w[1];
    const double x = std::max(w[0], w[2]);
    p.cpu_avg = p.cpu_avg > 0 ? 0.8 * p.cpu_avg + 0.2 * x : x;
    std::copy(w, w + 3, p.want);
    return r;
}

// which picks of a layer the GPU does: the lists for its kernels, the copies (p.cp), and the CPU's picks (p.left)
void Window::big_split(int l, int gi) {
    BigPrompt& p = *bp_;
    BigPrompt::Group& g = p.g[gi];
    const int32_t* ids = g.ci.as<int32_t>();
    const int np = g.T * TOPK;
    std::vector<int> n((size_t) nexp_, 0), order;
    for (int i = 0; i < np; ++i) ++n[(size_t) ids[i]];
    float* sc = p.score.data() + (size_t) l * nexp_;
    for (int e = 0; e < nexp_; ++e) { sc[e] += (float) n[(size_t) e]; if (n[(size_t) e]) order.push_back(e); }
    std::sort(order.begin(), order.end(), [&](int a, int b) { return n[(size_t) a] > n[(size_t) b] || (n[(size_t) a] == n[(size_t) b] && a < b); });
    const auto& L = cm_.layers[(size_t) l];
    p.cp.clear();
    g.uses.assign((size_t) xs_n_, 0);
    std::vector<uint8_t> busy = p.ng == 2 ? p.g[1 - gi].uses : std::vector<uint8_t>();   // read by the segment that runs now
    busy.resize((size_t) xs_n_, 0);
    const size_t G16 = L.gs / 16, S = (size_t) xs_n_;
    std::vector<int> mine;   // the GPU's experts
    std::vector<int> cold;   // the slots, least used first
    // The GPU's share: picks a token at most, so that the CPU's turn takes about as long as the segment beside it (measured at 1024 tokens a group,
    // where 3.6 to 5.6 for the turns next to an attention layer made no difference).  Fixed, not timed: one prompt always gives one result.
    // More where the CPU's kernels are slower for the layer's formats (sweep at 6144 tokens, a file of IQ4_XS, Q4_K, Q5_K and Q6_K experts).
    float share = L.f.gu_type == ref::IQ4_XS ? 5.6f : L.f.gu_type == ref::Q4_K ? 4.6f : 5.2f;
    const int cal = p.cal;
    if (cal > 0) share = cal > 100 ? 3.0f + 3.0f * (float) (((uint32_t) (l * 2 + gi + 1) * 2654435761u * (uint32_t) cal) >> 16) / 65536.0f : 0.25f + 5.5f * (float) (((uint32_t) (l * 2 + gi + 1) * 2654435761u * (uint32_t) cal) >> 16) / 65536.0f;
    int room = p.cost.on && !cal ? p.xcap : std::min(p.xcap, (int) (share * (float) g.T)), ncp = 0;
    size_t nc = 0;
    const size_t R = std::max<size_t>(1, std::min(S, (size_t) p.xup * 2));
    std::vector<int> row((size_t) nexp_, -1);
    std::vector<uint8_t> pick;
    if (p.cost.on && !cal) pick = big_cost(l, gi, n, order, room);
    for (int e : order) {
        const int c = n[(size_t) e], c8 = (c + 7) / 8 * 8, pr = l * nexp_ + e;   // (an expert's picks take rows in groups of 8)
        if (c8 > room) continue;
        if (xs_.slot_of[(size_t) pr] >= 0) { if (!pick.empty() ? pick[(size_t) e] != 0 : c >= p.xmin) { mine.push_back(e); room -= c8; } continue; }
        if (ncp >= p.xup || (!pick.empty() ? !pick[(size_t) e] : c < p.xumin)) continue;
        const auto use = [&](int s) { const int q = xs_.pair_of[(size_t) s]; return q < 0 ? -1.0f : p.score[(size_t) q]; };
        // the slot of the main area used least, if this expert is used more; else the next one of the last few slots, which are taken in turn (for
        // this group and the one beside it), so that a long context's few slots do not end the copies once busy experts fill them
        if (cold.empty() && S > R) {
            cold.resize(S - R);
            for (size_t s = 0; s < S - R; ++s) cold[s] = (int) s;
            cold.erase(std::remove_if(cold.begin(), cold.end(), [&](int s) { return busy[(size_t) s] != 0 || xs_.cap[(size_t) s] < xs_.size[(size_t) l * nexp_]; }), cold.end());
            const size_t k = std::min(cold.size(), (size_t) p.xup);
            std::partial_sort(cold.begin(), cold.begin() + (ptrdiff_t) k, cold.end(), [&](int a, int b) { const float x = use(a), y = use(b); return x < y || (x == y && a < b); });
        }
        int s;
        if (nc < cold.size() && use(cold[nc]) < sc[e]) s = cold[nc++];
        else {
            size_t t = 0;
            while (t < R && busy[S - R + p.roll % R]) { ++p.roll; ++t; }
            if (t == R) continue;
            s = (int) (S - R + p.roll % R);
            ++p.roll;
        }
        busy[(size_t) s] = 1;
        const int old = xs_.pair_of[(size_t) s];
        if (old >= 0) xs_.slot_of[(size_t) old] = -1;
        xs_.place(pr, s);
        for (int k = 0; k < 3; ++k) {
            const mtl::Buffer& w = p.xw[(size_t) (3 * l + k)];
            p.cp.push_back({&w, (size_t) ((k == 0 ? L.gate : k == 1 ? L.up : L.down) - (const uint8_t*) w.ptr) + (size_t) e * (k == 2 ? L.ds : L.gs), xs_off(s) + (size_t) k * L.gs, k == 2 ? L.ds : L.gs});
        }
        ++ncp;
        mine.push_back(e);
        room -= c8;
    }
    // (a slot taken over above may have been one of this layer's: its picks go back to the CPU)
    mine.erase(std::remove_if(mine.begin(), mine.end(), [&](int e) { return xs_.slot_of[(size_t) l * nexp_ + e] < 0; }), mine.end());
    struct Tile { uint32_t off[3], first, n; }* t = g.xt.as<Tile>();
    uint32_t nt = 0, at = 0;
    int64_t did = 0;
    int32_t *map = g.xmap.as<int32_t>(), *tok = g.xtok.as<int32_t>();
    for (int e : mine) {
        const size_t s = (size_t) xs_.slot_of[(size_t) l * nexp_ + e], o16 = xs_off((int) s) / 16;
        row[(size_t) e] = (int) at;
        g.uses[s] = 1;
        for (int c = 0; c < n[(size_t) e]; c += 32)
            t[nt++] = {{(uint32_t) o16, (uint32_t) (o16 + G16), (uint32_t) (o16 + 2 * G16)}, at + (uint32_t) c, (uint32_t) std::min(32, n[(size_t) e] - c)};
        did += n[(size_t) e];
        at += (uint32_t) n[(size_t) e];
        while (at % 8) tok[at++] = 0;
    }
    for (int i = 0; i < np; ++i) {
        const int e = ids[i], r = row[(size_t) e];
        map[i] = r < 0 ? -1 : r;
        p.left[(size_t) i] = r < 0 ? e : -1;
        if (r >= 0) { tok[r] = i / TOPK; ++row[(size_t) e]; }
    }
    if (p.cpu_most >= 0) {   // measuring the GPU: a CPU that is done early, however slow it is
        int most = (int) (p.cpu_most * (float) g.T);
        std::vector<uint8_t> does((size_t) nexp_, 0);
        for (int e : order) if (row[(size_t) e] < 0 && n[(size_t) e] <= most) { does[(size_t) e] = 1; most -= n[(size_t) e]; }
        for (int i = 0; i < np; ++i) if (p.left[(size_t) i] >= 0 && !does[(size_t) p.left[(size_t) i]]) p.left[(size_t) i] = -1;
    }
    // grids: (none), gate and up, h, down; h's blocks; the grid of the input's columns and their blocks
    const uint32_t nh = at * (uint32_t) (NFF / 32), nx = at * (uint32_t) (N / 32);
    const uint32_t gr[17] = {0, 0, 0, (uint32_t) NFF / 64, nt, 2, (nh + 255) / 256, 1, 1, (uint32_t) N / 64, nt, 1, nh, (nx + 255) / 256, 1, 1, nx};
    std::memcpy(g.xg.ptr, gr, sizeof gr);
    p.xpicks += did; p.xall += np; p.xcopied += ncp;
    if (p.log) {
        BigPrompt::TurnLog t{};
        t.part = p.cpu_most >= 0;
        t.at = p.start + (gi ? p.g[0].T : 0) + g.T; t.l = l; t.T = g.T; t.fmt = L.f.gu_type * 100 + L.f.d_type; t.ncp = ncp; t.gexp = (int) mine.size(); t.gpicks = (int) did; t.gtiles = (int) nt;
        t.mb = ncp * (2.0 * L.gs + L.ds) / 1e6;
        for (int e : order) {
            t.held += xs_.slot_of[(size_t) l * nexp_ + e] >= 0;
            if (row[(size_t) e] >= 0) continue;
            ++t.cexp; t.cpicks += n[(size_t) e];
            if (n[(size_t) e] <= 12) t.cfew += n[(size_t) e];
        }
        t.want_cpu = p.want[0]; t.want_gpu = p.want[1]; t.want_cp = p.want[2];
        p.tlog.push_back(t);
    }
}

// STRATA_METAL_EXPERT_CHECK=1 with STRATA_METAL_PROMPT_OPPROF=1: some of the GPU's picks of turn s, and the same ones by the CPU's kernels,
// against the plain float computation
void Window::big_check(int s) {
    BigPrompt& p = *bp_;
    static double worst[2], sum[2];
    static int64_t cnt = 0;
    const int l = (*p.layers)[(size_t) s];
    BigPrompt::Group& g = p.g[s % p.ng];
    const auto& L = cm_.layers[(size_t) l];
    cx_->pull({{&p.big, 0, p.big.bytes}});
    const int32_t *map = g.xmap.as<int32_t>(), *ids = g.ci.as<int32_t>();
    std::vector<float> G((size_t) N * NFF), U((size_t) N * NFF), D((size_t) N * NFF), h((size_t) NFF), o((size_t) N), c((size_t) N);
    std::vector<uint16_t> ch((size_t) N);
    const size_t rg = L.f.gu_row, rd = L.f.d_row;
    int seen = 0;
    for (int i = (s * 37) % 64; i < g.T * TOPK && seen < 6; i += 101) {
        if (map[i] < 0) continue;
        ++seen;
        const size_t e = (size_t) ids[i];
        const uint16_t* xh = g.cx.as<uint16_t>() + (size_t) (i / TOPK) * N;
        std::vector<float> x((size_t) N);
        for (int k = 0; k < N; ++k) x[(size_t) k] = ref::f16_to_f32(xh[k]);
        for (int r = 0; r < NFF; ++r) { ref::dequant(L.f.gu_type, L.gate + e * L.gs + r * rg, G.data() + (size_t) r * N, N); ref::dequant(L.f.gu_type, L.up + e * L.gs + r * rg, U.data() + (size_t) r * N, N); }
        for (int r = 0; r < N; ++r) ref::dequant(L.f.d_type, L.down + e * L.ds + r * rd, D.data() + (size_t) r * NFF, NFF);
        for (int r = 0; r < NFF; ++r) { double a = 0, b = 0; for (int k = 0; k < N; ++k) { a += (double) G[(size_t) r * N + k] * x[k]; b += (double) U[(size_t) r * N + k] * x[k]; } h[(size_t) r] = (float) (a / (1 + std::exp(-a)) * b); }
        for (int r = 0; r < N; ++r) { double a = 0; for (int k = 0; k < NFF; ++k) a += (double) D[(size_t) r * NFF + k] * h[(size_t) k]; o[(size_t) r] = (float) a; }
        const int32_t one = (int32_t) e, none[16] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
        int32_t id1[16]; float w1[16] = {1.0f};
        std::memcpy(id1, none, sizeof id1); id1[0] = one;
        p.cpu.begin({L.gate, L.up, L.down, &L.f}, 1, xh, id1, w1, ch.data(), 1);
        p.cpu.work(0);
        for (int k = 0; k < N; ++k) c[(size_t) k] = ref::f16_to_f32(ch[(size_t) k]);
        const float* y = p.big.as<float>() + (size_t) map[i] * N;
        double q = 0, d0 = 0, d1 = 0;
        for (int k = 0; k < N; ++k) { q += (double) o[(size_t) k] * o[(size_t) k]; d0 += std::pow((double) y[k] - o[(size_t) k], 2); d1 += std::pow((double) c[(size_t) k] - o[(size_t) k], 2); }
        const double r0 = std::sqrt(d0 / q), r1 = std::sqrt(d1 / q);
        worst[0] = std::max(worst[0], r0); worst[1] = std::max(worst[1], r1); sum[0] += r0; sum[1] += r1; ++cnt;
        if (std::getenv("STRATA_METAL_EXPERT_CHECK")[0] == '2') std::fprintf(stderr, "  layer %d pick %d expert %zu: GPU %.4f CPU %.4f slot %d of %d row %d\n", l, i, e, r0, r1, xs_.slot_of[(size_t) l * nexp_ + e], xs_n_, map[i]);
    }
    if (l == G_NL - 1) std::fprintf(stderr, "strata metal prompt: %lld picks against plain floats, relative error: GPU mean %.4f worst %.4f, CPU mean %.4f worst %.4f\n", (long long) cnt, sum[0] / cnt, worst[0], sum[1] / cnt, worst[1]);
}

void Window::big_turn(int s) {
    BigPrompt& p = *bp_;
    const double t0 = now_ms();
    const int l = (*p.layers)[(size_t) s];
    BigPrompt::Group& g = p.g[s % p.ng];
    const auto& L = cm_.layers[(size_t) l];
    if (p.xs) big_split(l, s % p.ng);
    else p.cp.clear();
    const double tb = now_ms();
    cx_->copy_ms = 0;
    cx_->copy_commit(XS_, p.cp);
    p.cpu.begin({L.gate, L.up, L.down, &L.f}, g.T, g.cx.as<uint16_t>(), p.xs ? p.left.data() : g.ci.as<int32_t>(), g.cw.as<float>(), g.cy.as<uint16_t>(), cm_.threads());
    cm_.parallel([&](int id) {
        p.cpu.work(id);
    });
    if (xs_n_ > 0) {   // the counts behind the GPU's expert slots, faded token by token as the windows do
        const int from = std::max(0, g.T - 512), later = p.ng == 2 && s % 2 == 0 ? p.g[1].T : 0;
        float f = std::pow(xs_.fade, (float) (g.T - from + later));
        for (int t = from; t < g.T; ++t, f /= xs_.fade)
            for (int k = 0; k < TOPK; ++k) xs_.use(l * nexp_ + g.ci.as<int32_t>()[t * TOPK + k], f);
    }
    const double tw = now_ms();
    cx_->copy_wait();
    p.cp_ms += now_ms() - tw;
    if (!p.tlog.empty()) { auto& t = p.tlog.back(); t.split_ms = tb - t0; t.cpu_ms = tw - tb; t.wait_ms = now_ms() - tw; t.cp_ms = cx_->copy_ms; }
    p.cpu_ms += tw - t0;
    if (l == 0 && ple_on_) {   // the group's next step needs its rows
        const double t1 = now_ms();
        p.now.got[s % p.ng].wait();
        p.rows_ms += now_ms() - t1;
        if (s % p.ng == p.ng - 1 && p.nT[0] > 0) {
            std::vector<uint32_t> rows;
            big_rows_of(p.ntok.data() + 2, p.nT[0] + p.nT[1], p.ntok[0], p.ntok[1], rows);
            big_read(true, std::move(rows), p.nT[0], p.nT[1]);
        }
    }
}

// The table rows of n tokens that follow the tokens a, b.
void Window::big_rows_of(const int32_t* tokens, int n, int32_t a, int32_t b, std::vector<uint32_t>& rows) {
    int32_t prev[2] = {a, b};
    rows.resize((size_t) n * strata::kernels::PLE_N_HEADS);
    for (int t = 0; t < n; ++t) {
        strata::kernels::ngram_rows(&tokens[t], prev, 1, ss_->ple.consts, rows.data() + (size_t) t * strata::kernels::PLE_N_HEADS);
        prev[0] = prev[1];
        prev[1] = tokens[t];
    }
}

// Start reading a chunk's rows, the first group's first: this chunk's, or the next one's.
void Window::big_read(bool next, std::vector<uint32_t>&& rows, int T0, int T1) {
    BigPrompt& p = *bp_;
    BigPrompt::Ahead& a = next ? p.nxt : p.now;
    a.rows = std::move(rows);
    a.T[0] = T0;
    a.T[1] = T1;
    a.got[0] = a.got[1] = {};
    strata::kernels::PleTable* tab = ss_->ple.table;
    for (int i = 0; i < (T1 > 0 ? 2 : 1); ++i) {
        const uint32_t* r = a.rows.data() + (size_t) (i * T0) * strata::kernels::PLE_N_HEADS;
        float* to = (next ? p.g[i].emb1 : p.g[i].emb).as<float>();
        const size_t n = (size_t) a.T[i];
        std::shared_future<std::string> before = i ? a.got[0] : std::shared_future<std::string>();
        a.got[i] = std::async(std::launch::async, [tab, r, to, n, before] {
            if (before.valid()) before.wait();
            std::string e;
            if (!tab->gather_batch(r, n, to, e) && e.empty()) e = "metal prompt: the PLE rows could not be read";
            return e;
        }).share();
    }
}

// The chunk after the one big_chunk() is about to run (T0 = 0: none), from the two tokens before it on: its rows are read once that one's are in.
void Window::big_next(const int32_t* tokens, int T0, int T1) {
    BigPrompt& p = *bp_;
    p.nT[0] = T0;
    p.nT[1] = T1;
    p.ntok.assign(tokens, tokens + (T0 > 0 ? 2 + T0 + T1 : 0));
}

void Window::big_read_end() {
    if (!bp_) return;
    bp_->now.wait();
    bp_->nxt.wait();
    bp_->nxt.got[0] = bp_->nxt.got[1] = {};
    bp_->nT[0] = 0;
}

// T0 tokens, and T1 (0 = none) after them as a second group, one step behind the first: layer by layer the GPU takes them in turn, and the
// CPU does the experts of the one the GPU has just left.  A layer's state (GDN, conv, K/V) goes from the first to the second on the GPU.
bool Window::big_chunk(const int32_t* tokens, int T0, int T1, int64_t start, std::string& err) {
    BigPrompt& p = *bp_;
    using strata::kernels::NG_HIST;
    if (T0 < 1 || T0 > p.MT || T1 > p.MT || (T1 > 0 && T1 < NG_HIST)) { err = "metal prompt: group size out of range"; return false; }
    if (start + T0 + T1 + 1 >= max_cells_) { err = "metal prompt: the group runs past the context"; return false; }
    resident_purge();
    if (pend_fold_ > 0) {   // the last decode window's commit, still pending
        std::vector<mtl::Dispatch> fd;
        nb_ = false;
        fold(fd, pend_fold_, 1 - hp_);
        cx_->run_graph(fd);
        pend_fold_ = 0;
    }
    const double t0 = now_ms();
    const int all = T0 + std::max(0, T1);
    p.ng = T1 > 0 ? 2 : 1;
    if (xs_n_ == 0) p.xs = false;   // (the slots are made after the prompt's buffers)
    p.g[0].T = T0;
    p.g[1].T = T1;
    {   // the embeddings into every stream
        const gguf::Tensor& te = this->T("token_embd.weight");
        const size_t rb = ref::row_bytes(te.type, N);
        mrope_sync(start, all);
        std::atomic<int> nx{0};
        cm_.parallel([&](int) {
            for (int i; (i = nx++) < all;) {
                float* r = i < T0 ? p.g[0].R.as<float>() + (size_t) i * HC * N : p.g[1].R.as<float>() + (size_t) (i - T0) * HC * N;
                if (const float* img = img_row(start + i)) std::memcpy(r, img, (size_t) N * 4);
                else ref::dequant(te.type, (const uint8_t*) W_.ptr + te.offset + (size_t) tokens[i] * rb, r, N);
                for (int c = 1; c < HC; ++c) std::memcpy(r + (size_t) c * N, r, (size_t) N * 4);
            }
        });
        for (int i = 0; i < p.ng; ++i) cx_->wrote(p.g[i].R, 0, 4 * (size_t) p.g[i].T * HC * N);
    }
    strata::core::SessionState& ss = *ss_;
    static const bool opprof = std::getenv("STRATA_METAL_PROMPT_OPPROF") != nullptr;
    p.rows_ms = 0;
    if (ple_on_) {
        std::vector<uint32_t> rows;
        big_rows_of(tokens, all, ss.ple_prev[0], ss.ple_prev[1], rows);
        p.now.wait();
        std::swap(p.now, p.nxt);
        for (auto& g : p.g) std::swap(g.emb, g.emb1);
        if (!(p.now.got[0].valid() && p.now.T[0] == T0 && p.now.T[1] == std::max(0, T1) && p.now.rows == rows)) {   // not read ahead
            p.now.wait();
            big_read(false, std::move(rows), T0, std::max(0, T1));
        }
        if (opprof) for (int i = 0; i < p.ng; ++i) p.now.got[i].wait();
    }
    const double t1 = now_ms();
    const bool beside = p.ng == 2 && !opprof;   // the hand-over by copies beside the kernels, else the kernels read and write RAM
    struct Seq { std::vector<mtl::Dispatch> ds; std::vector<int> cuts, waits; std::vector<std::string> name; } seq[2];
    nb_ = false;
    for (int gi_ = 0; gi_ < p.ng; ++gi_) {
    BigPrompt::Group& G = p.g[gi_];
    const int T = G.T, hp = gi_ == 0 ? hp_ : 1 - hp_;   // the conv history this group reads (it writes the other one)
    const int64_t pos0 = start + (gi_ == 0 ? 0 : T0);
    const bool last = gi_ + 1 == p.ng;
    std::vector<mtl::Dispatch>& ds = seq[gi_].ds;
    std::vector<int>&cuts = seq[gi_].cuts, &waits = seq[gi_].waits;
    std::vector<std::string>& name = seq[gi_].name;
    auto TN = [this](const std::string& n) -> const gguf::Tensor& { return this->T(n); };
    const mtl::Buffer* qx = nullptr;   // whose rows p.xq holds: until the next step that is not a matrix
    int qk = 0;
    auto D = [&](const mtl::Pipeline* pp, const std::string& what, std::vector<mtl::Arg> a, uint32_t gx, uint32_t gy, uint32_t tg, uint32_t gz = 1) {
        mtl::Dispatch d;
        d.p = pp;
        d.args = std::move(a);
        d.grid[0] = gx; d.grid[1] = gy; d.grid[2] = gz;
        d.tg[0] = tg;
        push(ds, d);
        name.push_back(what);
        qx = nullptr;
    };
    using A = mtl::Arg;
    auto PP = [&](const std::string& fn) { return P(p.lib, fn, {}, "pb:" + fn); };
    const auto n256 = [](size_t n) { return (uint32_t) ((n + 255) / 256); };
    // y[c * rows + r] = w_r . x_c for the tokens c: a weight matrix of the file, or its Q8_0 copy.  part: a free buffer for the slices of a
    // matrix with few rows
    auto mul = [&](const std::string& what, const gguf::Tensor& t, const mtl::Buffer& x, const mtl::Buffer& y, const mtl::Buffer& part) {
        struct { int K, rows, cols, row_bytes, ldy; } a{(int) t.shape[0], t.shape.size() > 1 ? (int) t.shape[1] : 1, T, 0, 0};
        const auto q = q8off_.find(t.name);
        const int ty = q != q8off_.end() ? (int) ref::Q8_0 : (int) t.type;
        a.row_bytes = (int) ref::row_bytes(ty, a.K);
        a.ldy = a.rows;
        const bool dot = p.dp4a && packed_.count(t.name) && a.K % 128 == 0;
        if (dot && (qx != &x || qk != a.K)) {
            const uint32_t n[2] = {(uint32_t) ((size_t) T * a.K / 32), (uint32_t) a.K / 32};
            D(PP("pb_q8"), "to 8 bits", {A::B(x), A::B(p.xq), A::B(p.xqs), A::V(n)}, n256(n[0]), 1, 256);
        }
        const bool few = !dot && q == q8off_.end() && (ty == ref::F32 || ty == ref::BF16) && a.K % 32 == 0;   // (float matrices: all have few rows)
        const uint32_t rg = few ? (uint32_t) std::clamp((a.rows + 7) / 8, 1, 4) * 8 : 64;   // rows a threadgroup
        const uint32_t gx = dot ? (uint32_t) (T + 31) / 32 : ((uint32_t) a.rows + rg - 1) / rg, gy = dot ? (uint32_t) (a.rows + 63) / 64 : (uint32_t) (T + 63) / 64;
        uint32_t sl = 1;
        while (gx * gy * sl < 192 && a.K / (int) sl > 256 && (int) (2 * sl) * a.rows <= HC * N) sl *= 2;
        const mtl::Arg wa = q != q8off_.end() ? A::B(Q8_, q->second) : A::B(W_, t.offset);
        if (dot) {
            const int step = sl > 1 ? T : 512;   // tokens a dispatch: more are up to 1.4x slower
            for (int c = 0; c < T; c += step) {
                const int nc = std::min(step, T - c);
                const struct { int K, rows, cols, row_bytes, ldy; uint32_t zero; } da{a.K, a.rows, nc, a.row_bytes, a.ldy, 0};
                D(&p.dot, what, {wa, A::B(p.xq, (size_t) c * a.K), A::B(sl > 1 ? part : y, 4 * (size_t) c * a.ldy), A::V(da), A::B(p.xqs, (size_t) c * a.K / 8)}, (uint32_t) (nc + 31) / 32, gy, 128, sl);
            }
        } else if (few) D(PP("mls_" + std::to_string(ty)), what, {wa, A::B(x), A::B(sl > 1 ? part : y), A::V(a)}, gx, gy, rg * 4, sl);
        else D(PP(packed_.count(t.name) ? "ml_q8p" : "ml_" + std::to_string(ty)), what, {wa, A::B(x), A::B(sl > 1 ? part : y), A::V(a)},
          gx, gy, 64, sl);
        if (sl > 1) {
            const uint32_t sa[2] = {(uint32_t) (a.rows * T), sl};
            D(PP("ml_sum"), what, {A::B(part), A::B(y), A::V(sa)}, n256(sa[0]), 1, 256);
        }
        qx = dot && &y != &x && (sl == 1 || &part != &x) ? &x : nullptr;
        qk = a.K;
    };
    const uint32_t uT = (uint32_t) T;
    int ci = 0;
    auto gnorm = [&](const gguf::Tensor& tn, bool apply) {
        GrArgs a{N, HC, LR, uT, apply ? 1u : 0u, eps_};
        D(P(lib_, "gr_norm", {}, "gr_norm"), "hc norm", {A::B(G.R), A::B(p.bo), A::B(G.inj[ci]), A::B(W_, tn.offset), A::B(p.xn), A::V(a)}, HC, uT, 256);
    };
    auto hc_read = [&](const std::string& pre, bool apply) {
        const bool fused = p.dp4a && packed_.count(pre + "_down.weight") && packed_.count(pre + "_inject.weight") && N == 2048 && HC == 4;
        if (fused) {
            const uint32_t na[4] = {uT, N, HC, apply ? 1u : 0u};
            D(PP("pb_hc_norm"), "hc norm", {A::B(G.R), A::B(p.bo), A::B(G.inj[ci]), A::B(W_, TN(pre + "_norm.weight").offset), A::B(p.xn), A::V(na), A::V(eps_), A::B(p.xq), A::B(p.xqs)}, HC, uT, 64);
            qx = &p.xn;   // in 8 bits already
            qk = HC * N;
        } else gnorm(TN(pre + "_norm.weight"), apply);
        mul("hc down", TN(pre + "_down.weight"), p.xn, p.lo, p.big);
        mul("hc inject", TN(pre + "_inject.weight"), p.xn, G.inj[1 - ci], p.big);
        const uint32_t sa[2] = {uT * LR, HC};
        D(PP("pb_silu"), "hc other", {A::B(p.lo), A::V(sa)}, n256((size_t) T * LR), 1, 256);
        mul("hc up", TN(pre + "_up.weight"), p.lo, p.big, p.xn);
        const uint32_t ua[4] = {uT, N, HC, 0}, uv[4] = {uT * (uint32_t) (N / 4), N / 4, HC, 0};
        if (fused) D(PP("pb_hc_upv"), "hc other", {A::B(p.big), A::B(p.xn), A::B(p.mixed), A::V(uv)}, n256((size_t) T * N / 4), 1, 256);
        else D(PP("pb_hc_up"), "hc other", {A::B(p.big), A::B(p.xn), A::B(p.mixed), A::V(ua)}, n256((size_t) T * N), 1, 256);
        ci = 1 - ci;
    };
    for (int l = 0; l < G_NL; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        hc_read(b + "hc_attn", l > 0 && !(l == 1 && ple_on_));
        if (l % G_QI != G_QI - 1) {
            const size_t gi = (size_t) (l - l / G_QI);
            mul("gdn dense", TN(b + "attn_qkv.weight"), p.mixed, p.big, p.xn);
            mul("gdn dense", TN(b + "attn_gate.weight"), p.mixed, p.z, p.xn);
            mul("gdn small", TN(b + "ssm_alpha.weight"), p.mixed, p.al, p.xn);
            mul("gdn small", TN(b + "ssm_beta.weight"), p.mixed, p.be, p.xn);
            struct { uint32_t n_tok, h_k, h_v, channels; float eps; uint32_t f32; } ga{uT, G_HK, G_HV, G_CONV, eps_, 1};
            D(P(p.lgdn, "gdn_pre", {}, "pb:gdn_pre"), "gdn pre",
              {A::B(p.big), A::B(ghist_[hp][gi]), A::B(W_, TN(b + "ssm_conv1d.weight").offset), A::B(p.al), A::B(p.be), A::B(W_, TN(b + "ssm_dt.bias").offset),
               A::B(W_, TN(b + "ssm_a").offset), A::B(p.gqn), A::B(p.gkn), A::B(p.gvc), A::B(p.ggb), A::B(p.gkq), A::B(ghist_[1 - hp][gi]), A::V(ga)},
              G_HK + G_HV / 2, uT, 256);
            static const std::string scan = std::getenv("STRATA_METAL_GDN_SCAN") ? std::getenv("STRATA_METAL_GDN_SCAN") : "gdn_scanr_4";
            const int sg = scan.back() - '0', wide = scan.find("scanr") != std::string::npos ? 4 : 4 / sg;
            D(P(p.lgdn, scan, {}, "pb:" + scan), "gdn scan",
              {A::B(gst_[gi]), A::B(p.gqn), A::B(p.gkn), A::B(p.gvc), A::B(p.ggb), A::B(p.gkq), A::B(p.go), A::V(ga)}, (uint32_t) (G_HV * wide), 1, (uint32_t) (32 * sg));
            D(P(p.lgdn, "gdn_post", {}, "pb:gdn_post"), "gdn post",
              {A::B(p.go), A::B(p.z), A::B(W_, TN(b + "ssm_norm.weight").offset), A::B(p.yh), A::B(p.y), A::V(ga)}, G_HV, uT, 128);
            mul("gdn dense", TN(b + "ssm_out.weight"), p.y, p.bo, p.xn);
        } else {
            const size_t qi = (size_t) (l / G_QI);
            mul("qsa dense", TN(b + "attn_q.weight"), p.mixed, p.big, p.xn);
            mul("qsa dense", TN(b + "attn_k.weight"), p.mixed, p.kcur, p.xn);
            mul("qsa dense", TN(b + "attn_v.weight"), p.mixed, p.vcur, p.xn);
            mul("qsa dense", TN(b + "indexer.q_proj.weight"), p.mixed, p.iqr, p.xn);
            mul("qsa dense", TN(b + "indexer.k_proj.weight"), p.mixed, p.ikr, p.xn);
            QsaArgs a{(uint32_t) pos0, 0, (uint32_t) max_cells_, uT, eps_};
            D(P(lqsa_, "qsa_prep", qsa_c(), qsa_k()), "qsa prep",
              {A::B(p.big), A::B(p.kcur), A::B(p.vcur), A::B(p.iqr), A::B(p.ikr), A::B(W_, TN(b + "attn_q_norm.weight").offset),
               A::B(W_, TN(b + "attn_k_norm.weight").offset), A::B(W_, TN(b + "indexer.q_norm.weight").offset), A::B(W_, TN(b + "indexer.k_norm.weight").offset),
               A::B(cs_), A::B(p.qcur), A::B(p.qidx), A::B(kq_[qi]), A::B(vq_[qi]), A::B(ksc_[qi]), A::B(vsc_[qi]), A::B(tail_[qi]), A::B(dead_[qi]),
               A::B(pooled_[qi]), A::V(a), A::B(mrope_)}, G_QPREP, uT, 256);
            static const bool fast_attn = !(std::getenv("STRATA_METAL_PROMPT_ATTN") && std::getenv("STRATA_METAL_PROMPT_ATTN")[0] == '0');   // 0: qsa_attn, as decode
            for (int s = 0; s < T; s += p.QS) {   // the selection and the attention, QS tokens at a time
                const int ns = std::min(p.QS, T - s);
                QsaArgs as{(uint32_t) (pos0 + s), 0, (uint32_t) max_cells_, (uint32_t) ns, eps_};
                if (pos0 + s + ns > G_BUD)
                    D(P(lqsa_, "qsa_score_p", {}, "qsa_score_p"), "qsa scores",
                      {A::B(p.qidx, (size_t) s * G_IH * G_ID * 4), A::B(pooled_[qi]), A::B(dead_[qi]), A::B(p.scores), A::V(as)},
                      (uint32_t) (ns + 3) / 4, (uint32_t) (((pos0 + s + ns) / 4 + 127) / 128 + 1), 128);
                D(P(lqsa_, "qsa_topk2", {}, "qsa_topk"), "qsa select", {A::B(p.scores), A::B(p.qids), A::V(as)}, (uint32_t) ns, 1, 1024);
                const mtl::Buffer *kq = &kq_[qi], *vq = &vq_[qi], *ksc = &ksc_[qi], *vsc = &vsc_[qi];
                if (p.kcap) {
                    const uint32_t nb = (uint32_t) (pos0 + T + 3) / 4,   // (the group's, not the slice's: the first slice clears them all)
                                   ka[5] = {(uint32_t) (pos0 + s), (uint32_t) ns, nb, s == 0, (uint32_t) p.kcap}, ni = n256((size_t) ns * G_BUD);
                    D(P(lqsa_, "qsa_kv_mark", {}, "qsa_kv_mark"), "qsa gather", {A::B(p.qids), A::B(p.kflag), A::V(ka)}, ni, 1, 256);
                    D(P(lqsa_, "qsa_kv_slots", {}, "qsa_kv_slots"), "qsa gather", {A::B(p.kflag), A::B(p.kslot), A::B(p.kpage), A::B(p.kn), A::B(p.kstat), A::V(ka)}, 1, 1, 1024);
                    D(P(lqsa_, "qsa_kv_copy", {}, "qsa_kv_copy"), "qsa gather",
                      {A::B(p.kn), A::B(p.kpage), A::B(*kq), A::B(*vq), A::B(*ksc), A::B(*vsc), A::B(p.kq1), A::B(p.vq1), A::B(p.ksc1), A::B(p.vsc1)}, (uint32_t) std::min((size_t) nb, p.kcap), 1, 128);
                    D(P(lqsa_, "qsa_kv_renum", {}, "qsa_kv_renum"), "qsa gather", {A::B(p.qids), A::B(p.kslot), A::V(ka)}, ni, 1, 256);
                    kq = &p.kq1; vq = &p.vq1; ksc = &p.ksc1; vsc = &p.vsc1;
                }
                if (G_QH == 8 * G_QKV && fast_attn) {
                    const size_t o_pt = (size_t) p.QS * G_QKV * G_BUD * 32;   // the scores, then the values' parts
                    const uint32_t un = (uint32_t) ns;
                    D(P(lqsa_, "qsa_attn_s", {}, "qsa_attn_s"), "qsa attention",
                      {A::B(p.qcur, (size_t) s * G_QOUT * 4), A::B(*kq), A::B(*ksc), A::B(p.qids), A::B(p.part), A::V(as)}, un, G_QKV, 256, (G_BUD + 255) / 256);
                    D(P(lqsa_, "qsa_attn_p", {}, "qsa_attn_p"), "qsa attention", {A::B(p.part), A::V(as)}, G_QKV, un, 256);
                    D(P(lqsa_, "qsa_attn_v", {}, "qsa_attn_v"), "qsa attention",
                      {A::B(p.part), A::B(*vq), A::B(*vsc), A::B(p.qids), A::B(p.part, o_pt), A::V(as)}, un, G_QKV, 32, G_BUD / 512);
                    D(P(lqsa_, "qsa_attn_g", {}, "qsa_attn_g"), "qsa attention",
                      {A::B(p.part, o_pt), A::B(p.big, (size_t) s * G_QFULL * 4), A::B(p.XQ, (size_t) s * G_QOUT * 4), A::V(as)}, un * G_QH / 4, 1, 256);
                    continue;
                }
                D(P(lqsa_, "qsa_attn", {}, "qsa_attn"), "qsa attention",
                  {A::B(p.qcur, (size_t) s * G_QOUT * 4), A::B(*kq), A::B(*vq), A::B(*ksc), A::B(*vsc), A::B(p.qids), A::B(p.part), A::V(as)},
                  G_QCHUNKS, G_QKV, 256, (uint32_t) ns);
                // (it also writes the prepared planes the decode kernels read: the next slice's rows overwrite them)
                D(P(lqsa_, "qsa_merge", {}, "pb:qsa_merge"), "qsa attention",
                  {A::B(p.part), A::B(p.big, (size_t) s * G_QFULL * 4), A::B(p.XQ, (size_t) s * G_QOUT * 4), A::V(as)}, G_QH, (uint32_t) ns, 256);
            }
            mul("qsa dense", TN(b + "attn_output.weight"), p.XQ, p.bo, p.xn);
        }
        // ---- the MoE: the routed experts on the CPU, the shared one here meanwhile
        hc_read(b + "hc_ffn", true);
        mul("router", TN(b + "ffn_gate_inp.weight"), p.mixed, p.logits, p.xn);
        const uint32_t ra[2] = {uT, (uint32_t) nexp_};
        D(PP("pb_route"), "router", {A::B(p.logits), A::B(p.ids), A::B(p.wts), A::V(ra)}, (uT + 7) / 8, 1, 256);
        const uint32_t ea[2] = {uT * (uint32_t) (N / 4), uT * TOPK};
        D(PP("pb_export"), "to the CPU", {A::B(p.mixed), A::B(p.ids), A::B(p.wts), A::B(beside ? G.vx : G.cx), A::B(beside ? G.vi : G.ci), A::B(beside ? G.vw : G.cw), A::V(ea)}, n256(ea[0]), 1, 256);
        if (p.xs) {
            const uint32_t n = uT * (uint32_t) (N / 32);
            D(PP("pb_q8s"), "to 8 bits", {A::B(p.mixed), A::B(G.xq), A::B(G.xqs), A::V(n)}, n256(n), 1, 256);
        }
        cuts.push_back((int) ds.size());
        mul("shared", TN(b + "ffn_gate_shexp.weight"), p.mixed, p.gsh, p.xn);
        mul("shared", TN(b + "ffn_up_shexp.weight"), p.mixed, p.ush, p.xn);
        const uint32_t nh = uT * NFF;
        D(PP("pb_swiglu"), "shared", {A::B(p.gsh), A::B(p.ush), A::B(p.hh), A::V(nh)}, n256(nh), 1, 256);
        mul("shared", TN(b + "ffn_down_shexp.weight"), p.hh, G.ys, p.xn);
        mul("shared", TN(b + "ffn_gate_inp_shexp.weight"), p.mixed, G.sgv, p.xn);
        waits.push_back((int) ds.size());
        if (p.xs) {   // the picks the GPU does: big_split's lists.  Work space: p.xn (gates, ups | h in 8 bits | its scales | the input's columns |
            // their scales), p.big (the outputs)
            const mtl::Buffer &xt = beside ? G.vt : G.xt, &xtok = beside ? G.vtok : G.xtok, &xmap = beside ? G.vmap : G.xmap, &xg = beside ? G.vg : G.xg;
            const auto I = [&](const mtl::Pipeline* pp, const std::string& what, std::vector<mtl::Arg> a, uint32_t tg, size_t grid) {
                mtl::Dispatch d;
                d.p = pp;
                d.args = std::move(a);
                d.tg[0] = tg;
                d.indirect = &xg;
                d.ind_off = grid < 13 ? 12 * grid : 4 * grid;
                push(ds, d);
                name.push_back(what);
                qx = nullptr;
            };
            const size_t cap = (size_t) p.xcap, oq = 4 * 2 * cap * NFF, os = oq + cap * NFF, ox = os + cap * NFF / 4, oxs = ox + cap * N;
            struct { int K, rows, row_bytes, down, zstride; uint32_t zero; } gu{N, NFF, (int) cm_.layers[(size_t) l].f.gu_row, 0, (int) (cap * NFF), 0}, dn{NFF, N, (int) cm_.layers[(size_t) l].f.d_row, 1, 0, 0};
            const uint32_t ha[2] = {(uint32_t) NFF / 32, (uint32_t) (cap * NFF)}, xa[2] = {(uint32_t) N / 32, 0}, ca[2] = {uT, N};
            I(PP("pb_xq"), "experts: x", {A::B(G.xq), A::B(G.xqs), A::B(p.xn, ox), A::B(p.xn, oxs), A::V(xa), A::B(xg, 64), A::B(xtok)}, 256, 13);
            I(&p.xk.at(cm_.layers[(size_t) l].f.gu_type), "experts: gate, up", {A::B(XS_), A::B(p.xn, ox), A::B(p.xn, oxs), A::B(p.xn), A::V(gu), A::B(xt)}, 128, 1);
            I(PP("pb_xh"), "experts: h", {A::B(p.xn), A::B(p.xn, oq), A::B(p.xn, os), A::V(ha), A::B(xg, 48)}, 256, 2);
            I(&p.xk.at(cm_.layers[(size_t) l].f.d_type), "experts: down", {A::B(XS_), A::B(p.xn, oq), A::B(p.xn, os), A::B(p.big), A::V(dn), A::B(xt)}, 128, 3);
            D(PP("pb_combine"), "from the CPU", {A::B(beside ? G.vy : G.cy), A::B(G.ys), A::B(G.sgv), A::B(p.bo), A::V(ca), A::B(p.big), A::B(xmap), A::B(beside ? G.vw : G.cw)}, n256((size_t) T * N), 1, 256);
        } else {
            const uint32_t ca[2] = {uT, N};
            D(PP("pb_combine0"), "from the CPU", {A::B(beside ? G.vy : G.cy), A::B(G.ys), A::B(G.sgv), A::B(p.bo), A::V(ca)}, n256((size_t) T * N), 1, 256);
        }
        if (l == 0 && ple_on_) {   // layer 0's FFN write applied to R, then the PLE block
            mul("ple", TN("blk.1.ple_key.weight"), G.emb, p.pkey, p.xn);
            mul("ple", TN("blk.1.ple_value.weight"), G.emb, p.pval, p.xn);
            gnorm(TN("blk.1.hc_attn_norm.weight"), true);
            struct { uint32_t n_embd, hc; float eps; } pl{N, HC, strata::kernels::NG_RMS_EPS};
            auto w = [&](const char* n) { return A::B(W_, TN(n).offset); };
            D(P(lple_, "ple_gnorm", {}, "ple_gnorm"), "ple", {A::B(p.pkey), w("blk.1.ple_norm_key.weight"), A::B(p.keyn), A::V(pl)}, HC, uT, 256);
            D(P(lple_, "ple_gnorm", {}, "ple_gnorm"), "ple", {A::B(G.R), w("blk.1.ple_norm_query.weight"), A::B(p.qn), A::V(pl)}, HC, uT, 256);
            D(P(lple_, "ple_gate_norm", {}, "ple_gate_norm"), "ple",
              {A::B(p.keyn), A::B(p.qn), A::B(p.pval), w("blk.1.ple_norm_conv.weight"), A::B(p.gated), A::B(p.normW), A::V(pl)}, HC, uT, 256);
            D(P(lple_, "ple_conv_add", {}, "ple_conv_add"), "ple", {A::B(gi_ == 0 ? pleHist_ : p.hist), A::B(p.normW), kw_arg(), A::B(p.gated), A::B(G.R), A::V(pl)}, HC * N / 256, uT, 256);
            if (!last) {   // the next group's history
                const uint32_t ha[4] = {uT, (uint32_t) G_HCD, (uint32_t) NG_HIST, 0};
                D(PP("pb_hist"), "ple", {A::B(pleHist_), A::B(p.normW), A::B(p.hist), A::V(ha)}, n256((size_t) G_HCD * NG_HIST), 1, 256);
            }
        }
    }
    gnorm(TN("output_hc_norm.weight"), true);   // the last layer's write applied to R (the draft layer reads the final rows)
    }
    // the two groups' steps in turn: the first's up to its next host turn (and the shared expert beside it), then the second's
    std::vector<mtl::Dispatch> ds;
    std::vector<int> cuts, waits, cut_l;
    std::vector<std::string> name;
    int at[2] = {0, 0};
    const auto take = [&](int i, int end) {
        for (; at[i] < end; ++at[i]) { ds.push_back(seq[i].ds[(size_t) at[i]]); name.push_back(seq[i].name[(size_t) at[i]]); }
    };
    for (int l = 0; l <= G_NL; ++l)
        for (int i = 0; i < p.ng; ++i) {
            const size_t k = (size_t) l;
            if (l > 0) waits.push_back((int) ds.size());
            take(i, l < G_NL ? seq[i].cuts[k] : (int) seq[i].ds.size());
            if (l == G_NL) continue;
            cuts.push_back((int) ds.size());
            cut_l.push_back(l);
            take(i, seq[i].waits[k]);
        }
    // ---- run
    const double t2 = now_ms();
    const int T = p.g[p.ng - 1].T;   // (of the last group)
    p.layers = &cut_l;
    p.cpu_ms = p.cp_ms = 0;
    if (xs_n_ > 0) xs_.age(all);
    if (p.xs) {   // the last window's swaps: landed before a turn changes the table
        if (xs_job_.valid()) xs_job_.get();
        cx_->copy_wait();
        xs_.land();
        for (float& x : p.score) x *= 0.5f;
        for (auto& g : p.g) g.uses.clear();
        p.start = (int) start; p.tlog.clear(); p.ran[0] = p.ran[1] = p.cpu_avg = 0;
        cx_->stamp_turns = p.ng == 2 && p.log;
        p.xpicks = p.xall = p.xcopied = 0;
    }
    // what the host reads afterwards: the last PLE rows and the indexer tails
    std::vector<mtl::Context::Span> sp;
    const int nl = std::min<int>(T, NG_HIST);
    if (ple_on_) sp.push_back({&p.normW, 4 * (size_t) (T - nl) * G_HCD, 4 * (size_t) nl * G_HCD});
    for (const auto& x : tail_) sp.push_back({&x, 0, TAIL_B});
    static const bool prof = std::getenv("STRATA_METAL_PROFILE") != nullptr;
    static const bool check = std::getenv("STRATA_METAL_EXPERT_CHECK") != nullptr;   // with _PROMPT_OPPROF: the experts against plain floats
    if (opprof) {   // every dispatch on its own: where the GPU's time goes
        std::map<std::string, std::pair<double, int>> by;
        double sum = 0;
        size_t k = 0;
        for (size_t i = 0; i <= ds.size(); ++i) {
            while (k < waits.size() && (int) i == waits[k]) big_turn((int) k++);
            if (i == ds.size()) break;
            const double g = 1e3 * cx_->run_graph({ds[i]});
            by[name[i]].first += g; by[name[i]].second++; sum += g;
            if (check && name[i] == "experts: down") big_check((int) k - 1);
        }
        cx_->pull(sp);
        std::vector<std::pair<double, std::string>> v;
        for (const auto& [n, x] : by) v.push_back({x.first, n});
        std::sort(v.rbegin(), v.rend());
        std::fprintf(stderr, "strata metal prompt: %d tokens at %lld, GPU %.1f ms, CPU experts %.1f ms\n", all, (long long) start, sum, p.cpu_ms);
        for (const auto& [ms, n] : v) std::fprintf(stderr, "  %-14s %8.2f ms %5.1f%%  %4d dispatches\n", n.c_str(), ms, 100 * ms / sum, by[n].second);
    } else {
        cx_->end_sync(std::move(sp));
        static const int fill = std::getenv("STRATA_METAL_PROMPT_FILL") ? std::atoi(std::getenv("STRATA_METAL_PROMPT_FILL")) : 1;   // keeps the Radeon's clock up during the CPU's turns: 152 -> 158 tok/s
        const auto turn = [](void* u, int s) { ((Window*) u)->big_turn(s); };
        cx_->reset_seg_timing();
        if (p.ng == 2) {
            mtl::Context::TurnCopies tc;
            for (size_t s = 0; s < cuts.size(); ++s) {
                const auto& g = p.g[s % 2];
                const size_t t = (size_t) g.T;
                tc.out.push_back({{&g.vx, &g.cx, 2 * t * N}, {&g.vi, &g.ci, 4 * t * TOPK}, {&g.vw, &g.cw, 4 * t * TOPK}});
                tc.in.push_back({{&g.cy, &g.vy, 2 * t * N}});
                if (p.xs) for (const auto& c : {std::pair{&g.xt, &g.vt}, {&g.xtok, &g.vtok}, {&g.xmap, &g.vmap}, {&g.xg, &g.vg}}) tc.in.back().push_back({c.first, c.second, c.first->bytes});
            }
            cx_->run_graph_turns(ds, cuts, waits, turn, this, &tc);
        }
        else {
            if (fill) cx_->set_seg_fill(1);
            cx_->run_graph_seg(ds, cuts, waits, turn, this);
            if (fill) cx_->set_seg_fill(0);
        }
        const auto tm = cx_->seg_timing();
        if (cx_->stamp_turns && !p.tlog.empty()) {
            static const char* fn = std::getenv("STRATA_METAL_PROMPT_TURNS");
            static std::FILE* f = fn ? std::fopen(fn, "w") : nullptr;
            const auto &c = cx_->at_cut_s, &g = cx_->let_go_s;
            for (size_t i = 0; i < p.tlog.size(); ++i) {
                auto& t = p.tlog[i];
                const bool in = i + 2 < c.size();
                t.seg_ms = in ? 1e3 * (c[i + 2] - std::max(c[i + 1], g[i])) : 0.0;   // the group's experts and its next layer, to the cut there
                t.idle_ms = in ? 1e3 * std::max(0.0, g[i] - c[i + 1]) : 0.0;
                t.kind = t.l == G_NL - 1 ? 3 : t.l == 0 ? 2 : (t.l + 1) % G_QI == G_QI - 1 ? 1 : 0;
                if (f) std::fprintf(f, "%d %d %d %d %d %d %d %d %d %d %d %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f %d %.3f %d\n", t.l, t.T, t.fmt, t.ncp, t.gexp, t.gpicks, t.gtiles, t.cexp, t.cpicks, t.cfew, t.held, t.mb, t.split_ms, t.cpu_ms, t.cp_ms, t.wait_ms, t.seg_ms, t.want_cpu, t.want_gpu, t.want_cp, t.kind, t.idle_ms, t.at);
            }
            if (f) std::fflush(f);
        }
        const double t3 = now_ms();
        pg_ms_ += t3 - t0;
        pg_tok_ += all;
        if (prof && p.kcap) {
            uint32_t* k = p.kstat.as<uint32_t>();
            std::fprintf(stderr, "strata metal prompt: the picks' pages gathered in VRAM: %.0f of 4 cells copied a slice and layer, at most %u of %zu held, %u times started over\n", k[0] / std::max(1.0, (double) k[2]), k[1], p.kcap, k[3]);
            k[0] = k[1] = k[2] = k[3] = 0;
        }
        if (prof) std::fprintf(stderr, "strata metal prompt: %d + %d tokens at %lld: %.0f ms = %.1f tok/s; input rows %.1f, build %.1f, CPU experts %.1f, waiting for the GPU %.1f, for the copies %.1f, for the SSD %.1f, tail %.1f\n",
                               T0, std::max(0, T1), (long long) start, t3 - t0, 1e3 * all / (t3 - t0), t1 - t0, t2 - t1, p.cpu_ms, tm.spin_ms, p.cp_ms, p.rows_ms, tm.wait_ms);
    }
    if (ple_on_)
        for (int i = 0; i < p.ng; ++i) if (!p.now.got[i].get().empty()) { err = p.now.got[i].get(); return false; }
    // ---- the window's state after the group
    if (p.xs) {
        xs_smap();
        if (prof || opprof) std::fprintf(stderr, "strata metal prompt: the GPU did %.1f%% of the picks, %lld experts copied\n", 100.0 * p.xpicks / std::max<int64_t>(1, p.xall), (long long) p.xcopied);
    }
    if (p.ng == 1) hp_ = 1 - hp_;
    if (ple_on_) {
        using namespace strata::kernels;
        float* hist = pleHist_.as<float>();
        const float* nw = p.normW.as<float>();
        for (int c = 0; c < NG_HC_DIM; ++c) {
            float col[NG_HIST];
            for (int r = 0; r < NG_HIST; ++r) {
                const int src = T - NG_HIST + r;
                col[r] = src >= 0 ? nw[(size_t) src * NG_HC_DIM + c] : hist[(size_t) c * NG_HIST + (size_t) (r + T)];
            }
            std::memcpy(hist + (size_t) c * NG_HIST, col, sizeof col);
        }
        cx_->wrote(pleHist_, 0, PLEH_B);
    }
    if (all >= 2) { ss.ple_prev[0] = tokens[all - 2]; ss.ple_prev[1] = tokens[all - 1]; }
    else { ss.ple_prev[0] = ss.ple_prev[1]; ss.ple_prev[1] = tokens[0]; }
    if (xs_n_ > 0) for (int i = 0; i < p.ng; ++i) xs_after(0);   // (the counts are faded already)
    return true;
}

void Window::big_src(int g) { mtp_src_ = &bp_->g[g].R; }   // the group whose final rows the draft layer reads
