// metal/src/engine/prompt_big.inc (included by window.cpp) - prompts in large groups of tokens (STRATA_METAL_PROMPT_CHUNK, 512) on a Mac whose
// GPU has its own memory (cpu_moe_): prompt_chunk()'s layer chain in fp32 with a matrix-by-matrix kernel that needs no simdgroup matrices
// (kernels/prompt_ml.metal) and all routed experts on the CPU (cpu_gemm.hpp).  The GDN state, the conv history, the K/V and indexer cells
// and the PLE history are the decode window's own, so decoding goes on from them.  STRATA_METAL_PROMPT_CHUNK=0: windows of 8 tokens.

struct Window::BigPrompt {
    int MT = 0, QS = 64, lib = -1, lgdn = -1;
    // What a group keeps while the other one is on the GPU.  Two groups run at once: the GPU works on one while the CPU has the other's
    // experts; every other buffer lives only between a host turn's end and the next one's start.
    struct Group {
        mtl::Buffer R, emb;                          // the host writes these
        mtl::Buffer cx, ci, cw, cy;                  // the hand-over, in RAM
        mtl::Buffer inj[2], ys, sgv;
        int T = 0;
    } g[2];
    mtl::Buffer normW, hist;                         // the PLE's normed rows (the host reads the last ones), and the history between the groups
    // work buffers in VRAM.  big: the HC up product | the GDN's qkv | the attention's q and gate - never two of them at a time
    mtl::Buffer bo, xn, big, lo, mixed, z, al, be, gqn, gkn, gvc, ggb, gkq, go, yh, y, kcur, vcur, iqr, ikr, qcur, qidx, scores,
        qids, part, XQ, logits, ids, wts, gsh, ush, hh, pkey, pval, keyn, qn, gated;
    CpuGemm cpu;
    int ng = 1;
    const std::vector<int>* layers = nullptr;
    double cpu_ms = 0;
};

int Window::big_rows() {
    static const int want = [] { const char* e = std::getenv("STRATA_METAL_PROMPT_CHUNK"); return e ? std::atoi(e) : 512; }();
    if (!cpu_moe_ || lp_ || want < 16) return 0;
    if (bp_ == nullptr) {
        if (!CpuGemm::supported(cm_.fmt().gu_type, cm_.fmt().d_type, N, NFF)) return 0;
        for (const auto& [nm, t] : f_.tensors)   // the matrices the kernel reads
            if (nm.rfind("blk.", 0) == 0 && t.shape.size() == 2 && nm.find("_exps.") == std::string::npos && !q8off_.count(nm) &&
                t.type != ref::Q8_0 && t.type != ref::BF16 && t.type != ref::F32) return 0;
        int r = std::min(want, 4096);
        if (std::getenv("STRATA_METAL_PROMPT_CHUNK") == nullptr)   // smaller groups (0.57 MB a token) when a long context leaves little VRAM: decoding slows to half once it is full
            while (r > 64 && (double) cx_->vram_left() - 0.60e6 * r < 450e6) r /= 2;
        big_init(r);
    }
    return bp_->MT;
}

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
    auto V = [&](size_t n) { tot += 4 * n; mtl::Buffer b = cx_->alloc_private(4 * n); if (!b.handle) { std::fprintf(stderr, "strata metal: no %zu bytes of VRAM for the prompt\n", 4 * n); std::exit(4); } return b; };
    auto H = [&](size_t n) { tot += 4 * n; return cx_->alloc(4 * n); };
    for (auto& g : p.g) {
        g.R = H(MT * HC * N);
        if (ple_on_) g.emb = H(MT * N);
        g.cx = cx_->alloc_shared(4 * MT * N); g.cy = cx_->alloc_shared(4 * MT * N);
        g.ci = cx_->alloc_shared(4 * MT * TOPK); g.cw = cx_->alloc_shared(4 * MT * TOPK);
        g.inj[0] = V(MT * HC); g.inj[1] = V(MT * HC); g.ys = V(MT * N); g.sgv = V(MT);
    }
    if (ple_on_) { p.hist = V((size_t) G_HCD * strata::kernels::NG_HIST); p.normW = H(MT * G_HCD); p.pkey = V(MT * G_HCD); p.pval = V(MT * N); p.keyn = V(MT * G_HCD); p.qn = V(MT * G_HCD); p.gated = V(MT * G_HCD); }
    p.bo = V(MT * N); p.xn = V(MT * HC * N); p.big = V(MT * (size_t) std::max({HC * N, G_CONV, G_QFULL}));
    p.lo = V(MT * LR); p.mixed = V(MT * N); p.z = V(MT * G_ZV); p.al = V(MT * G_HV); p.be = V(MT * G_HV);
    p.gqn = V(MT * G_HK * G_SS); p.gkn = V(MT * G_HK * G_SS); p.gvc = V(MT * G_ZV); p.ggb = V(MT * G_HV * 2); p.gkq = V(MT * G_HK);
    p.go = V(MT * G_ZV); p.yh = V(MT * G_ZV / 2); p.y = V(MT * G_ZV); p.kcur = V(MT * G_KV); p.vcur = V(MT * G_KV); p.iqr = V(MT * G_IQR); p.ikr = V(MT * G_ID);
    p.qcur = V(MT * G_QOUT); p.qidx = V(MT * G_IH * G_ID); p.scores = V(QS * (size_t) MB); p.qids = V(QS * G_BUD);
    p.part = V(QS * G_QCHUNKS * G_QH * (G_QD + 2)); p.XQ = V((MT + 4 * QS) * G_QOUT);
    p.logits = V(MT * nexp_); p.ids = V(MT * TOPK); p.wts = V(MT * TOPK); p.gsh = V(MT * NFF); p.ush = V(MT * NFF); p.hh = V(MT * NFF);
    p.cpu.init(cm_.fmt(), TOPK, rows);
    std::fprintf(stderr, "strata metal: prompts in groups of %d tokens (%.0f MB of buffers), set up in %.0f ms\n", rows, tot / 1e6, now_ms() - t0);
}

void Window::big_turn(int s) {
    BigPrompt& p = *bp_;
    const double t0 = now_ms();
    const int l = (*p.layers)[(size_t) s];
    BigPrompt::Group& g = p.g[s % p.ng];
    const auto& L = cm_.layers[(size_t) l];
    p.cpu.begin({L.gate, L.up, L.down}, g.T, g.cx.as<float>(), g.ci.as<int32_t>(), g.cw.as<float>(), g.cy.as<float>(), cm_.threads());
    cm_.parallel([&](int id) { p.cpu.work(id); });
    if (xs_n_ > 0) {   // the counts behind the GPU's expert slots, faded token by token as the windows do
        const int from = std::max(0, g.T - 512), later = p.ng == 2 && s % 2 == 0 ? p.g[1].T : 0;
        float f = std::pow(xs_.fade, (float) (g.T - from + later));
        for (int t = from; t < g.T; ++t, f /= xs_.fade)
            for (int k = 0; k < TOPK; ++k) xs_.use(l * nexp_ + g.ci.as<int32_t>()[t * TOPK + k], f);
    }
    p.cpu_ms += now_ms() - t0;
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
    if (ple_on_) {
        std::vector<uint32_t> rows((size_t) all * strata::kernels::PLE_N_HEADS);
        int32_t prev[2] = {ss.ple_prev[0], ss.ple_prev[1]};
        for (int t = 0; t < all; ++t) {
            strata::kernels::ngram_rows(&tokens[t], prev, 1, ss.ple.consts, rows.data() + (size_t) t * strata::kernels::PLE_N_HEADS);
            prev[0] = prev[1];
            prev[1] = tokens[t];
        }
        for (int i = 0; i < p.ng; ++i) {
            if (!ss.ple.table->gather_batch(rows.data() + (size_t) (i * T0) * strata::kernels::PLE_N_HEADS, (size_t) p.g[i].T, p.g[i].emb.as<float>(), err)) return false;
            cx_->wrote(p.g[i].emb, 0, 4 * (size_t) p.g[i].T * N);
        }
    }
    const double t1 = now_ms();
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
    auto D = [&](const mtl::Pipeline* pp, const std::string& what, std::vector<mtl::Arg> a, uint32_t gx, uint32_t gy, uint32_t tg, uint32_t gz = 1) {
        mtl::Dispatch d;
        d.p = pp;
        d.args = std::move(a);
        d.grid[0] = gx; d.grid[1] = gy; d.grid[2] = gz;
        d.tg[0] = tg;
        push(ds, d);
        name.push_back(what);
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
        const uint32_t gx = (uint32_t) (a.rows + 63) / 64, gy = (uint32_t) (T + 63) / 64;
        uint32_t sl = 1;
        while (gx * gy * sl < 192 && a.K / (int) sl > 256 && (int) (2 * sl) * a.rows <= HC * N) sl *= 2;
        D(PP(packed_.count(t.name) ? "ml_q8p" : "ml_" + std::to_string(ty)), what, {q != q8off_.end() ? A::B(Q8_, q->second) : A::B(W_, t.offset), A::B(x), A::B(sl > 1 ? part : y), A::V(a)},
          gx, gy, 64, sl);
        if (sl > 1) {
            const uint32_t sa[2] = {(uint32_t) (a.rows * T), sl};
            D(PP("ml_sum"), what, {A::B(part), A::B(y), A::V(sa)}, n256(sa[0]), 1, 256);
        }
    };
    const uint32_t uT = (uint32_t) T;
    int ci = 0;
    auto gnorm = [&](const gguf::Tensor& tn, bool apply) {
        GrArgs a{N, HC, LR, uT, apply ? 1u : 0u, eps_};
        D(P(lib_, "gr_norm", {}, "gr_norm"), "hc norm", {A::B(G.R), A::B(p.bo), A::B(G.inj[ci]), A::B(W_, tn.offset), A::B(p.xn), A::V(a)}, HC, uT, 256);
    };
    auto hc_read = [&](const std::string& pre, bool apply) {
        gnorm(TN(pre + "_norm.weight"), apply);
        mul("hc down", TN(pre + "_down.weight"), p.xn, p.lo, p.big);
        mul("hc inject", TN(pre + "_inject.weight"), p.xn, G.inj[1 - ci], p.big);
        const uint32_t sa[2] = {uT * LR, HC};
        D(PP("pb_silu"), "hc other", {A::B(p.lo), A::V(sa)}, n256((size_t) T * LR), 1, 256);
        mul("hc up", TN(pre + "_up.weight"), p.lo, p.big, p.xn);
        const uint32_t ua[4] = {uT, N, HC, 0};
        D(PP("pb_hc_up"), "hc other", {A::B(p.big), A::B(p.xn), A::B(p.mixed), A::V(ua)}, n256((size_t) T * N), 1, 256);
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
            for (int s = 0; s < T; s += p.QS) {   // the selection and the attention, QS tokens at a time
                const int ns = std::min(p.QS, T - s);
                QsaArgs as{(uint32_t) (pos0 + s), 0, (uint32_t) max_cells_, (uint32_t) ns, eps_};
                if (pos0 + s + ns > G_BUD)
                    D(P(lqsa_, "qsa_score_t", {}, "qsa_score_t"), "qsa select",
                      {A::B(p.qidx, (size_t) s * G_IH * G_ID * 4), A::B(pooled_[qi]), A::B(dead_[qi]), A::B(p.scores), A::V(as)},
                      (uint32_t) (((pos0 + s + ns) / 4 + 1 + 7) / 8), 1, 256);
                D(P(lqsa_, "qsa_topk2", {}, "qsa_topk"), "qsa select", {A::B(p.scores), A::B(p.qids), A::V(as)}, (uint32_t) ns, 1, 1024);
                D(P(lqsa_, "qsa_attn", {}, "qsa_attn"), "qsa attention",
                  {A::B(p.qcur, (size_t) s * G_QOUT * 4), A::B(kq_[qi]), A::B(vq_[qi]), A::B(ksc_[qi]), A::B(vsc_[qi]), A::B(p.qids), A::B(p.part), A::V(as)},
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
        const GlueArgs g{N, uT, N, TOPK};
        D(P(lib_, "moe_export", {}, "moe_export"), "to the CPU", {A::B(p.mixed), A::B(p.ids), A::B(p.wts), A::B(G.cx), A::B(G.ci), A::B(G.cw), A::V(g)}, n256((size_t) T * N), 1, 256);
        cuts.push_back((int) ds.size());
        mul("shared", TN(b + "ffn_gate_shexp.weight"), p.mixed, p.gsh, p.xn);
        mul("shared", TN(b + "ffn_up_shexp.weight"), p.mixed, p.ush, p.xn);
        const uint32_t nh = uT * NFF;
        D(PP("pb_swiglu"), "shared", {A::B(p.gsh), A::B(p.ush), A::B(p.hh), A::V(nh)}, n256(nh), 1, 256);
        mul("shared", TN(b + "ffn_down_shexp.weight"), p.hh, G.ys, p.xn);
        mul("shared", TN(b + "ffn_gate_inp_shexp.weight"), p.mixed, G.sgv, p.xn);
        waits.push_back((int) ds.size());
        D(P(lib_, "moe_combine_cpu", {}, "moe_combine_cpu"), "from the CPU", {A::B(G.cy), A::B(G.ys), A::B(G.sgv), A::B(p.bo), A::V(g)}, n256((size_t) T * N), 1, 256);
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
    p.cpu_ms = 0;
    if (xs_n_ > 0) xs_.age(all);
    // what the host reads afterwards: the last PLE rows and the indexer tails
    std::vector<mtl::Context::Span> sp;
    const int nl = std::min<int>(T, NG_HIST);
    if (ple_on_) sp.push_back({&p.normW, 4 * (size_t) (T - nl) * G_HCD, 4 * (size_t) nl * G_HCD});
    for (const auto& x : tail_) sp.push_back({&x, 0, TAIL_B});
    static const bool opprof = std::getenv("STRATA_METAL_PROMPT_OPPROF") != nullptr;
    static const bool prof = std::getenv("STRATA_METAL_PROFILE") != nullptr;
    if (opprof) {   // every dispatch on its own: where the GPU's time goes
        std::map<std::string, std::pair<double, int>> by;
        double sum = 0;
        size_t k = 0;
        for (size_t i = 0; i <= ds.size(); ++i) {
            while (k < waits.size() && (int) i == waits[k]) big_turn((int) k++);
            if (i == ds.size()) break;
            const double g = 1e3 * cx_->run_graph({ds[i]});
            by[name[i]].first += g; by[name[i]].second++; sum += g;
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
        if (p.ng == 2) cx_->run_graph_turns(ds, cuts, waits, turn, this);
        else {
            if (fill) cx_->set_seg_fill(1);
            cx_->run_graph_seg(ds, cuts, waits, turn, this);
            if (fill) cx_->set_seg_fill(0);
        }
        const auto tm = cx_->seg_timing();
        const double t3 = now_ms();
        pg_ms_ += t3 - t0;
        pg_tok_ += all;
        if (prof) std::fprintf(stderr, "strata metal prompt: %d + %d tokens at %lld: %.0f ms = %.1f tok/s; input rows %.1f, build %.1f, CPU experts %.1f, waiting for the GPU %.1f, tail %.1f\n",
                               T0, std::max(0, T1), (long long) start, t3 - t0, 1e3 * all / (t3 - t0), t1 - t0, t2 - t1, p.cpu_ms, tm.spin_ms, tm.wait_ms);
    }
    // ---- the window's state after the group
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
