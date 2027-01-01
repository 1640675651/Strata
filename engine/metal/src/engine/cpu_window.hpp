// metal/src/engine/cpu_window.hpp - the decode window and the prompt path without a GPU (STRATA_CPU_ONLY=1): every layer, the output head and the
// sampling run on the CPU in AVX2, and no Metal device is opened.  window.cpp's entry points hand over to it; the sessions, the checkpoints and the
// K/V layout are the shared ones.
#pragma once
#include "strata/core/conversation_cache.hpp"
#include "strata/core/session.hpp"
#include "strata/kernels/sampler.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>

namespace strata::metal_engine {

class CpuWindow {
public:
    static bool wanted();   // STRATA_CPU_ONLY=1
    CpuWindow();
    ~CpuWindow();
    bool init(const core::ModelGeometry& g, core::SessionState& ss, const std::string& shard1, int max_t, int64_t max_cells, std::string& err);
    bool ready() const;
    int64_t vocab() const;
    bool run(int T, const int32_t* tokens, int64_t pos0, bool head, int32_t* out, std::string& err);
    bool commit(int n_keep, std::string& err);
    bool prompt(const int64_t* tokens, int64_t n, int64_t pos0, const float* const* embd_rows,
                const std::function<bool(const float*, int64_t, int64_t, std::string&)>& on_chunk, std::string& err);
    void reset();
    bool checkpoint_save(core::ConversationCheckpoint& c, std::string& err);
    bool checkpoint_restore(const core::ConversationCheckpoint& c, std::string& err);
    const float* logits(int t) const;
    void set_sampling(const kernels::SamplerParams* sp, const int32_t* hist, int hist_len);
    void set_token_mask(const uint32_t* words, int64_t n_words, int rows);
    void set_mrope(const int32_t* table);   // int32 [cells][3], or null: plain RoPE
    void print_prof();
private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace strata::metal_engine
