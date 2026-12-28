// metal/src/engine/expert_slots.hpp - which routed experts a discrete GPU holds beside the CPU ones (cpu_moe.hpp), the PC engine's adaptive
// tier in small: S slots of one expert each, filled from the expert profile, then moved with the conversation.  Every pick counts 1, the
// counts fade, and after each window up to K missing experts take the slots of the least used ones when they lead by a margin.
//   A slot changes hands in two steps, so that the kernels never read one that is being written: its old expert goes back to the CPU at
// once, the new one counts as held only one window later, when its copy (which runs beside that window) has landed.  The steps are bound
// to windows, not to time: the same input gives the same swaps and the same output.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace strata::metal_engine {

class ExpertSlots {
public:
    struct Swap { int pair, slot; };   // pair = layer * n_expert + expert
    void init(int pairs, int slots, int own) {
        own_ = open_ = own;
        slot_of.assign((size_t) pairs, -1);
        pair_of.assign((size_t) slots, -1);
        use_.assign((size_t) pairs, 0.0f);
        size.assign((size_t) pairs, 1);
        cap.resize((size_t) slots, 1);
        moving_.clear();
    }
    std::vector<int32_t> slot_of;      // the pair's slot, or -1: a CPU expert.  Both sides of a window read this one table
    std::vector<int32_t> pair_of;      // the slot's pair (also while its copy is on the way), or -1
    std::vector<uint32_t> size, cap;   // a pair's size and the largest a slot takes: a file's experts need not be all of one format
    int swaps_max = 8;                 // a token's
    float fade = 0.98f, margin = 2.0f, min_use = 2.0f;
    void age(int rows) { const float f = std::pow(fade, (float) rows); for (float& u : use_) u *= f; }   // before a group of a prompt
    void use(int pair, float n = 1.0f) { use_[(size_t) pair] += n; }
    void place(int pair, int slot) { pair_of[(size_t) slot] = pair; slot_of[(size_t) pair] = slot; }
    // The slots from `own` on are lent: a prompt's work space, experts only between two prompts.  Lent out: what they held is the CPU's again.
    void lend(bool open) {
        if (!open) for (size_t s = (size_t) own_; s < pair_of.size(); ++s) {
            if (pair_of[s] >= 0) slot_of[(size_t) pair_of[s]] = -1;
            pair_of[s] = -1;
        }
        open_ = open ? (int) pair_of.size() : own_;
    }
    std::vector<int32_t> order;        // the expert profile: what an empty slot takes once nothing used is left
    int fill_max = 32;                 // a window's copies into empty slots
    // the copies chosen at the last window have landed
    void land() {
        for (const Swap& s : moving_) slot_of[(size_t) s.pair] = s.slot;
        moving_.clear();
    }
    // after a window of `rows` tokens: the swaps to copy (call land() first)
    const std::vector<Swap>& choose(int rows) {
        int empty = 0;
        for (int s = own_; s < open_; ++s) empty += pair_of[(size_t) s] < 0;
        const int k = empty > 0 ? std::min(empty, fill_max) : rows > 0 ? std::min(swaps_max * rows, 32) : 32;   // rows 0: after a group of a prompt, whose counts are faded already
        in_.clear();
        out_.clear();
        for (int p = 0; p < (int) use_.size(); ++p) if (slot_of[(size_t) p] < 0 && use_[(size_t) p] >= min_use) in_.push_back(p);
        const auto hot = [&](int a, int b) { const float x = use_[(size_t) a], y = use_[(size_t) b]; return x > y || (x == y && a < b); };
        size_t n = std::min<size_t>((size_t) k, std::min(in_.size(), (size_t) open_));
        std::partial_sort(in_.begin(), in_.begin() + (ptrdiff_t) n, in_.end(), hot);
        if (empty > 0) {
            in_.resize(n);
            for (size_t i = 0; i < order.size() && in_.size() < (size_t) k; ++i)
                if (slot_of[(size_t) order[i]] < 0 && std::find(in_.begin(), in_.end(), order[i]) == in_.end()) in_.push_back(order[i]);
            n = in_.size();
        }
        for (int s = 0; s < open_; ++s) out_.push_back(s);
        const auto cold = [&](int a, int b) {
            const float x = pair_of[(size_t) a] < 0 ? -1.0f : use_[(size_t) pair_of[(size_t) a]], y = pair_of[(size_t) b] < 0 ? -1.0f : use_[(size_t) pair_of[(size_t) b]];
            return x < y || (x == y && a < b);
        };
        std::sort(out_.begin(), out_.end(), cold);
        for (size_t i = 0; i < n; ++i) {
            size_t j = 0;   // the least used slot it fits in
            while (j < out_.size() && (out_[j] < 0 || cap[(size_t) out_[j]] < size[(size_t) in_[i]])) ++j;
            if (j == out_.size()) continue;
            const int s = out_[j], old = pair_of[(size_t) s];
            if (old >= 0 && use_[(size_t) in_[i]] < use_[(size_t) old] + margin) continue;
            out_[j] = -1;
            if (old >= 0) slot_of[(size_t) old] = -1;
            pair_of[(size_t) s] = in_[i];
            moving_.push_back({in_[i], s});
        }
        const float f = std::pow(fade, (float) rows);
        for (float& u : use_) u *= f;
        return moving_;
    }
private:
    std::vector<float> use_;
    int own_ = 0, open_ = 0;
    std::vector<Swap> moving_;
    std::vector<int> in_, out_;
};

}  // namespace strata::metal_engine
