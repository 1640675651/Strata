// Synchronize each layer with CPU experts while replaying a single in-order graph.
// The verifier owns these events. All its window sizes reuse them serially.
#pragma once
#include <algorithm>
#include <cstdio>
#include <chrono>
#include <mutex>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#include <sycl/sycl.hpp>

#if defined(STRATA_SYCL_A770_EVENTS)
#include <level_zero/ze_api.h>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#endif

namespace strata::core {

// A valid transfer checksum can still describe a non-finite activation. Check
// the FP32 exponent bits so fast-math cannot optimize the check away.
inline bool a770_finite(const float* values, size_t count) {
    uint32_t invalid = 0;
    for (size_t i = 0; i < count; ++i) {
        uint32_t bits;
        std::memcpy(&bits, values + i, sizeof(bits));
        invalid |= ((bits & 0x7f800000u) == 0x7f800000u);
    }
    return invalid == 0;
}

inline bool a770_valid_route(const float* input, size_t width, const int32_t* ids,
                            const float* weights, size_t tokens, size_t k, int64_t experts) {
    if (!a770_finite(weights, tokens * k) || !a770_finite(input, width)) return false;
    for (size_t t = 0; t < tokens; ++t) {
        // Qwen4 selects a softmax over k experts. Underflow can round an
        // individual weight to zero, but a whole row cannot be zero.
        bool positive = false;
        for (size_t i = t * k; i < (t + 1) * k; ++i) {
            if (ids[i] < 0 || ids[i] >= experts || weights[i] < 0) return false;
            positive |= weights[i] > 0;
        }
        if (!positive) return false;
    }
    return true;
}

#if defined(STRATA_SYCL_A770_EVENTS)
class A770Events {
    static constexpr auto backend = sycl::backend::ext_oneapi_level_zero;
    ze_event_pool_handle_t pool_ = nullptr;
    std::vector<ze_event_handle_t> ready_, merged_;
    std::vector<int> status_;
    size_t next_ = 0;
    bool failed_ = false;
    std::mutex gate_;  // Serialize reset and publish with emergency release by the watchdog.

    static void check(ze_result_t rc, const char* op) {
        if (rc != ZE_RESULT_SUCCESS)
            throw std::runtime_error(std::string("A770 event ") + op + " failed (" +
                                     std::to_string(static_cast<unsigned>(rc)) + ")");
    }

public:
    A770Events() = default;
    A770Events(const A770Events&) = delete;
    A770Events& operator=(const A770Events&) = delete;
    ~A770Events() {
        for (auto e : ready_) if (e) zeEventDestroy(e);
        for (auto e : merged_) if (e) zeEventDestroy(e);
        if (pool_) zeEventPoolDestroy(pool_);
    }

    void init(sycl::queue& queue, size_t n) {
        const auto device = queue.get_device();
        if (!queue.is_in_order() || queue.get_backend() != backend ||
            device.get_info<sycl::info::device::name>().find("A770") == std::string::npos)
            throw std::runtime_error("A770 events require an in-order Level Zero queue on the A770");
        auto context = sycl::get_native<backend>(queue.get_context());
        auto dev = sycl::get_native<backend>(device);
        ready_.resize(n);
        merged_.resize(n);
        status_.resize(2 * n);
        ze_event_pool_desc_t pd{ZE_STRUCTURE_TYPE_EVENT_POOL_DESC, nullptr,
                                ZE_EVENT_POOL_FLAG_HOST_VISIBLE, static_cast<uint32_t>(2 * n)};
        check(zeEventPoolCreate(context, &pd, 1, &dev, &pool_), "pool creation");
        for (uint32_t i = 0; i < 2 * n; ++i) {
            ze_event_desc_t desc{ZE_STRUCTURE_TYPE_EVENT_DESC, nullptr, i,
                                 ZE_EVENT_SCOPE_FLAG_HOST, ZE_EVENT_SCOPE_FLAG_HOST};
            auto& event = (i % 2 == 0 ? ready_ : merged_)[i / 2];
            check(zeEventCreate(pool_, &desc, &event), "creation");
        }
        next_ = n;
    }

    void capturing() { std::fill(status_.begin(), status_.end(), -1); }
    bool recorded() const {
        return std::all_of(status_.begin(), status_.end(), [](int rc) { return rc == ZE_RESULT_SUCCESS; });
    }
    // During graph construction, signal when the route is visible to the host.
    // Wait only after the GPU finishes its share, just before consuming CPU rows.
    void record(sycl::queue& q, size_t index, bool route) {
        auto event = (route ? ready_ : merged_).at(index);
        int* rc = &status_.at(2 * index + (route ? 0 : 1));
        q.submit([=](sycl::handler& h) {
            h.ext_codeplay_enqueue_native_command([=](sycl::interop_handle ih) {
                auto list = ih.ext_codeplay_get_native_graph<backend>();
                auto e = event;
                *rc = static_cast<int>(route ? zeCommandListAppendBarrier(list, e, 0, nullptr)
                                             : zeCommandListAppendBarrier(list, nullptr, 1, &e));
            });
        });
    }
    // The preceding graph and the placement check have both drained before reset.
    void begin() {
        std::lock_guard<std::mutex> guard(gate_);
        if (failed_ || next_ != ready_.size()) throw std::runtime_error("invalid A770 replay state");
        for (auto e : ready_) check(zeEventHostReset(e), "reset route");
        for (auto e : merged_) check(zeEventHostReset(e), "reset merge");
        next_ = 0;
    }
    void wait_route(size_t i) {
        {
            std::lock_guard<std::mutex> guard(gate_);
            if (failed_ || i != next_) throw std::runtime_error("A770 layer out of order or cancelled");
        }
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
        auto event = ready_.at(i);
        for (unsigned poll = 0; ; ++poll) {
            const auto rc = zeEventQueryStatus(event);
            if (rc == ZE_RESULT_SUCCESS) return;
            if (rc != ZE_RESULT_NOT_READY) check(rc, "query route");
            if ((poll & 255u) == 0 && std::chrono::steady_clock::now() >= deadline)
                throw std::runtime_error("A770 route timeout at layer " + std::to_string(i));
            __builtin_ia32_pause();
        }
    }
    void publish() {
        std::lock_guard<std::mutex> guard(gate_);
        if (failed_) throw std::runtime_error("A770 event replay cancelled");
        check(zeEventHostSignal(merged_.at(next_)), "signal merge");
        ++next_;
    }
    // Reject the window permanently, but let the graph drain even on CPU failure.
    bool cancel() {
        std::lock_guard<std::mutex> guard(gate_);
        failed_ = true;
        bool ok = true;
        // Keep releasing later waits even if one signal failed (e.g. a lost device).
        for (size_t i = next_; i < merged_.size(); ++i)
            if (zeEventHostSignal(merged_[i]) != ZE_RESULT_SUCCESS) ok = false;
        if (ok) next_ = merged_.size();
        return ok;
    }
};
#else
// No new SDK dependency for builds without native graph callbacks.
class A770Events {
public:
    void init(sycl::queue&, size_t) { throw std::runtime_error("build with STRATA_SYCL_A770_EVENTS=ON"); }
    void capturing() {}
    bool recorded() const { return false; }
    void record(sycl::queue&, size_t, bool) {}
    void begin() {}
    void wait_route(size_t) {}
    void publish() {}
    bool cancel() { return true; }
};
#endif
} // namespace strata::core
