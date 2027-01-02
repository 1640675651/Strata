// Standalone SYCL test. See docs/INTEL_ARC_WINDOWS_DECODE.md for the build command.
// Check both one-token Qwen4 plans against the unfused top-eight selection.
#include "qwen4_route_device.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>

namespace {
using namespace strata::kernels;

constexpr int capacity = 16;
constexpr int tests = 256 * 2 * 2;
constexpr int stride = 8;
struct Case {
    int32_t slot[256];
    unsigned long long offset[256];
    uint8_t table[256 * stride];
    alignas(8) int32_t plan[512];
    float logits[256], weights[8], reference_weights[8];
    int32_t ids[8], reference_ids[8];
    uint32_t error;
};

// The low byte chooses which of the top eight are resident. Bit 8 selects
// an offset table. Bit 9 makes all logits equal, exercising the tie rule.
int expert(int test, int rank) {
    return (test & 512) ? rank : (rank * 53 + 211) % 256;
}

void prepare(Case& c, int test) {
    std::memset(&c, 0xab, sizeof(c));
    c.error = 0;
    for (int e = 0; e < 256; ++e) {
        c.offset[e] = (255 - e) * stride;
        c.logits[e] = (test & 512) ? 0.f : -1.f;
        c.slot[e] = -1;
    }
    for (int j = 0; j < 8; ++j) {
        const int id = expert(test, j);
        if (!(test & 512)) c.logits[id] = 8.f - j;
        if (test & (1 << j)) c.slot[id] = (id * 71 + 19) % 256;
    }
}

bool matches(const Case& c, int test, bool allow_misses) {
    constexpr int start = 4;
    constexpr int dst = start + capacity + 1;
    constexpr int tok = dst + capacity;
    constexpr int ptr = (tok + capacity + 1) & ~1;
    constexpr int start2 = ptr + 4 * capacity;
    alignas(8) int32_t expected[512];
    std::memset(expected, 0xab, sizeof(expected));
    const bool reject = !allow_misses && (test & 255) != 255;
    int count = 0;
    for (int j = 0; j < 8; ++j) {
        const int id = expert(test, j);
        if (c.ids[j] != id || c.reference_ids[j] != id || !std::isfinite(c.weights[j]) ||
            std::memcmp(c.weights + j, c.reference_weights + j, sizeof(float))) return false;
        const int s = c.slot[id];
        if (s < 0 || reject) continue;
        const auto address = reinterpret_cast<unsigned long long>(
            c.table + ((test & 256) ? c.offset[s] : s * stride));
        std::memcpy(expected + ptr + 2 * count, &address, sizeof(address));
        expected[start + count] = count;
        expected[dst + count] = j;
        expected[tok + count] = 0;
        ++count;
    }
    if (!reject) expected[start + count] = expected[start2] = count;
    expected[0] = expected[1] = count;
    expected[2] = 0;
    return c.error == unsigned(reject) && std::memcmp(expected, c.plan, sizeof(expected)) == 0;
}

template<int Local, bool AllowMisses>
void check(sycl::queue& q, Case* cases) {
    for (int i = 0; i < tests; ++i) prepare(cases[i], i);
    q.parallel_for(sycl::nd_range<3>{{1, tests, 32}, {1, 1, 32}},
        [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
            auto& c = cases[it.get_group(1)];
            router_device::route_row<256, 8>(c.logits, c.reference_ids, c.reference_weights, it.get_local_id(2));
        });
    q.parallel_for(sycl::nd_range<3>{{1, tests, Local}, {1, 1, Local}},
        [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
            const int i = it.get_group(1);
            auto& c = cases[i];
            Qwen4RoutePlan plan{c.slot, c.table, (i & 256) ? c.offset : nullptr, stride, c.plan, capacity, &c.error};
            if (it.get_local_id(2) < 32)
                router_device::plan_one<AllowMisses>(c.logits, c.ids, c.weights, plan, it);
            sycl::group_barrier(it.get_group());
        });
    q.wait_and_throw();
    for (int i = 0; i < tests; ++i) {
        if (!matches(cases[i], i, AllowMisses)) {
            std::fprintf(stderr, "Failed at case %d, threads %d, CPU misses %d\n", i, Local, int(AllowMisses));
            throw std::runtime_error("Qwen4 route mismatch");
        }
    }
    std::printf("PASS %d plans, threads %d, CPU misses %d\n", tests, Local, int(AllowMisses));
}
}  // namespace

int main() try {
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    const auto name = q.get_device().get_info<sycl::info::device::name>();
    std::printf("Device %s\n", name.c_str());
    if (name.find("A770") == std::string::npos) throw std::runtime_error("select an A770");
    auto* cases = sycl::malloc_shared<Case>(tests, q);
    if (!cases) throw std::bad_alloc();
    try {
        check<32, false>(q, cases);
        check<256, false>(q, cases);
        check<32, true>(q, cases);
        check<256, true>(q, cases);
    } catch (...) {
        q.wait();
        sycl::free(cases, q);
        throw;
    }
    sycl::free(cases, q);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
