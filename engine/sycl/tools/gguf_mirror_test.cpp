// Run with python tools/test_sycl_gguf_mirror.py from the checkout root.
// Real positional reads, including Windows handle sharing, with a CPU allocator.
#ifdef NDEBUG
#undef NDEBUG
#endif
#define NOMINMAX
#include "strata/platform/posix_io_compat.hpp"
#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace std::chrono_literals;
using Bytes = std::vector<uint8_t>;
using Pairs = std::vector<std::pair<int64_t, int64_t>>;
constexpr int layers = 2, experts = 10, block = 65536, blob_size = 3 * block;
static int nalloc, fail_at, live, original[3];
static bool throwing, check_overlap;
static std::atomic<int> calls, independent, closes;
static std::string gpu;

namespace sycl {
namespace info::device { struct name {}; }
struct device {
    template<class T> std::string get_info() const { return gpu; }
};
struct queue { device get_device() const { return {}; } };
using exception = std::runtime_error;
void* malloc_host(size_t bytes, queue&) {
    ++nalloc;
    if (nalloc == 2) {
        if (check_overlap) {
            const auto t = std::chrono::steady_clock::now();
            while (!calls && std::chrono::steady_clock::now() - t < 5s) std::this_thread::sleep_for(1ms);
            assert(calls > 0);
        } else assert(!calls);
    }
    if (nalloc == fail_at) {
        if (throwing) throw exception("test driver allocation failure");
        return nullptr;
    }
    auto* p = std::malloc(bytes);
    assert(p);
    ++live;
    return p;
}
void free(void* p, queue&) { std::free(p); --live; }
}
namespace dpct {
sycl::queue& get_in_order_queue() { static sycl::queue q; return q; }
}
namespace strata {
enum class IntelGpuGen { Alchemist };
IntelGpuGen intel_gpu_gen(sycl::device) { return IntelGpuGen::Alchemist; }
namespace kernels::cpu {
struct Format { uint64_t up_off = block, down_off = 2 * block; };
struct Layout {
    uint64_t bytes[layers] = {blob_size, blob_size};
    Format fmt[layers];
    uint64_t gguf_off[layers * 3] = {0, 0, 0, experts * block, experts * block, experts * block};
};
Layout& expert_layout() { static Layout layout; return layout; }
}
namespace platform {
int64_t observed_pread(int fd, void* buf, size_t n, uint64_t off) {
    ++calls;
    if (fd != original[0] && fd != original[1] && fd != original[2]) ++independent;
    return posix_pread(fd, buf, n, off);
}
int observed_close(int fd) {
    for (int base : original) assert(base != fd);
    ++closes;
    return posix_close(fd);
}
}
}

namespace strata::core {
#include "worker.inc"
struct GgufExpertSource {
    int64_t n_layers_ = layers, n_expert_ = experts;
    uint64_t mirror_bytes_ = 0;
    std::vector<int> fds_{original[0], original[1], original[2]};
    std::vector<int> layer_fd_{0, 1, 2, 1, 2, 0};
    std::vector<uint8_t*> mirror_chunks_, mirror_ptr_;
    std::vector<const uint8_t*> layer_first_;
    ~GgufExpertSource() {
        for (auto* c : mirror_chunks_) sycl::free(c, dpct::get_in_order_queue());
    }
    int64_t mirror(const Pairs&, uint64_t, int, std::string&);
    bool pinned(int64_t, int64_t) const;
    const uint8_t* device_alias(int64_t, int64_t) const;
    bool read_into(int64_t, int64_t, uint8_t*, size_t) const;
#include "batch.inc"
};
#define posix_pread observed_pread
#define posix_close observed_close
#include "methods.inc"
#undef posix_close
#undef posix_pread
}

static uint8_t value(int role, int index, int k) { return uint8_t(79 * role + 7 * index + k); }
static int make_input(int role) {
    // The launcher gives this process its own empty temporary working directory.
    const auto name = "mirror-" + std::to_string(role) + ".bin";
#if defined(_WIN32)
    // Force ReOpenFile to fail on one shard. Its reads must use the original handle.
    DWORD sharing = role == 2 ? 0 : FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
    HANDLE file = CreateFileA(name.c_str(), GENERIC_READ | GENERIC_WRITE, sharing, nullptr, CREATE_NEW,
                              FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE, nullptr);
    assert(file != INVALID_HANDLE_VALUE);
#else
    const int fd = ::open(name.c_str(), O_RDWR | O_CREAT | O_EXCL, 0600);
    assert(fd >= 0 && ::unlink(name.c_str()) == 0);
#endif
    Bytes b(block);
    for (int i = 0; i < layers * experts; ++i) {
        for (int j = 0; j < block; ++j) b[j] = value(role, i, j);
#if defined(_WIN32)
        DWORD written = 0;
        assert(WriteFile(file, b.data(), block, &written, nullptr) && written == block);
#else
        assert(::write(fd, b.data(), block) == block);
#endif
    }
#if defined(_WIN32)
    const int fd = _open_osfhandle(reinterpret_cast<intptr_t>(file), _O_RDONLY | _O_BINARY | _O_NOINHERIT);
    assert(fd >= 0);
#endif
    return fd;
}

static void set_env(const char* name, const char* value) {
#if defined(_WIN32)
    assert(_putenv_s(name, value) == 0);
#else
    assert(::setenv(name, value, 1) == 0);
#endif
}

static void reset() { nalloc = 0; independent = 0; calls = 0; closes = 0; }
static void trial(const char* overlap, const char* readers, const char* device, int fail, bool ex, int expected) {
    gpu = device;
    set_env("STRATA_A770_MIRROR_PIPELINE", overlap);
    set_env("STRATA_STAGER_PRIVATE_READS", readers);
#if defined(_WIN32)
    check_overlap = gpu == "A770" && std::string(overlap) == "1";
    const bool check_private = gpu == "A770" && std::string(readers) == "1";
#else
    check_overlap = false;
    const bool check_private = false;
#endif
    fail_at = fail;
    throwing = ex;
    strata::core::GgufExpertSource source;
    std::string err;
    Pairs pairs{{-1, 1}, {1, experts}};
    for (int i = 0; i < layers * experts; ++i) pairs.emplace_back(i / experts, i % experts);
    reset();
    const auto got = source.mirror(pairs, UINT64_MAX, 4, err);
    assert(got == expected);
    if (expected < 0) {
        assert(!err.empty() && !live && source.mirror_ptr_.empty());
        return;
    }
    assert(err.empty() && source.mirror_bytes_ == got * blob_size);
    assert(calls == 3 * got && independent == (check_private ? 2 * got : 0));
    // Each active worker opens the two shareable files at most once.
    assert(check_private ? (closes >= 2 && closes <= 8) : closes == 0);
    for (int i = 0; i < layers * experts; ++i) {
        const int l = i / experts, e = i % experts;
        assert(source.pinned(l, e) == (i < got));
        if (i >= got) continue;
        const auto* ptr = source.device_alias(l, e);
        assert(ptr);
        for (int r = 0; r < 3; ++r)
            for (int k = 0; k < block; ++k)
                assert(ptr[block * r + k] == value((r + l) % 3, i, k));
    }
    // A failed replacement must leave the old mirror intact.
    auto previous = source.mirror_ptr_;
    const int old_live = live;
    auto& offset = strata::kernels::cpu::expert_layout().gguf_off[0];
    offset = 1ull << 40;
    fail_at = 0;
    reset();
    assert(source.mirror(pairs, UINT64_MAX, 3, err) == -1 && !err.empty());
    offset = 0;
    assert(source.mirror_ptr_ == previous && live == old_live);
    reset();
    assert(source.mirror(pairs, 3 * blob_size + 8, 0, err) == 3 && err.empty() && live == 1);
    assert(source.pinned(0, 2) && !source.pinned(0, 3));
}
int main() {
    set_env("STRATA_USM_HOST_CHUNK_MIB", "1");
    set_env("STRATA_USM_HOST_CAP_MIB", "");
    set_env("STRATA_MIRROR_DROP_CACHE", "");
    for (int i = 0; i < 3; ++i) original[i] = make_input(i);
    for (auto a : {"0", "1"}) for (auto b : {"0", "1"}) {
        trial(a, b, "A770", 0, false, 20);
        trial(a, b, "A770", 1, true, -1);
        trial(a, b, "A770", 2, false, 5);
        trial(a, b, "A770", 3, true, 10);
    }
    trial("1", "1", "A750", 0, false, 20);
    trial("10", "1x", "A770", 0, false, 20);
    assert(live == 0);
    for (int fd : original) assert(strata::platform::posix_close(fd) == 0);
    std::puts("PASS: mirror bytes, platform and device gates, allocation limits, failures and cleanup.");
}
