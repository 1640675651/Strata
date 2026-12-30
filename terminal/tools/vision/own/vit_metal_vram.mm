// tools/vision/own/vit_metal_vram.mm - see vit_metal_vram.h.  The maths of vit_metal.mm with float32 inputs of every product (K and the scores in F16) and the
// kernels of vit_metal_vram.metal.
//
// The memory of a picture (1,024 tokens: ~180 MB): the work buffers, and room for two layers' weights (30 MB each).  A second queue copies layer i + 1 from the
// mapped file while the GPU computes layer i; two events order them.  Nothing waits on the host before the last command buffer.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "vit_metal_src.h"     // generated at build time
#include "vit_metal_vram.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace strata_vit {

namespace {

id<MTLDevice> own_memory_gpu() {
    id<MTLDevice> d = MTLCreateSystemDefaultDevice();
    if (!d || [d hasUnifiedMemory] || [d isLowPower]) {      // the default one of a Mac with two GPUs may be the processor's
        d = nil;
        for (id<MTLDevice> x in MTLCopyAllDevices()) if (![x isLowPower] && ![x hasUnifiedMemory] && ![x isRemovable]) d = x;
    }
    return d;
}
double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct VmArgs { uint32_t rows, in, out, ldy; };
struct VmRope { int32_t row0, nbx, heads, hd, Np; float theta_scale, qscale; };
struct VmAtt { uint32_t N, Np, qc, q0, hd, heads; };
struct PatchPostArgs { int32_t G, pw, ph, nbx, D; };
struct NormArgs { int32_t D, kind; float eps; };
struct EltArgs { uint64_t n; int32_t kind; int32_t D; };

struct Part { uint64_t file = 0, bytes = 0, at = 0; const char* fn = nullptr; int in = 0, out = 0; };    // a tensor: where in the file, where in its room on the card
struct Layer { Part ln1_w, ln1_b, ln2_w, ln2_b, qkv, qkv_b, o, o_b, up, up_b, down, down_b; };
struct BO { id<MTLBuffer> b; size_t off; };
constexpr size_t kAlign = 256;
size_t up_to(size_t n, size_t a) { return (n + a - 1) / a * a; }

}  // namespace

struct VitVramImpl {
    VitGeometry g;
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil, copies = nil;
    id<MTLLibrary> lib = nil;
    std::map<std::string, id<MTLComputePipelineState>> pipes;
    id<MTLCommandBuffer> cb = nil;
    id<MTLComputeCommandEncoder> enc = nil;
    id<MTLFence> turn = nil;                       // one encoder of `queue` behind the other: the picture's memory is untracked
    NSMutableArray<id<MTLCommandBuffer>>* sent = nil;
    std::string fail;
    size_t most = 0;

    void* map = nullptr;
    size_t map_bytes = 0;
    std::vector<Layer> layers;
    Part post_w, post_b, mm0, mm0_b, mm2, mm2_b;
    size_t layer_bytes = 0, merger_bytes = 0;
    std::vector<float> head;                       // patch weights (the two taps summed), patch bias, position table
    size_t head_bias = 0, head_pos = 0;            // in floats

    ~VitVramImpl() {
        if (enc) [enc endEncoding];
        if (map) munmap(map, map_bytes);
    }

    bool part(Part& p, const Gguf& gg, const std::string& name, size_t& at, bool matrix, std::string& err) {
        const GgufTensorInfo* t = gg.tensor(name);
        if (!t || (matrix && t->ne.size() != 2)) { err = "the mmproj file lacks the " + std::string(matrix ? "matrix " : "tensor ") + name; return false; }
        const char* fn = t->type == GT_BF16 ? "vm_gemm_bf16" : t->type == GT_F16 ? "vm_gemm_f16" : t->type == GT_F32 ? "vm_gemm_f32" : nullptr;
        if (!fn || (!matrix && t->type != GT_F32)) { err = name + " has a type this Mac's GPU reader does not read (the CPU reader does)"; return false; }
        p.file = gg.data_start() + t->offset;
        p.bytes = t->nbytes;
        p.at = at;
        p.fn = fn;
        at = up_to(at + p.bytes, kAlign);
        if (matrix) { p.in = (int) t->ne[0]; p.out = (int) t->ne[1]; }
        if (p.file % 4 != 0 || p.bytes % 4 != 0 || p.in % 16 != 0) { err = name + " has a shape this Mac's GPU reader does not read (the CPU reader does)"; return false; }
        return true;
    }

    bool pipeline(const char* fn) {
        id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:fn]];
        NSError* e = nil;
        id<MTLComputePipelineState> p = f ? [dev newComputePipelineStateWithFunction:f error:&e] : nil;
        pipes[fn] = p;
        return p != nil && [p threadExecutionWidth] == 32 && [p maxTotalThreadsPerThreadgroup] >= 256;
    }
    void go(const char* fn, std::initializer_list<BO> bufs, const void* args, size_t bytes, MTLSize grid, NSUInteger threads) {
        if (!cb) cb = [queue commandBuffer];
        if (!enc) { enc = [cb computeCommandEncoder]; [enc waitForFence:turn]; }      // serial dispatch: each dispatch sees the previous one's writes
        [enc setComputePipelineState:pipes[fn]];
        NSUInteger i = 0;
        for (const BO& b : bufs) [enc setBuffer:b.b offset:b.off atIndex:i++];
        [enc setBytes:args length:bytes atIndex:15];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    }
    void end() { if (enc) { [enc updateFence:turn]; [enc endEncoding]; enc = nil; } }
    // sends what is encoded, with a signal behind it
    void split(id<MTLEvent> done = nil, uint64_t value = 0) {
        end();
        if (done) { if (!cb) cb = [queue commandBuffer]; [cb encodeSignalEvent:done value:value]; }
        if (cb) { [cb commit]; [sent addObject:cb]; cb = nil; }
    }
    void after(id<MTLEvent> e, uint64_t value) {
        split();
        cb = [queue commandBuffer];
        [cb encodeWaitForEvent:e value:value];
    }
    void gemm(const Part& w, BO room, BO x, int rows, BO y) {
        const VmArgs a{(uint32_t) rows, (uint32_t) w.in, (uint32_t) w.out, (uint32_t) w.out};
        go(w.fn, {x, {room.b, room.off + w.at}, y}, &a, sizeof a, MTLSizeMake((w.out + 63) / 64, (rows + 63) / 64, 1), 256);
    }
};

VitVram::VitVram() : impl_(new VitVramImpl()) {}
VitVram::~VitVram() = default;
size_t VitVram::device_bytes() const { return impl_->most; }
bool VitVram::wanted() {
    @autoreleasepool {
        id<MTLDevice> d = MTLCreateSystemDefaultDevice();
        return !(d && [d hasUnifiedMemory] && ![d isLowPower]) && own_memory_gpu() != nil;
    }
}

bool VitVram::load(const Gguf& gg, const VitGeometry& g, std::string& err) {
    @autoreleasepool {
        VitVramImpl& m = *impl_;
        m.g = g;
        if (g.head_dim % 8 != 0) { err = "this head size is not handled by this Mac's GPU attention kernels"; return false; }
        m.dev = own_memory_gpu();
        if (!m.dev) { err = "no Metal GPU with its own memory"; return false; }
        m.queue = [m.dev newCommandQueue];
        m.copies = [m.dev newCommandQueue];
        MTLCompileOptions* o = [MTLCompileOptions new];
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        o.fastMathEnabled = NO;
#pragma clang diagnostic pop
        o.preprocessorMacros = @{@"VIT_NO_SIMDGROUP_MATRIX" : @1};
        NSError* e = nil;
        m.lib = [m.dev newLibraryWithSource:[[NSString stringWithUTF8String:kVitMetalSrc] stringByAppendingString:[NSString stringWithUTF8String:kVitMetalVramSrc]] options:o error:&e];
        if (!m.lib) { err = std::string("the Metal kernels do not compile: ") + (e ? [[e localizedDescription] UTF8String] : "unknown"); return false; }
        for (const char* fn : {"vm_gemm_f32", "vm_gemm_f16", "vm_gemm_bf16", "vm_qkv_rope", "vm_scores", "vm_softmax", "vm_values", "vk_patch_post", "vk_layernorm", "vk_add_bias_res",
                               "vk_bias_gelu_cast", "vk_add_bias"})
            if (!m.pipeline(fn)) { err = std::string("the kernel ") + fn + " does not run on " + [[m.dev name] UTF8String]; return false; }

        // where everything is
        m.layers.assign((size_t) g.layers, Layer{});
        for (int il = 0; il < g.layers; ++il) {
            Layer& L = m.layers[(size_t) il];
            const std::string p = "v.blk." + std::to_string(il) + ".";
            size_t at = 0;
            if (!m.part(L.ln1_w, gg, p + "ln1.weight", at, false, err) || !m.part(L.ln1_b, gg, p + "ln1.bias", at, false, err) ||
                !m.part(L.ln2_w, gg, p + "ln2.weight", at, false, err) || !m.part(L.ln2_b, gg, p + "ln2.bias", at, false, err) ||
                !m.part(L.qkv, gg, p + "attn_qkv.weight", at, true, err) || !m.part(L.qkv_b, gg, p + "attn_qkv.bias", at, false, err) ||
                !m.part(L.o, gg, p + "attn_out.weight", at, true, err) || !m.part(L.o_b, gg, p + "attn_out.bias", at, false, err) ||
                !m.part(L.up, gg, p + "ffn_up.weight", at, true, err) || !m.part(L.up_b, gg, p + "ffn_up.bias", at, false, err) ||
                !m.part(L.down, gg, p + "ffn_down.weight", at, true, err) || !m.part(L.down_b, gg, p + "ffn_down.bias", at, false, err))
                return false;
            m.layer_bytes = std::max(m.layer_bytes, at);
        }
        size_t at = 0;
        if (!m.part(m.post_w, gg, "v.post_ln.weight", at, false, err) || !m.part(m.post_b, gg, "v.post_ln.bias", at, false, err) || !m.part(m.mm0, gg, "mm.0.weight", at, true, err) ||
            !m.part(m.mm0_b, gg, "mm.0.bias", at, false, err) || !m.part(m.mm2, gg, "mm.2.weight", at, true, err) || !m.part(m.mm2_b, gg, "mm.2.bias", at, false, err))
            return false;
        m.merger_bytes = at;

        // the small tables in front: kept in float32
        std::vector<float> w[2], b, pos;
        for (int t = 0; t < g.patch_taps && t < 2; ++t) {
            const std::string name = t ? "v.patch_embd.weight.1" : "v.patch_embd.weight";
            const GgufTensorInfo* i = gg.tensor(name);
            if (!i) { err = "the mmproj file lacks " + name; return false; }
            w[t].resize((size_t) i->nelem());
            if (!gg.read_f32(*i, w[t].data(), err)) return false;
        }
        if (!w[1].empty() && w[1].size() != w[0].size()) { err = "the mmproj file's two patch weights differ in size"; return false; }
        for (size_t i = 0; i < w[1].size(); ++i) w[0][i] += w[1][i];
        for (auto [name, v] : {std::make_pair("v.patch_embd.bias", &b), std::make_pair("v.position_embd.weight", &pos)}) {
            const GgufTensorInfo* i = gg.tensor(name);
            if (!i) { err = std::string("the mmproj file lacks ") + name; return false; }
            v->resize((size_t) i->nelem());
            if (!gg.read_f32(*i, v->data(), err)) return false;
        }
        m.head = w[0];
        m.head.resize(up_to(m.head.size(), 64));
        m.head_bias = m.head.size();
        m.head.insert(m.head.end(), b.begin(), b.end());
        m.head.resize(up_to(m.head.size(), 64));
        m.head_pos = m.head.size();
        m.head.insert(m.head.end(), pos.begin(), pos.end());

        const int fd = open(gg.path().c_str(), O_RDONLY);
        if (fd < 0) { err = "cannot open " + gg.path(); return false; }
        const size_t page = (size_t) getpagesize();
        m.map_bytes = up_to((size_t) gg.file_size(), page);
        m.map = mmap(nullptr, m.map_bytes, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (m.map == MAP_FAILED) { m.map = nullptr; err = "cannot map " + gg.path(); return false; }
        madvise(m.map, m.map_bytes, MADV_WILLNEED);
        if (m.map_bytes > [m.dev maxBufferLength]) { err = "the mmproj file is larger than a buffer of this GPU"; return false; }
        std::fprintf(stderr, "strata-vision: Metal tower on %s: a layer's weights (%.0f MB) at a time, no memory of the card between pictures\n", [[m.dev name] UTF8String],
                     (double) m.layer_bytes / 1e6);
        return true;
    }
}

bool VitVram::encode(const PreparedImage& img, std::vector<float>& rows, int& nx, int& ny, std::string& err) {
    @autoreleasepool {
        VitVramImpl& m = *impl_;
        const VitGeometry& g = m.g;
        if (m.layers.empty()) { err = "the tower is not loaded"; return false; }
        if (img.w <= 0 || img.h <= 0 || img.w % g.align() != 0 || img.h % g.align() != 0) { err = "the picture size is not a multiple of patch * merge"; return false; }
        const double t0 = now_ms();
        const int P = g.patch, D = g.width, H = g.heads, HD = g.head_dim, K0 = 3 * P * P;
        const int pw = img.w / P, ph = img.h / P, N = pw * ph, nbx = pw / 2, Np = (int) up_to((size_t) N, 32), M = N / 4;
        nx = pw / 2;
        ny = ph / 2;
        const size_t R = 512, sN = (size_t) N, sNp = (size_t) Np, sD = (size_t) D;
        // the queries of an attention chunk: ~8M scores
        const int QC = std::min(Np, std::max(32, (int) (((size_t) 8 << 20) / ((size_t) H * sNp) / 32 * 32)));
        const size_t head_bytes = m.head.size() * 4;

        // the picture's memory: one block, given back when this returns
        size_t total = 0;
        const auto room = [&](size_t bytes) { const size_t at = total; total = up_to(total + bytes, kAlign); return at; };
        const size_t a_x = room(sNp * sD * 4), a_q = room(sNp * sD * 4), a_k = room(sNp * sD * 2), a_v = room(sNp * sD * 4);
        const size_t a_c = room(std::max({sNp * sD, sN * (size_t) K0, (size_t) M * (size_t) g.out_dim}) * 4);      // context; the patch matrix; the rows at the end
        const size_t a_s = room(std::max((size_t) H * (size_t) QC * sNp * 2, head_bytes));                          // scores; the tables in front
        const size_t a_i = room(R * sD * 4), a_h = room(R * (size_t) std::max({g.ffn, 3 * D, g.merger_hidden / 4}) * 4);
        const size_t a_y = room(R * (size_t) std::max({g.ffn, 3 * D, g.merger_hidden / 4}) * 4);
        const size_t a_w = room(std::max(2 * m.layer_bytes, m.merger_bytes));
        // (untracked: the two queues are ordered by events)
        id<MTLBuffer> V = [m.dev newBufferWithLength:total options:MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked];
        id<MTLBuffer> file = [m.dev newBufferWithBytesNoCopy:m.map length:m.map_bytes options:MTLResourceStorageModeShared deallocator:nil];
        id<MTLBuffer> front = [m.dev newBufferWithLength:sN * (size_t) K0 * 4 + head_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> out = [m.dev newBufferWithLength:(size_t) M * (size_t) g.out_dim * 4 options:MTLResourceStorageModeShared];
        if (!V || !file || !front || !out) { err = "GPU memory: no room for a picture of " + std::to_string(M) + " tokens (" + std::to_string(total >> 20) + " MiB)"; return false; }
        m.most = std::max(m.most, total);
        const auto B = [&](size_t at, size_t off = 0) { return BO{V, at + off}; };
        {   // the patch matrix [N][K0], channel-major per patch, tokens in 2x2-merge order
            float* pm = (float*) [front contents];
            const size_t plane = (size_t) img.w * img.h;
            for (int t = 0; t < N; ++t) {
                const int b = t / 4, r = t % 4, py = 2 * (b / nbx) + r / 2, px = 2 * (b % nbx) + r % 2;
                float* a = pm + (size_t) t * K0;
                for (int c = 0; c < 3; ++c)
                    for (int ky = 0; ky < P; ++ky)
                        std::memcpy(a + (size_t) c * P * P + (size_t) ky * P, &img.chw[c * plane + (size_t) (py * P + ky) * img.w + (size_t) px * P], (size_t) P * sizeof(float));
            }
            std::memcpy(pm + sN * (size_t) K0, m.head.data(), head_bytes);
        }
        const double t1 = now_ms();

        // copied: 1 = the front, 2 + i = layer i, 2 + layers = the merger.  computed: 1 + i = layer i
        id<MTLEvent> copied = [m.dev newEvent], computed = [m.dev newEvent];
        m.sent = [NSMutableArray new];
        m.turn = [m.dev newFence];
        const int nl = g.layers;
        const auto copy = [&](uint64_t behind, uint64_t value, void (^what)(id<MTLBlitCommandEncoder>)) {
            id<MTLCommandBuffer> c = [m.copies commandBuffer];
            if (behind) [c encodeWaitForEvent:computed value:behind];
            id<MTLBlitCommandEncoder> e = [c blitCommandEncoder];
            what(e);
            [e endEncoding];
            [c encodeSignalEvent:copied value:value];
            [c commit];
            [m.sent addObject:c];
        };
        const auto fetch = [&](id<MTLBlitCommandEncoder> e, const Part& p, size_t to) { [e copyFromBuffer:file sourceOffset:p.file toBuffer:V destinationOffset:to + p.at size:p.bytes]; };
        const auto fetch_layer = [&](int i) {
            const Layer& L = m.layers[(size_t) i];
            const size_t to = a_w + (size_t) (i % 2) * m.layer_bytes;
            copy(i >= 2 ? (uint64_t) i - 1 : 0, (uint64_t) i + 2, ^(id<MTLBlitCommandEncoder> e) {
                for (const Part* p : {&L.ln1_w, &L.ln1_b, &L.ln2_w, &L.ln2_b, &L.qkv, &L.qkv_b, &L.o, &L.o_b, &L.up, &L.up_b, &L.down, &L.down_b}) fetch(e, *p, to);
            });
        };
        copy(0, 1, ^(id<MTLBlitCommandEncoder> e) {
            [e copyFromBuffer:front sourceOffset:0 toBuffer:V destinationOffset:a_c size:sN * (size_t) K0 * 4];
            [e copyFromBuffer:front sourceOffset:sN * (size_t) K0 * 4 toBuffer:V destinationOffset:a_s size:head_bytes];
            [e fillBuffer:V range:NSMakeRange(a_q, a_c - a_q) value:0];      // what lies behind the last token
        });
        fetch_layer(0);
        if (nl > 1) fetch_layer(1);

        m.after(copied, 1);
        {
            const VmArgs a{(uint32_t) N, (uint32_t) K0, (uint32_t) D, (uint32_t) D};
            m.go("vm_gemm_f32", {B(a_c), B(a_s), B(a_x)}, &a, sizeof a, MTLSizeMake((D + 63) / 64, (N + 63) / 64, 1), 256);
            const PatchPostArgs p{g.pos_grid, pw, ph, nbx, D};
            m.go("vk_patch_post", {B(a_x), B(a_s, m.head_bias * 4), B(a_s, m.head_pos * 4)}, &p, sizeof p, MTLSizeMake(N, 1, 1), 256);
        }
        const float theta_scale = std::pow(g.rope_theta, -2.0f / (float) (HD / 2)), kq_scale = 1.0f / std::sqrt((float) HD);
        const NormArgs na{D, 0, g.eps};
        const EltArgs res{0, 0, D};
        for (int il = 0; il < nl; ++il) {
            const Layer& L = m.layers[(size_t) il];
            const BO w = B(a_w, (size_t) (il % 2) * m.layer_bytes);
            const auto W = [&](const Part& p) { return BO{V, w.off + p.at}; };
            m.after(copied, (uint64_t) il + 2);
            for (size_t r0 = 0; r0 < sN; r0 += R) {
                const int n = (int) std::min(R, sN - r0);
                m.go("vk_layernorm", {B(a_x, r0 * sD * 4), W(L.ln1_w), W(L.ln1_b), B(a_i)}, &na, sizeof na, MTLSizeMake(n, 1, 1), 256);
                m.gemm(L.qkv, w, B(a_i), n, B(a_y));
                const VmRope ra{(int32_t) r0, nbx, H, HD, Np, theta_scale, kq_scale};
                m.go("vm_qkv_rope", {B(a_y), W(L.qkv_b), B(a_q), B(a_k), B(a_v)}, &ra, sizeof ra, MTLSizeMake(n, 1, 1), 256);
            }
            double work = 0;
            for (int q0 = 0; q0 < Np; q0 += QC) {
                const int qc = std::min(QC, Np - q0);
                const VmAtt a{(uint32_t) N, (uint32_t) Np, (uint32_t) qc, (uint32_t) q0, (uint32_t) HD, (uint32_t) H};
                m.go("vm_scores", {B(a_q), B(a_k), B(a_s)}, &a, sizeof a, MTLSizeMake((Np + 127) / 128, qc / 8, H), 32);
                m.go("vm_softmax", {B(a_s)}, &a, sizeof a, MTLSizeMake(qc / 32, H, 1), 256);
                m.go("vm_values", {B(a_s), B(a_v), B(a_c)}, &a, sizeof a, MTLSizeMake((qc + 127) / 128, HD / 8, H), 32);
                if ((work += 2.0 * D * Np * qc) > 1e11 && q0 + QC < Np) { m.split(); work = 0; }      // no command buffer long enough for the system to cut it short
            }
            for (size_t r0 = 0; r0 < sN; r0 += R) {
                const int n = (int) std::min(R, sN - r0);
                m.gemm(L.o, w, B(a_c, r0 * sD * 4), n, B(a_y));
                m.go("vk_add_bias_res", {B(a_x, r0 * sD * 4), B(a_y), W(L.o_b)}, &res, sizeof res, MTLSizeMake(n, 1, 1), 256);
                m.go("vk_layernorm", {B(a_x, r0 * sD * 4), W(L.ln2_w), W(L.ln2_b), B(a_i)}, &na, sizeof na, MTLSizeMake(n, 1, 1), 256);
                m.gemm(L.up, w, B(a_i), n, B(a_y));
                const EltArgs ga{0, 0, g.ffn};
                m.go("vk_bias_gelu_cast", {B(a_y), W(L.up_b), B(a_h)}, &ga, sizeof ga, MTLSizeMake(n, 1, 1), 256);
                m.gemm(L.down, w, B(a_h), n, B(a_y));
                m.go("vk_add_bias_res", {B(a_x, r0 * sD * 4), B(a_y), W(L.down_b)}, &res, sizeof res, MTLSizeMake(n, 1, 1), 256);
            }
            m.split(computed, (uint64_t) il + 1);
            if (il + 2 < nl) fetch_layer(il + 2);
        }
        // the merger, on rows of 4 patches; its output goes where the context was
        copy((uint64_t) nl, (uint64_t) nl + 2, ^(id<MTLBlitCommandEncoder> e) {
            for (const Part* p : {&m.post_w, &m.post_b, &m.mm0, &m.mm0_b, &m.mm2, &m.mm2_b}) fetch(e, *p, a_w);
        });
        m.after(copied, (uint64_t) nl + 2);
        const BO w = B(a_w);
        const auto W = [&](const Part& p) { return BO{V, a_w + p.at}; };
        for (size_t r0 = 0; r0 < (size_t) M; r0 += R / 4) {
            const int n = (int) std::min(R / 4, (size_t) M - r0);
            const EltArgs ga{0, 0, g.merger_hidden}, ba{0, 0, g.out_dim};
            m.go("vk_layernorm", {B(a_x, r0 * 4 * sD * 4), W(m.post_w), W(m.post_b), B(a_i)}, &na, sizeof na, MTLSizeMake((size_t) n * 4, 1, 1), 256);
            m.gemm(m.mm0, w, B(a_i), n, B(a_y));
            m.go("vk_bias_gelu_cast", {B(a_y), W(m.mm0_b), B(a_h)}, &ga, sizeof ga, MTLSizeMake(n, 1, 1), 256);
            m.gemm(m.mm2, w, B(a_h), n, B(a_c, r0 * (size_t) g.out_dim * 4));
            m.go("vk_add_bias", {B(a_c, r0 * (size_t) g.out_dim * 4), W(m.mm2_b)}, &ba, sizeof ba, MTLSizeMake(n, 1, 1), 256);
        }
        m.end();
        {
            id<MTLBlitCommandEncoder> e = [m.cb blitCommandEncoder];
            [e waitForFence:m.turn];
            [e copyFromBuffer:V sourceOffset:a_c toBuffer:out destinationOffset:0 size:(size_t) M * (size_t) g.out_dim * 4];
            [e endEncoding];
        }
        m.split();
        bool ok = true;
        double busy = 0, first = 0, last = 0;
        for (id<MTLCommandBuffer> c in m.sent) {
            [c waitUntilCompleted];
            if ([c status] != MTLCommandBufferStatusCompleted && ok) {
                ok = false;
                err = std::string("the GPU work failed: ") + ([c error] ? [[[c error] localizedDescription] UTF8String] : "unknown");
            }
            if ([c commandQueue] == m.queue) busy += [c GPUEndTime] - [c GPUStartTime];
            if (first == 0 || [c GPUStartTime] < first) first = [c GPUStartTime];
            last = std::max(last, (double) [c GPUEndTime]);
        }
        m.sent = nil;
        if (!ok) return false;
        rows.resize((size_t) M * (size_t) g.out_dim);
        std::memcpy(rows.data(), [out contents], rows.size() * 4);
        if (std::getenv("STRATA_VIT_PROF"))
            std::fprintf(stderr, "vit-prof N=%d: prepare %.1f, GPU %.1f (computing %.1f), all %.1f ms, %.0f MB of the card\n", N, t1 - t0, (last - first) * 1e3, busy * 1e3, now_ms() - t0,
                         (double) total / 1e6);
        return true;
    }
}

}  // namespace strata_vit
