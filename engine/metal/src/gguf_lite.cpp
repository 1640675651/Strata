// metal/src/gguf_lite.cpp - see gguf_lite.h.
#include "gguf_lite.h"

#include "gguf_geometry.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace gguf {

namespace {
struct Reader {
    const uint8_t* p;
    const uint8_t* end;
    bool ok = true;
    template <class T> T get() {
        T v{};
        if (p + sizeof(T) > end) { ok = false; return v; }
        std::memcpy(&v, p, sizeof(T));
        p += sizeof(T);
        return v;
    }
    std::string str() {
        const uint64_t n = get<uint64_t>();
        if (!ok || p + n > end) { ok = false; return {}; }
        std::string s((const char*)p, n);
        p += n;
        return s;
    }
};
// value types: 0 u8 1 i8 2 u16 3 i16 4 u32 5 i32 6 f32 7 bool 8 string 9 array 10 u64 11 i64 12 f64
size_t scalar_size(uint32_t t) {
    switch (t) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
    }
    return 0;
}
double scalar_num(Reader& r, uint32_t t) {
    switch (t) {
        case 0: return r.get<uint8_t>(); case 1: return r.get<int8_t>(); case 2: return r.get<uint16_t>();
        case 3: return r.get<int16_t>(); case 4: return r.get<uint32_t>(); case 5: return r.get<int32_t>();
        case 6: return r.get<float>(); case 7: return r.get<uint8_t>(); case 10: return (double)r.get<uint64_t>();
        case 11: return (double)r.get<int64_t>(); case 12: return r.get<double>();
    }
    r.ok = false;
    return 0;
}
}  // namespace

bool File::open(const std::string& p, std::string& err, bool all_shards) {
    path = p;
    std::vector<std::string> files{p};
    if (int k = 0, n = 0, len = 0; all_shards && p.size() > 20 && std::sscanf(p.c_str() + p.size() - 20, "-%5d-of-%5d.gguf%n", &k, &n, &len) == 2 && len == 20) {
        if (k != 1 || n < 1 || n > 999) { err = p + ": give the model's first file (-00001-of-...)"; return false; }
        files.clear();
        for (int i = 1; i <= n; ++i) {
            char t[24];
            std::snprintf(t, sizeof t, "-%05d-of-%05d.gguf", i, n);
            files.push_back(p.substr(0, p.size() - 20) + t);
        }
    }
    const size_t page = (size_t)getpagesize();
    std::vector<int> fds;
    std::vector<size_t> at, len;
    const auto close_all = [&] { for (int fd : fds) ::close(fd); };
    for (const std::string& f : files) {
        const int fd = ::open(f.c_str(), O_RDONLY);
        if (fd < 0) { close_all(); err = "cannot open " + f; return false; }
        fds.push_back(fd);
        struct stat st;
        if (fstat(fd, &st) != 0 || st.st_size <= 0) { close_all(); err = "cannot stat " + f; return false; }
        at.push_back(map_bytes);
        len.push_back((size_t)st.st_size);
        file_bytes += (size_t)st.st_size;
        map_bytes += ((size_t)st.st_size + page - 1) / page * page;
    }
    if (files.size() == 1) map = mmap(nullptr, map_bytes, PROT_READ, MAP_SHARED, fds[0], 0);
    else {   // the range first, then the files into it
        map = mmap(nullptr, map_bytes, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0);
        for (size_t i = 0; i < files.size() && map != MAP_FAILED; ++i)
            if (mmap((uint8_t*)map + at[i], len[i], PROT_READ, MAP_SHARED | MAP_FIXED, fds[i], 0) == MAP_FAILED) { munmap(map, map_bytes); map = MAP_FAILED; }
    }
    close_all();
    if (map == MAP_FAILED) { map = nullptr; err = "mmap failed: " + p; return false; }
    for (size_t i = 0; i < files.size(); ++i) if (!parse(files[i], at[i], len[i], i == 0, err)) return false;
    if (const auto n = meta_num.find("split.tensors.count"); files.size() > 1 && n != meta_num.end() && (size_t)n->second != tensors.size()) {
        err = p + ": the model's files hold " + std::to_string(tensors.size()) + " tensors, not the " + std::to_string((size_t)n->second) + " they should";
        return false;
    }
    return !all_shards || split_merged(err);
}

bool File::parse(const std::string& p, size_t base, size_t bytes, bool first, std::string& err) {
    const uint8_t* top = (const uint8_t*)map + base;
    Reader r{top, top + bytes};
    if (r.get<uint32_t>() != 0x46554747u) { err = "not a GGUF file: " + p; return false; }
    if (r.get<uint32_t>() != 3) { err = "GGUF version is not 3: " + p; return false; }
    const uint64_t n_t = r.get<uint64_t>(), n_kv = r.get<uint64_t>();
    uint64_t align = 32;
    for (uint64_t i = 0; i < n_kv && r.ok; ++i) {
        const std::string key = r.str();
        const uint32_t t = r.get<uint32_t>();
        if (t == 8) { std::string v = r.str(); if (first) meta_str[key] = std::move(v); }
        else if (t == 9) {
            const uint32_t et = r.get<uint32_t>();
            const uint64_t n = r.get<uint64_t>();
            if (et == 8) for (uint64_t k = 0; k < n && r.ok; ++k) r.str();
            else {
                // n comes from the file: bound it like str() does, and refuse element types with no
                // known size (nested arrays, unknown types) instead of silently skipping them
                const size_t es = scalar_size(et);
                if (es == 0 || n > (uint64_t)(r.end - r.p) / es) r.ok = false;
                else r.p += n * es;
            }
        } else {
            const double v = scalar_num(r, t);
            if (first) meta_num[key] = v;
            if (key == "general.alignment") align = (uint64_t)v;
        }
    }
    std::vector<Tensor> ts;
    for (uint64_t i = 0; i < n_t && r.ok; ++i) {
        Tensor t;
        t.name = r.str();
        const uint32_t nd = r.get<uint32_t>();
        for (uint32_t k = 0; k < nd; ++k) t.shape.push_back(r.get<uint64_t>());
        t.type = (int)r.get<uint32_t>();
        t.offset = r.get<uint64_t>();
        ts.push_back(t);
    }
    if (!r.ok) { err = "truncated GGUF header"; return false; }
    const uint64_t pos = (uint64_t)(r.p - top);
    const uint64_t data = (pos + align - 1) / align * align;
    for (Tensor& t : ts) {
        t.offset += base + data;
        uint64_t n = 1;
        for (uint64_t d : t.shape) n *= d;
        uint64_t be = 0, bb = 0;
        if (!type_geometry(t.type, be, bb) || be == 0) {
            err = "tensor " + t.name + " has type " + std::to_string(t.type) + ", whose block size this build does not know";
            return false;
        }
        t.bytes = n / be * bb;
        if (t.offset + t.bytes > base + bytes) { err = p + " is cut short: " + t.name + " ends behind it"; return false; }
        if (!tensors.emplace(t.name, t).second) { err = "tensor " + t.name + " is in two of the model's files"; return false; }
    }
    return true;
}

bool File::split_merged(std::string& err) {
    const std::string p = "qwen4exp.";
    if (const auto a = meta_str.find("general.architecture"); a == meta_str.end() || a->second != "qwen4exp") return true;
    const auto num = [&](const char* k) { const auto it = meta_num.find(p + k); return it == meta_num.end() ? (uint64_t)0 : (uint64_t)it->second; };
    const uint64_t inner = num("ssm.inner_size"), state = num("ssm.state_size"), group = num("ssm.group_count"), hc = num("hyper_connection.count"),
                   lr = num("hyper_connection.low_rank"), blocks = num("block_count"), mtp = num("nextn_predict_layers");
    struct Part { const char* name; uint64_t rows; };
    const auto parts = [&](const std::string& kind) -> std::vector<Part> {
        if (kind == "attn_qkv_gate.weight") return {{"attn_qkv.weight", 2 * state * group + inner}, {"attn_gate.weight", inner}};
        if (kind == "ssm_beta_alpha.weight") return {{"ssm_beta.weight", state ? inner / state : 0}, {"ssm_alpha.weight", state ? inner / state : 0}};
        if (kind == "hc_attn_down_inject.weight") return {{"hc_attn_down.weight", lr}, {"hc_attn_inject.weight", hc}};
        if (kind == "hc_ffn_down_inject.weight") return {{"hc_ffn_down.weight", lr}, {"hc_ffn_inject.weight", hc}};
        return {};
    };
    const auto kind_of = [](const std::string& n) { return n.rfind("blk.", 0) == 0 ? n.substr(n.find('.', 4) + 1) : std::string(); };
    bool any = false;
    for (const auto& kv : tensors) any = any || !parts(kind_of(kv.first)).empty();
    if (!any || mtp >= blocks) return true;
    std::map<std::string, Tensor> out;
    for (const auto& kv : tensors) {
        const Tensor& t = kv.second;
        if (t.name.rfind("blk.", 0) == 0 && std::strtoull(t.name.c_str() + 4, nullptr, 10) >= blocks - mtp) continue;   // the draft layer
        const std::string kind = kind_of(t.name);
        const auto ps = parts(kind);
        if (ps.empty()) { out.emplace(t.name, t); continue; }
        if (t.shape.size() != 2 || t.shape[1] == 0 || t.shape[1] != ps[0].rows + ps[1].rows) { err = t.name + " does not have the merged shape its metadata says"; return false; }
        const uint64_t row = t.bytes / t.shape[1];
        uint64_t at = t.offset;
        for (const Part& x : ps) {
            Tensor s = t;
            s.name = t.name.substr(0, t.name.size() - kind.size()) + x.name;
            s.shape[1] = x.rows;
            s.offset = at;
            s.bytes = x.rows * row;
            at += s.bytes;
            out.emplace(s.name, s);
        }
    }
    tensors = std::move(out);
    meta_num[p + "block_count"] = (double)(blocks - mtp);
    meta_num.erase(p + "nextn_predict_layers");
    return true;
}

File::~File() {
    if (map) munmap(map, map_bytes);
}

}  // namespace gguf
