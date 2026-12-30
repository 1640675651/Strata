// tools/vision/own/vit_metal_vram.h - the Qwen vision tower on a Mac GPU with its own memory (a discrete Radeon), beside a language model that fills most of it.
// The weights stay in the mapped mmproj file; a picture takes its memory on the card, the layers are copied there two at a time while the GPU computes, and
// everything is given back behind the picture.  VitGpu (vit_metal.mm) hands over to it when the GPU does not share the system's memory.
#pragma once

#include "vit_gpu.h"

namespace strata_vit {

struct VitVramImpl;

class VitVram {
public:
    VitVram();
    ~VitVram();
    // whether this Mac's GPU is one of those (the tower above needs an Apple GPU)
    static bool wanted();
    bool load(const Gguf& gg, const VitGeometry& g, std::string& err);
    bool encode(const PreparedImage& img, std::vector<float>& rows, int& nx, int& ny, std::string& err);
    size_t device_bytes() const;     // the most a picture has taken

private:
    std::unique_ptr<VitVramImpl> impl_;
};

}  // namespace strata_vit
