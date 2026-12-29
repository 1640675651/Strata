// Xe-LPG: the graphics built into Meteor Lake and Arrow Lake processors.
#pragma once
#include "strata/sycl_queue.hpp"

namespace strata {
// Is this GPU an Xe-LPG?  By the architecture id (an Arrow Lake-HX GPU reports intel_gpu_mtl_u).  Its EUs are
// Alchemist's: 8 lanes, and 128 registers per thread unless a kernel asks for 256.  It has no matrix (DPAS) units, so
// intel_gpu_gen() leaves it Unknown and it does not get the A-series prompt kernels; only the default below follows it.
inline bool intel_gpu_xe_lpg(const sycl::device& d) {
    if (!d.is_gpu()) return false;
    try {
        namespace exp = sycl::ext::oneapi::experimental;
        const auto a = d.get_info<exp::info::device::architecture>();
        return a == exp::architecture::intel_gpu_mtl_u || a == exp::architecture::intel_gpu_mtl_h ||
               a == exp::architecture::intel_gpu_arl_h;
    } catch (...) {
    }
    return false;
}
// Do the decode kernels that spill at 128 registers per thread get 256 by default (STRATA_GR_LARGE_GRF,
// STRATA_MMVQ_LARGE_GRF)?  Arc A-series, where it was first measured, and Xe-LPG.  Measured on an Arrow Lake-HX GPU
// (64 EUs, Qwen4-35B-A3B UD-IQ4_XS, one-token decode windows): the window goes 214 -> 136 ms with both switches, 137
// with STRATA_GR_LARGE_GRF alone; STRATA_GR_MORE_GROUPS, the third A-series default, is neutral there (140) and stays
// off.  STRATA_INTEL_GEN=unknown takes an Xe-LPG GPU back off it; the two switches still decide when they are set.
inline bool intel_gpu_large_grf_default(const sycl::device& d) {
    const IntelGpuGen g = intel_gpu_gen(d);
    if (g == IntelGpuGen::Alchemist) return true;
    return g == IntelGpuGen::Unknown && intel_gpu_gen_override() < 0 && intel_gpu_xe_lpg(d);
}
}  // namespace strata
