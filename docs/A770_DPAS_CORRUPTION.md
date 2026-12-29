# Intermittent matrix errors on Intel Arc A770 during prefill

Two captured matrix failures are consistent with a compiler-inserted DPAS instruction overwriting a running FP32 sum. Simulating that instruction at one particular position reproduces the first incorrect value in each capture **bit for bit**, including a case in which every output was finite. This is a numerical reconstruction. We did not observe the registers live or isolate the scheduling event that lets the extra result through.

## What failed

We tested Windows, Arc A770 16 GB, driver 32.0.101.9150, DPC++ 2026.0 and Level Zero 1.17.39894+4. The affected [grouped expert kernel](../engine/sycl/src/kernels/cuda/iq_kernels.dp.cpp#L9772-L10004) is the Alchemist subgroup-8 variant `xmxg::Small8` of `iq_xmx_grouped`. The kernel source matched upstream Strata v0.2.45. The test build also had a decode-only change and experimental upload scheduling. This report covers a desktop build, not a test of official release binaries.

During prefill, each workgroup takes a 64 × 128 output tile of one expert. It unpacks quantized weights into local memory. For Q4_K it extracts four-bit values and applies the block scales and offsets. It multiplies FP16 inputs and weights in 8 × 8 × 16 fragments, accumulates in FP32 and stores gate and up projections in alternating columns. Activation and the down projection follow separately.

In one full-model trace with ordinary linear uploads, the first monitored nonfinite result was at zero-based layer 3, expert 209, prompt row 12, up channel 341. The monitored inputs were finite. Even the largest finite FP16 activation times a conservative bound on this weight row gives an absolute dot product below 42 million, well within FP32 range. The same row was invalid after activation and down projection. The trace records tensor boundaries, not the order of writes inside a kernel.

Two smaller tests used different synthetic inputs, 2,048 terms per dot product and plain linear uploads to unrelated buffers. Both first mismatches were at local row 0 of expert 13, packed row 827.

| Test | Column | Expected FP32 | Observed FP32 bits | Wrong values | Of which nonfinite |
|---|---:|---:|---|---:|---:|
| Standalone packed multiply | 264 | −1.2236328125 | `0x45a92182` | 128 | 0 |
| Strata grouped gate/up | 296 | −0.1152987182 | `0x49993554` | 128 | 62 |

The first test saw 5,412.1884765625 where even the absolute product bound was 472.5. Two reads of the failed output agreed. Inputs were unchanged and an immediate retry passed. A second process performed independent work and uploads without sharing buffers. The second test had a single process. **Neither observation establishes cross-process memory access.**

## Instruction and replay

DPAS is Intel's matrix multiply-accumulate instruction. The Intel Graphics Compiler associates [`Wa_18023229625`](https://github.com/intel/intel-graphics-compiler/blob/5473da3/visa/HWCaps.inc#L272-L274) with [a scheduling workaround](https://github.com/intel/intel-graphics-compiler/blob/5473da3/visa/LocalScheduler/SWSB_G4IR.cpp#L7739-L7794). For selected depth-8, repeat-8 instructions it [creates an extra DPAS](https://github.com/intel/intel-graphics-compiler/blob/5473da3/visa/LocalScheduler/SWSB_G4IR.cpp#L8437-L8550). Eight rows alone do not imply that the compiler inserts one.

Here is a pair from the standalone native binary, decoded with Intel IGA. The grouped kernel uses different register numbers and has three extra instructions in its loop.

```text
dpas.8x8 (8|M0) r66:f null:f r66:hf r66.0:hf {Atomic}
dpas.8x8 (8|M0) r66:f r66:f r7:hf r58.0:hf {$1}
```

The second instruction needs the old FP32 sum in r66. The first targets the same register block. Its addend is zero and both FP16 inputs use the bits in that block. A susceptible in-place update could consume that extra result instead of the previous sum. This is the mechanism tested by the replay.

1. Compute the normal FP32 sums through each candidate boundary in steps of 16 terms. Use the original packed inputs and the native output-fragment mapping.
2. For one boundary per trial, reinterpret the current FP32 words as pairs of FP16 values. Use the original left and right DPAS register layouts to form the two operands. Multiply from a zero accumulator, then replace the running sum with that result.
3. Continue the remaining terms normally. Check the first erroneous word, the number of changed cells and the nonfinite count. Also run a control with no replacement.

Only **1,920 terms consumed, 128 remaining** matched both recorded first words across the 128 candidate positions. The two-fragment reconstruction predicted the counts in the table as well. The logs retained first words and totals, not every bad cell. The standalone log also recorded the bounding rectangle. The second fragment's position in the grouped run is inferred. This is not a universal failing K value.

## Conditions and scope

- Both captures occurred during tests with copy-engine activity. The exact overlap at the failing instruction is unknown. Neither necessity nor sufficiency of a second engine has been established.
- In one model run, affected rows belonged to a resident expert and diverged 14 layers before the first narrow upload in that request. Ordinary linear copies also showed errors. Narrowing uploads to 512-byte rows addresses a separate L3 performance problem.
- Redirecting transfers to the compute queue gave 36 clean requests in one reduced-memory setup. Changing scheduling can change the observed rate. A clean run is not proof that a fault is impossible.
- The separate [dense FP16 implementation](../engine/sycl/src/prefill/xmx_dense_gemm.dp.cpp) contained the extra instruction as well. Failures occurred with grouping disabled, but we did not isolate those failures to this dense kernel. The existing avoidance of the larger `Big8` variant addresses a different, repeatable failure.

## Mitigation and verification

Use complete output comparisons. Checking only NaNs, the selected token or a few sampled elements can miss a damaged tile. Keep the input bytes fixed across control runs, use distinct output buffers per launch and test both with and without concurrent uploads. Validate representative quantized inputs, exact synthetic products, ragged expert rows, and the final model scores. Inspect the generated binary again after changes to the compiler, driver or tile layout.

- **Four-row grouped variant.** Keeping a 64 × 128 workgroup tile but increasing the subgroup count from 16 to 32 removed the extra DPAS instructions. Each subgroup computed 16 × 16 in four-row fragments. A 24-seed check matched all 26,075,136 FP32 outputs against the healthy original. Isolated median kernel time fell from 0.794 to 0.731 ms. This is a kernel measurement only.
- **Counterexample.** A direct switch to four rows with the original 16 subgroups also removed the extra instructions but failed every batch, even without uploads. The cause of this separate failure is unresolved. Both passing and failing variants used the Atomic modifier.
- **oneDNN.** The Intel GPU [oneDNN 3.11.2 generator](https://github.com/uxlfoundation/oneDNN/blob/v3.11.2/src/gpu/intel/gemm/jit/generator/pieces/matrix_multiply.cxx#L430-L457) can emit DPAS through [nGEN](https://github.com/uxlfoundation/oneDNN/blob/v3.11.2/third_party/ngen/ngen_level_zero.hpp#L114-L150) directly. That avoids this particular compiler pass for those generated instructions. Each selected implementation still needs correctness testing. Dense-only replacement leaves the fused expert kernel active.

## Related evidence

- [Intel Graphics Compiler issue 503](https://github.com/intel/intel-graphics-compiler/issues/503) describes a Linux DG2 in-place accumulation failure and the compiler workaround.
- [Intel compute-runtime issue 1070](https://github.com/intel/compute-runtime/issues/1070) reports timing-sensitive matrix errors on Windows while another GPU engine works.
- [Independent A770 dense-kernel tests](https://github.com/orca-zhang/Strata-A770/blob/fee881ae984a69dfc2943e931d041a91e2d05201/bench/results/a770/lowbit-fp16-m4-2026-11-04.md) used 703 × 1,280 outputs and K = 2,560. Splitting an eight-row tile into two four-row halves that share a weight load passed their stress tests. Similar symptoms and a successful mitigation do not establish an identical cause.
