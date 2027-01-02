# What this fork changes in Strata

This page lists every change we made on top of [Strata](https://github.com/Niko1221/Strata), one row per change. The base is upstream commit
`464a7bd`. The branch `common` holds everything that is ready to share. A row says so when its change is somewhere else.

> **On this page:** [Intel Mac with a Radeon](#intel-mac-with-a-radeon) · [Intel Arc A770](#intel-arc-a770) ·
> [Intel laptop graphics](#intel-laptop-graphics) · [AMD on Windows](#amd-on-windows) · [Settings only](#settings-only) ·
> [Adding a row](#adding-a-row)

**How to read the tables**

- Speeds are in tokens a second. "Reading" is processing the prompt, "writing" is producing the answer.
- "Before → after" was measured when the change was made. Prompts, cache sizes and builds differ between rows, so gains cannot be added up or
  compared across rows.
- "Default: yes" means the change is active without setting anything, on the hardware of that section.
- The model is Qwen4-35B-A3B in a 4-bit GGUF file throughout.

## Intel Mac with a Radeon

Core i9-9980HK and Radeon Pro 5500M (4 GB), macOS 13. Upstream does not run on this machine. Details of every row, switches and limits:
[INTEL_MAC_AMD.md](INTEL_MAC_AMD.md).

| Change | Measured gain | Default | Commit |
| --- | --- | --- | --- |
| The port: Radeon with its own memory, experts on the CPU (AVX2), the busiest experts in spare VRAM | runs at all: reading 158, writing 20.4 | yes | `c5c34f5` |
| Two groups of prompt tokens at once: the GPU works on one while the CPU works on the other | reading 154 → 298 (4,096 tokens) | yes | `2a35268` |
| 8-bit weights rearranged in VRAM so that they load faster | writing 20.8 → 23.3 | yes | `ca7d4f9` |
| 8-bit dot products on the Radeon, and the busiest experts computed there while reading | reading 299 → 405 (4,096) | yes | `5e122da` |
| Faster CPU kernels for the experts; n-gram rows read ahead from the SSD | reading 402 → 427 (4,096) | yes | `29b05d2` |
| Faster attention, and faster choosing of the relevant context, for long prompts | reading 416 → 455 (16,384) | yes | `ddd5ebf` |
| Better 8-bit matrix kernels on the Radeon | reading 456 → 499 (16,384) | yes | `51bc325` |
| Experts copied to the GPU while it computes; groups of 1,024 tokens | reading 498 → 673 (4,096); writing 23.0 → 22.2 | yes | `465bea1` |
| The CPU multiplies 8 tokens side by side | reading 666 → 688 (16,384) | yes | `c26dc07` |
| Better order of the CPU's work | about 1% less CPU time, within noise for whole prompts | yes | `55b2c99` |
| The context store (K/V) of long contexts kept in RAM | full 128K: reading 180 → 458, writing 14.8 → 18.5; full 256K: reading 50 → 375, writing 4.0 → 16.7 | from about 64K | `e1aa536` |
| Shorter hand-overs between CPU and GPU, more experts in VRAM while writing | writing 21.3 → 27.0 | yes | `159dd40` |
| Unsloth's UD-Q4_K_M and UD-IQ4_XS files run as downloaded, without a second copy | new files: reading 615 to 679, writing 25.4 to 27.1 (2,048) | yes | `6a797ce` |
| CPU/GPU split of the prompt's experts chosen from this machine's measured speeds | reading 418 → 445 (700 tokens), no change at 2,048; with 4 CPU threads 404 → 460 | no: `STRATA_METAL_PROMPT_COSTS=auto` | `bf3bcb7` |
| The picture reader compiles on an Intel Mac and runs on the CPU | pictures work: 3 to 16 s each | with a `vision` section in the config | `5f622c1`, branch `intel-amd-metal` only |
| Pictures read on the Radeon, with VRAM borrowed only for that time | 2.7 → 0.6 s (small), 15.9 → 3.0 s (large) | no: `"gpu": true` in that section | `2de2f66`, branch `intel-amd-metal` only |
| The whole model on the CPU, without the GPU ([details](INTEL_MAC_AMD.md#without-the-gpu)) | no GPU needed: reading 103, writing 8.4 (2,048); our llama.cpp build on the CPU: 58.6 and 7.0 | no: `STRATA_CPU_ONLY=1` | `67458dfdd` |

## Intel Arc A770

A770 16 GB and Core i9-12900K, Windows 11, 2,048-token prompts.

**Known fault, not fixed in this fork:** the default prompt kernels sometimes give wrong matrix results on this card.
[A770_DPAS_CORRUPTION.md](A770_DPAS_CORRUPTION.md) has the evidence. The oneDNN kernels in the second table avoid the fault in all our tests so far.

### In the fork

| Change | Measured gain | Default | Commit | Details |
| --- | --- | --- | --- | --- |
| Windows SYCL builds no longer need a missing `ldexpf` import | the engine builds | yes | `a87dbd7` | |
| Report on the intermittent matrix errors | documentation | | `8f7da09` | [A770_DPAS_CORRUPTION.md](A770_DPAS_CORRUPTION.md) |
| The next experts are uploaded while the GPU computes the current ones | reading 405 → 470 | no: `STRATA_PF_XMX_PREFETCH=24` and three more settings | `64a83a7` | [INTEL_ARC_WINDOWS_PREFILL.md](INTEL_ARC_WINDOWS_PREFILL.md) |
| Experts that are not in VRAM and have few tokens are computed on the CPU | reading 407 → 566 with a limit of 64 tokens; average loss +0.022 on three texts | no: `STRATA_PREFILL_CPU_SHARE=1`; not together with the row above | `64a83a7` | [INTEL_ARC_WINDOWS_PREFILL.md](INTEL_ARC_WINDOWS_PREFILL.md) |
| Submit each ready batch of experts before waiting for weights needed by a later batch | oneDNN test build, 19 prompts: reading 1,193 → 1,222 (INT8) and 1,146 → 1,193 (FP16) | yes, for routed grouped XMX on Windows with q4_lite. `STRATA_PF_XMX_PACE=0` turns it off | `2af86feea` | [Upload pacing](INTEL_ARC_WINDOWS_PREFILL.md#pace-uploads-for-later-batches) |

The prefetch and CPU split gains came from test builds before the changes were committed. The pacing gains above come from the experimental
oneDNN build with 24 slots. The fork still uses its original matrix kernels and leaves the 24-slot mode off by default.
With ordinary uploads in the fork, pacing made no measurable speed difference on a repeated 2,048-token code prompt.
Reading reached 378.5 tokens/s with pacing off and 379.3 with it on. Writing eight tokens reached 9.9 and 9.5 tokens/s respectively.
Four processes ran in off/on/on/off order, each with one warmup and three timed requests. The reading times overlapped
(5.32 to 5.54 seconds off and 5.34 to 5.52 on). All 128 score vectors matched the original build.
A separate integration check covered both ordinary uploads and 24-slot prefetch. All 192 vectors agreed across 24 requests.
These checks cannot rule out the intermittent matrix error described above.

The faster writing kernel [below](#intel-laptop-graphics) is on by default here too.

### A770 decode on the separate branch `sage/a770-orca`

All six new options are off by default. See [build instructions, limitations and results](INTEL_ARC_WINDOWS_DECODE.md).
The first build had one failed request with drafting. The final event path checks routed inputs and score rows and
handles failures to drain the GPU queue (`2ca1f52ea`, `fcda24001`, `9f45024f9`, `cc62e354b`, `31f3d5b91`).

| Change | Measurement | Enable with | Commit |
| --- | --- | --- | --- |
| Verify all 40 layers in one graph with CPU assistance and Level Zero events | 81 graph segments → 1, writing 26.13 → 32.60 tokens/s | `STRATA_A770_EVENTS=1` with the build and launch settings above | `1fdd8ff1d` |
| Reopen the model file once for each reader | Pinned mirror fill 4.25 → 2.00 s with independent reads | `STRATA_STAGER_PRIVATE_READS=1` | `1fdd8ff1d` |
| Fill pinned RAM while allocating the next block | Pinned mirror fill 2.00 → 1.35 s with independent reads already on | `STRATA_A770_MIRROR_PIPELINE=1` | `1fdd8ff1d` |
| Use 16 lanes for the residual down projection | one-token prompts, writing 35.4 → 36.1 in a short trial | `STRATA_A770_GR_DOWN16=1` | `1fdd8ff1d` |
| Group independent Q8 projections in each layer | one-token prompts, writing 35.44 → 30.65 in a short trial | `STRATA_A770_PARALLEL_PROJECTIONS=1` | `1fdd8ff1d` |
| Prepare the next product's input while normalizing the recurrent output | With drafting, writing 43.82 → 44.36 tokens/s, two of four prompts slower | `STRATA_A770_GDN_Q8=1` | `1fdd8ff1d` |

### A770 decode on the separate branch `sage/a770-aila`

These options build on the event path above. All default off. The first six together raised writing speed from 39.93 to 51.95 tokens/s
on a 36-token question and from 37.66 to 47.37 after 2,048 tokens. The main comparison matched all 454 prediction vectors. A separate repeat changed one long answer, so keep these options experimental.
See the [settings and comparison](INTEL_ARC_WINDOWS_DECODE.md#reducing-work-per-generated-token-on-the-a770).
The first six rows give separate short trials on a development build. The last row adds the optional reader to the complete set on the final build.

| Change | Writing, tokens/s | Enable with | Commit |
| --- | --- | --- | --- |
| Reuse one input for two rows of each resident expert | 39.52 → 43.69 | `STRATA_A770_EXPERT_REUSE=1` | `c1f859dc5` |
| Finish a residual down row within one GPU work-group | 39.52 → 42.16 | `STRATA_A770_HC_DOWN=1` with `STRATA_A770_GR16=1` | `c1f859dc5` |
| Keep the recurrent state through both products | 39.52 → 41.38 | `STRATA_A770_GDN_ONCE=1` | `c1f859dc5` |
| List the resident experts while routing | 39.52 → 40.74 | `STRATA_A770_ROUTE_PLAN=1` | `c1f859dc5` |
| Pack the next input during residual mixing | 39.52 → 40.12 | `STRATA_A770_HC_EMIT=1` | `c1f859dc5` |
| Reuse the packed input for the shared expert | 39.52 → 40.16 | `STRATA_VERIFY_QDEDUP=1` | Existing switch, dispatch logging in `c1f859dc5` |
| Reconstruct residual up weights exactly from original Q8_0 blocks | 52.14 → 52.83, uses 240 MiB more VRAM | `STRATA_A770_HC_EXACT=1` with the six options above | `c1f859dc5` |

### Tested, not committed

These changes exist as patches to a test build that uses Intel's oneDNN library for the prompt's matrices. These are separate comparisons. The last two
rows compare alternatives. None is in the fork or in the installed engine. The reports are kept outside this repository.

| Change | Reading, before → after | Output |
| --- | --- | --- |
| oneDNN instead of the faulty kernels, for the experts and the dense matrices | 280 → 234 (slower, but no wrong results in our tests) | 342 of 352 top tokens the same |
| Uploads in rows of 512 bytes, which disturb running kernels less | 229 → 268 | identical |
| Unpacking and activation for up to 16 experts in one launch each | 262 → 300 | identical |
| Each upload thread reads the model through its own file handle | 304 → 513 | identical |
| First uploads start during attention, chosen by the expert ranking | 492 → 553 | identical |
| Small jobs of missing experts on the CPU, up to 56 tokens each, next to the uploads; the CPU reads the weights from the mapped model file | 591 → 789 | changes about as much as another cache size does |
| 5,729 instead of 2,816 experts in VRAM, CPU limits of 16 tokens for cached experts and 80 for missing ones | 789 → 834; writing 12.6 → 19.4 | 37 of 1,216 top tokens differ |
| Four unpacked values written at a time | 845 → 865 | identical |
| Up to 16 experts per matrix launch, with a new CPU split (cached experts all on the GPU, missing ones up to 40 tokens on the CPU) | 887 → 1,163; on 19 other texts 923 → 1,200 | 35 of 1,216 top tokens differ, no clear change in loss |
| Alternative to the row above: 8-bit instead of 16-bit expert inputs, with its own kernels for uneven groups of up to 16 experts; oneDNN only for the dense matrices; same CPU split | 1,163 → 1,206; on 19 other texts 1,200 → 1,233 | loss +0.009 ± 0.010 against the row above |

## Intel laptop graphics

Arrow Lake-HX graphics (Xe-LPG, 64 EUs) with a Core Ultra 9 275HX, Windows 11, UD-IQ4_XS file. Details:
[INTEL_ARC.md](INTEL_ARC.md#integrated-arc-gpus-lunar-lake-xe2-and-panther-lake-xe3), switches in [INTEL.md](INTEL.md).

| Change | Measured gain | Default | Commit |
| --- | --- | --- | --- |
| Faster kernel for the recurrent layers while writing, same results bit for bit | writing 3.2 to 3.3 → 4.6 to 5.0; on the A770 11.3 → 12.9 | yes, on Intel GPUs other than Battlemage; `STRATA_GDN_XE_DECODE=0` turns it off | `feadccd` |
| 256 registers per thread for the hyper-connection and wide writing kernels | writing 4.6 to 5.0 → 6.9 to 7.7; short prompts are read at about 16 instead of 10 | yes; `STRATA_GR_LARGE_GRF=0` and `STRATA_MMVQ_LARGE_GRF=0` turn it off | `1f4021f`, `32bd144` |

## AMD on Windows

Radeon RX 6700 XT. No code changes: the AMD (HIP) engine in this fork is the same as upstream's.

## Settings only

These use upstream's own switches. They are listed because they changed our speeds as much as code did.

| Setting | Hardware | Measured gain |
| --- | --- | --- |
| Experts that are not in VRAM computed on the CPU while writing (performance cores only, prompt groups of 1,024 tokens) | A770 | writing 9.6 → 22.0 |
| Prompt groups of 2,048 instead of 1,024 tokens | A770 | reading 263 → 407, same output |
| `STRATA_RDNA23=1` with `--prefill auto` (before: `--prefill 4096`): part of the prompt's experts on the CPU ([AMD_HIP.md](AMD_HIP.md)) | RX 6700 XT | reading 310 → 575 to 593 (4K), 440 → 740 (16K); probably a little less accurate (loss +0.061 ± 0.042 on 248 predictions), so we keep it off for coding work |
| `--adapt-every 0`: no background swaps of experts, together with the row above | RX 6700 XT | writing 22 → 42 (one run), reading somewhat slower |
| `STRATA_PREFILL_ROUTED_STREAM=1`: uploads only the experts that the prompt's tokens need ([DETAILS.md](DETAILS.md)) | RX 6700 XT | reading 263 → 392 (2,048 tokens, 6 runs each); 477 → 594 (4K) and 508 → 724 (16K), one run each, with all missing experts in page-locked RAM; we did not compare the output |

## Adding a row

Whoever makes a change adds its row in the same commit, or right after it: what it does in plain words, the speed before and after, whether it is on by
default and the switch, the commit, and a link to the details. A change that is measured but not committed goes under "Tested, not committed" and
moves when it is pushed.
