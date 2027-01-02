# Testing Qwen4 decode on the Arc A770

The Windows SYCL engine can replay the target network for a whole verification step with one graph submission. The GPU computes the experts in the GPU cache. In parallel, the CPU computes the remaining experts. This keeps the per-layer weight transfers small when half of the model fits in VRAM.

The design takes ideas from [Orca's Strata-A770](https://github.com/orca-zhang/Strata-A770/tree/fee881ae984a69dfc2943e931d041a91e2d05201). We adapted the scheduling to the 40-layer Qwen4 model, keeping Strata's own CPU expert pool, SYCL graph recorder and draft verifier. All new switches default off.

## What runs on each step

1. Before replay the host checks the GPU's expert placement against the CPU's copy and the bounds of the slot table. It resets two Level Zero events per layer. Graphs for different window sizes share these events and run one at a time.
2. After the router publishes the token values and expert indices, the GPU signals a host-visible event. A small GPU kernel uses its own copy of the slot table to group the resident experts. CPU misses are excluded from this plan.
3. The CPU checks the transfer checksum, expert indices, activations and routing weights before running its share of the experts. The GPU can already run its share. The CPU signals the second event when the missing rows are ready. The GPU waits for that event just before merging the two results.
4. The graph continues through the remaining layers. The GPU checks every output score for infinities and NaNs and flags rows where all scores are equal. The CPU reads the flags at the end of the window, before the server emits any of those predictions.
5. Strata's ordinary acceptance and state commit code decides how many tokens to keep. Graph capture, placement validation, drafting, commit and output handling are additional work outside that single replay submission.

The event path supports one sequence with the native Qwen4 35B-A3B layout, eight expert selections per token, fixed placement, one A770 and a mixture of CPU and GPU experts. It records one graph per window size. The A770 server caps windows at eight tokens. On a timeout, bad payload or CPU failure during replay, the host tries to release outstanding waits and invalidates the verifier. Restart the engine after a replay failure.

## Build and run

Use the Windows SYCL build environment with oneAPI 2026 and a Level Zero SDK. In a developer shell at the repository root, adjust the SDK paths to the local installation.

```powershell
cmake -G Ninja -S engine/sycl -B build-arc -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icx -DSTRATA_GEOMETRY=q4_lite -DSTRATA_SYCL_PARITY=OFF -DSTRATA_SYCL_AOT= -DSTRATA_SYCL_A770_EVENTS=ON "-DSTRATA_ZE_LOADER=C:/Program Files/LevelZeroSDK/1.33.1/lib/ze_loader.lib" "-DSTRATA_ZE_INCLUDE=C:/Program Files/LevelZeroSDK/1.33.1/include"
ninja -C build-arc strata
```

Set these in the engine's process environment before SYCL starts. Use the Level Zero selector and device index appropriate to the machine. The event path requires the V1 adapter with immediate command lists. Keep the same adapter for a controlled comparison.

```powershell
$env:SYCL_UR_USE_LEVEL_ZERO_V2 = "0"
$env:UR_LOADER_USE_LEVEL_ZERO_V2 = "0"
$env:UR_L0_USE_IMMEDIATE_COMMANDLISTS = "1"
$env:UR_L0_CMD_BUFFER_USE_IMMEDIATE_APPEND_PATH = "1"
$env:UR_L0_USE_DRIVER_INORDER_LISTS = "1"
$env:UR_L0_USE_DRIVER_COUNTER_BASED_EVENTS = "1"
$env:STRATA_VERIFY_NO_HOST = "0"
$env:STRATA_VERIFY_DEVICE_PLAN = "0"
$env:STRATA_VERIFY_STEPPED = "1"
$env:STRATA_DOORBELL_CHECK = "1"
$env:STRATA_SH_STREAM = "0"
$env:STRATA_A770_EVENTS = "1"
```

Pass `--pcie-frac 0 --adapt-every 0 --pipeline-windows 0` to the engine. Use a fixed expert profile. Keep CPU workers on separate physical cores. Check that the startup log identifies the A770 and the expected cache size. For a diagnostic run, set `STRATA_VERIFY_NODES=1` and check the segment count for each window size. To compare against the ordinary segmented verifier, set `STRATA_A770_EVENTS=0` and restart the process. For a full rollback remove these environment overrides and use the original launch arguments.

### Reproduce the Qwen4 tests

The tests used a 16 GB A770, an i9-12900K, 64 GB RAM, Windows 11 and Intel driver 32.0.101.9150. The engine used the native Qwen4-35B-A3B UD-Q4_K_XL pack with a matching Q8_0 engram table. Use local paths for the pack, the 40-layer GGUF, the engram file and the learned expert profile. The example assumes `$pack`, `$trunk`, `$engram` and `$profilePath` point to those files or directories. The worker numbers are specific to this CPU. The test machine used Level Zero device 1. Select the A770 on your machine before running.

We used `STRATA_PF_XMX=0` to disable the grouped expert kernel implicated in the [intermittent prompt matrix error](A770_DPAS_CORRUPTION.md). The Windows build without oneMKL still uses Strata's own XMX code for other matrix products. This prompt path is slower than the experimental INT8 build. The event option changes the verifier. It does not repair the prompt kernel.

```powershell
$env:ONEAPI_DEVICE_SELECTOR = "level_zero:gpu"
$env:ZE_AFFINITY_MASK = "1"
$env:SYCL_CACHE_PERSISTENT = "0"
$env:IGC_EnableDPEmulation = "1"
$env:OverrideDefaultFP64Settings = "1"
$env:NEOReadDebugKeys = "1"
$env:STRATA_PF_XMX = "0"
$env:STRATA_MIRROR_MIB = "12000"
$env:STRATA_STAGER_THREADS = "4"
$env:STRATA_GDN_XE_DECODE = "1"
$env:STRATA_VERIFY_PIPE = "1"
$env:STRATA_VERIFY_NODES = "1"
$env:STRATA_DECODE_TIMING = "1"
$env:STRATA_SPIN_MAX = "25000"
$env:STRATA_RING_TIMEOUT_S = "3"
$env:STRATA_A770_MIRROR_PIPELINE = "1"
$env:STRATA_STAGER_PRIVATE_READS = "1"
$options = @(
    "--pack", $pack, "--native", $trunk, "--native-dense-gguf", $trunk,
    "--ple-gguf", $engram, "--expert-profile", $profilePath,
    "--prefill", "2048", "--vram-reserve-mib", "1024", "--kv", "int8",
    "--max-context", "4096", "--ple-io", "mmap", "--stream-experts",
    "--adapt-every", "0", "--pcie-frac", "0", "--serve", "--greedy",
    "--suffix-draft", "0", "--pool-cores", "2,4,6,8,10,12,14", "--pipeline-windows", "0"
)
.\build-arc\strata.exe @options --expert-cache 5200 --spec 2
```

For the drafting comparison, prepare the matching multi-token prediction (MTP) head once. Set `$mtpGguf` to the path of `mtp-Qwen4-35B-A3B-Q8_0.gguf` and `$mtp` to a fresh output directory. This uses the repository's 106,299-token draft vocabulary. The target model still verifies guesses over the full 248,320-token vocabulary.

```powershell
python terminal/tools/qwen4_mtp_rt.py --gguf $mtpGguf --out $mtp --experts native
if ($LASTEXITCODE -ne 0) { throw "Draft conversion failed" }
Copy-Item -LiteralPath terminal/data/draft_vocab.bin -Destination $mtp
```

The following launches use the same smaller cache. Run one process at a time. A correct guess can save one trip through the model. A rejected guess costs work.

```powershell
$env:STRATA_A770_GR16 = "1"
.\build-arc\strata.exe @options --expert-cache 4450 --spec 3
.\build-arc\strata.exe @options --expert-cache 4450 --spec 3 --mtp $mtp --spec-min-p 0.5 --mtp-q4 proj --mtp-hnorm stream
```

Each process reads requests on standard input. After `READY`, send `GEN 32 ckpt=0 temperature=0` followed by a space and a comma-separated list of 2,048 token IDs on the same line. Send the next request after `DONE`, and `QUIT` after the final request. The measured runs used a warmup, then four requests with no reused prompt tokens.

## Independent experiments

| Switch set to 1 | Effect |
| --- | --- |
| `STRATA_STAGER_PRIVATE_READS` | On Windows A770, give each mirror and prefill file worker its own read handle. If reopening fails it uses the original handle. |
| `STRATA_A770_MIRROR_PIPELINE` | Let workers fill each complete pinned slab as soon as its addresses are known, overlapping the allocation of the next one. |
| `STRATA_A770_GR16` | Existing option for a 16-lane up projection in residual mixing. |
| `STRATA_A770_GR_DOWN16` | Also try 16 lanes for the sliced BF16 down projection and reduction. This is residual mixing, separate from the routed experts. |
| `STRATA_A770_PARALLEL_PROJECTIONS` | Run independent Q8 matrices as one grid. A recurrent layer groups the QKV and gate projections. An attention layer groups Q, K and V. The same raw Q8 weights, row strides and reduction order are used. |
| `STRATA_A770_GDN_Q8` | Save the quantized result while normalizing the recurrent output in eligible two- to four-token verification windows. This leaves the one-token Xe path and the state update unchanged. |
| `STRATA_VERIFY_QDEDUP` | Existing option for sharing one quantized input between shared and routed experts. |

The grouped projection and recurrent changes require an unsplit window and no per-stage profiler. Grouping uses raw Q8_0 weights and a shared Q8_1 activation input at the tested dimensions, with a maximum of four tokens. Unsupported formats retain the original products. The draft model, if used, must match Qwen4. Use the existing launcher safety checks before using speculative decoding for real requests.

## Checks

Run the host tests from an x64 MSVC developer shell with `python -m unittest -v tools.test_sycl_gguf_mirror tools.test_sycl_a770_events`. The CPU mirror test creates its own small files. The event test uses a fake command list to cover ordering, timeouts, concurrent cancellation and error handling. Both are independent of model downloads. Real graph execution and score agreement need a separate GPU test.

For GPU comparisons, run the same greedy inputs with prefix reuse disabled. Compare each token and the complete FP32 score vector from `STRATA_LOGITS_DUMP`. In speculative runs discard rejected draft positions, then compare against a segmented run with the same draft settings. Run throughput tests separately with the dump unset. Keep the cache profile, cache byte budget, CPU placement, KV format and prompt path fixed. Measure the initial mirror fill separately from prompt and generation time.

## A770 measurements

The two passes used the same four 2,048-token inputs, two code passages and two documentation passages. Each process generated 32 tokens per request, using greedy decoding without prefix reuse. We warmed each process once, ran the four prompts and then repeated in a new process with both the configurations and the timed prompts in reverse order. Rates divide total tokens by total time for that phase across eight timed requests. The output comparison includes warmups. Longer answers and different prompts can give different results.

### Final build

**Use event replay and the existing 16-lane up projection for the next A770 trials.** Together they raised generation throughput by 30% at the same cache size. Use both file options to speed up loading a cached model. Keep drafting experimental until the intermittent failure below is understood.

All rows below used the same executable from `31f3d5b91f59d20b295e9d0df1a67aaac0f5feef`, the V1 adapter, CPU experts, separate read handles and overlapping allocation. The control disables event replay. The two rightmost columns distinguish generation speed from the average time for a full 2,048-token input and 32-token answer. The latter sums the two engine timers, excluding startup.

| Configuration | GPU slots | Prompt tokens/s | Generation tokens/s | Generation in each order | Prompt + answer |
| --- | ---: | ---: | ---: | ---: | ---: |
| Segmented | 5,729 | 183.3 | 26.13 | 25.90, 26.37 | 12.40 s |
| Events | 5,729 | 182.1 | 32.60 | 32.44, 32.77 | 12.23 s |
| Events and 16-lane up | 5,729 | 183.1 | 33.96 | 34.90, 33.07 | 12.13 s |
| Events, 16-lane up and drafting | 4,901 | 176.3 | 43.82 | 42.80, 44.88 | 12.35 s |
| Also fuse recurrent conversion | 4,901 | 176.4 | 44.36 | 43.76, 44.99 | 12.33 s |

Replaying one graph instead of 81 segments reduced the time per token from 38.27 to 30.67 ms. The 16-lane up projection brought it to 29.45 ms. All 50 requests including warmups matched their expected token sequences at the same expert placement.

We chose a smaller cache to leave room for the draft head. With that configuration, prompt processing took an extra 431 ms on average compared with the 5,729-slot event and 16-lane configuration. Drafting saved 212 ms during generation in that comparison. The verifier accepted 110 of 130 guesses in the eight timed requests. Fusing the recurrent conversion raised generation throughput by 1.3%, with two of the four inputs slower. Leave it off for now.

### Isolating the effect of drafting

We repeated the comparison with **4,901 GPU slots in both configurations**. We kept events, 16-lane up projection and the three-position limit fixed. The four processes ran without, with, with and without the draft head. All 20 answers matched the smaller-cache reference, including warmups.

| Draft head | Prompt tokens/s | Generation tokens/s | Generation in each order | Prompt + answer |
| --- | ---: | ---: | ---: | ---: |
| Off | 176.9 | 33.44 | 32.98, 33.92 | 12.53 s |
| On | 175.9 | 42.95 | 41.65, 44.34 | 12.38 s |

At this placement, drafting raised generation throughput by 28.4% and saved 150 ms across both phases. It helped on all four inputs. The first input reached 51.58 tokens/s, while the other three reached 40.46 to 40.82. The 5,729-slot configuration without drafting was still quickest for the complete short requests.

For a bandwidth check, the 5,729-slot runs recorded 53,278 resident expert selections over 256 generated tokens. At 33.96 tokens/s, reading the largest expert (2,301,952 bytes) once per hit would require about 16.3 GB/s. A separate three-read, one-write streaming test on this card measured 431.6 GB/s. This estimate covers only expert weights. It excludes other layers, repeated reads and temporary buffers. It cannot identify a bandwidth bottleneck inside a kernel.

### Why the extra validity checks matter

In the first build (`1fdd8ff1d`), one of the ten requests with the matching Qwen4 draft head produced 32 copies of token ID 0. The first and last requests had the same input. Only the last failed, and the control without drafting passed in both orders. There was no score dump on the timed run, so we cannot tell whether the problem arose during prompt reading, verification or drafting. We do not use that run to claim a drafting speedup.

The first two controls had both read options turned off. For the V2 control we also set `SYCL_UR_USE_LEVEL_ZERO_V2` and `UR_LOADER_USE_LEVEL_ZERO_V2` to 1 and removed the four `UR_L0_*` overrides shown above. The final build comparison holds the runtime and file settings fixed.

| First build | GPU slots | Prompt tokens/s | Generated tokens/s | Two generation runs |
| --- | ---: | ---: | ---: | --- |
| Segmented, V2 | 5,729 | 177.0 | 25.91 | 26.05, 25.78 |
| Segmented, V1 | 5,729 | 183.6 | 25.70 | 26.11, 25.30 |
| Events, V1, both startup options | 5,729 | 183.9 | 33.08 | 33.77, 32.42 |
| Also use 16 lanes for the up projection | 5,729 | 183.2 | 35.06 | 34.36, 35.78 |
| Same options with the smaller cache | 4,901 | 177.7 | 34.54 | 34.87, 34.21 |
| Also enable drafting | 4,901 | 176.6 | Failed | One invalid answer |

In separate runs with score dumps, all 128 generated positions matched at each cache size, including the draft test. Comparing scores means checking all 248,320 FP32 values at every emitted position. Different cache sizes change which experts run on the CPU. That changes rounding and changed two of the four generated sequences here. Compare scores only at the same placement.

The next build (`cc62e354b`) checked CPU expert inputs and output scores. Review found that the host's copy of the routing weights stayed at zero because the original message only transmitted activations and expert IDs. The GPU used its own weights when mixing the results. The final build (`31f3d5b91`) transmits and checksums those weights, checks for finite values and rejects negative weights or a completely empty row. It cannot catch every incorrect finite result. We also added guards for failed allocation and for a failure to drain a graph during shutdown or cancellation.

On the final build, the four initial checks matched the corresponding controls at all 320 emitted positions. These covered single-token verification at 5,729 slots, drafting at 4,901 slots, and forced windows of four and eight positions at 4,901 slots. The speculative score dumps also matched at rejected positions.

We then repeated the failing order in eight fresh processes, crossing segmented and event replay with drafting on and off twice. All 1,280 emitted positions matched the smaller-cache control on every score. The four runs with drafting had identical raw score dumps, including rejected guesses. The failure did not recur. Its cause remains unknown, and a finite but incorrect result could pass the guards. These are repeated checks on four inputs with greedy generation on one Windows A770.

The Windows build, verifier compilation with the event option disabled, three host tests and the source and binary checks passed. The settings and documentation checks reported the same issues as the base commit, including unregistered settings, a stale capability table and an AMD documentation link. We did not run the full pre-merge suite, Linux builds or the Golden-36 evaluation.

### Windows mirror startup

Each setting ran twice in opposite orders at 5,729 GPU slots. The timer covers allocation and filling 8.77 GiB of pinned RAM for the 4,511 remaining experts. It excludes loading the rest of the model and warming up kernels. The model file was already in the Windows file cache. A cold disk read can take longer. These tests used `cc62e354b`. The subsequent fix only changes verification after startup.

| File handle per worker | Overlap allocation and reading | Two fills in seconds | Mean seconds |
| --- | --- | ---: | ---: |
| Off | Off | 4.2, 4.3 | 4.25 |
| On | Off | 2.0, 2.0 | 2.00 |
| Off | On | 3.5, 3.4 | 3.45 |
| On | On | 1.4, 1.3 | 1.35 |

## Reducing work per generated token on the A770

[Aila's Qwen4 work](https://github.com/Blackwood416/Aila/tree/26e8ed65ffc2cf50bd78a5d3e02ab70faf08c62f) suggested reducing repeated reads of activations and recurrent state, and folding more work into each dispatch. We implemented these ideas using Strata's existing weight formats, arithmetic and CPU expert path. The switches below are research options and default off.

Start in a fresh shell with the Qwen4 event configuration and `$options` above, without a draft head. Keep `--spec 2` and leave drafting off. Verify that the log shows one graph segment for the one-token window. These tests used `STRATA_A770_GR16=1` and `SYCL_CACHE_PERSISTENT=0` for both sides. First run the control. After the server exits, add the other settings and repeat the same requests.

```powershell
$env:SYCL_CACHE_PERSISTENT = "0"
$env:STRATA_A770_GR16 = "1"
.\build-arc\strata.exe @options --expert-cache 5200 --spec 2

$env:STRATA_A770_EXPERT_REUSE = "1"
$env:STRATA_A770_HC_DOWN = "1"
$env:STRATA_A770_GDN_ONCE = "1"
$env:STRATA_A770_ROUTE_PLAN = "1"
$env:STRATA_A770_HC_EMIT = "1"
$env:STRATA_VERIFY_QDEDUP = "1"
.\build-arc\strata.exe @options --expert-cache 5200 --spec 2
```

| Setting | What changes during a one-token step |
|---|---|
| `STRATA_A770_EXPERT_REUSE` | Each pair of output rows of a GPU expert reuses its input fragment, for gate, up and down projections. |
| `STRATA_A770_HC_DOWN` | One work-group finishes each row of the BF16 residual down projection. This keeps the partial sums in the group and removes a launch. It needs the 16-lane setting above. |
| `STRATA_A770_GDN_ONCE` | The Xe recurrent update holds its FP32 state in registers through the read and update, keeping the original order of operations. |
| `STRATA_A770_ROUTE_PLAN` | The router lists resident experts as it selects the top eight. It retains their order and the CPU still handles misses. A route prior requires separate planning. |
| `STRATA_A770_HC_EMIT` | Emit the same Q8_1 representation used by the next projection while mixing the residual streams. Keep the FP32 output. |
| `STRATA_VERIFY_QDEDUP` | Reuse that expert input representation for both shared and routed experts when they use the same stream. This option predates these kernels. |

To test a different weight layout as well, add `STRATA_A770_HC_EXACT=1` with the settings above. Leave `STRATA_HC_Q8` and `STRATA_QFUSE` unset. This reader uses the model's original Q8_0 codes for eligible 256 by 8,192 residual up projections. The loader reconstructs each BF16 word and compares it to the packed model. A missing or mismatched matrix stays on BF16. On the GPU, the reader reconstructs the BF16 values before the dot product. With all 80 matrices, checking them reads back 320 MiB at startup. Prefill retains those weights. The 80 extra matrices contain 170 MiB of data, and the measured drop in free VRAM was 240 MiB (978 to 738 MiB). A runtime error during allocation or upload can fail the load. Check the number of matrices in the startup log and the active kernel messages at first use.

To return to the control, remove these six overrides and `STRATA_A770_HC_EXACT`, then restart. Run one process at a time. Check the actual cache count because moving an expert between processors can change the output scores.

### Matched one-token measurements

I compared the earlier executable (`4b32206a5`) with the opt-in kernels (`c1f859dc5`) on the Windows machine and model described above. The tests used the same 5,729 GPU slots and 4,511 CPU experts. Each process served four separate greedy requests with no prompt reuse and no draft model. I excluded the first request in each process from timing, then divided total tokens by total elapsed time in the corresponding phase. Startup and score dumping are outside these timings. The engram file was warm in memory. Cold reads from a hard drive can take considerably longer.

| Prompt and answer lengths | Build | Prompt tokens/s | Decode tokens/s | Decode ms/token | GPU hit rate |
|---|---|---:|---:|---:|---:|
| 36 and 128 | Earlier | 67.0 | 39.93 | 25.05 | 78.1% |
| 36 and 128 | New options off | 65.9 | 39.99 | 25.01 | 78.1% |
| 36 and 128 | New options on | 66.9 | 51.95 | 19.25 | 78.1% |
| 2,048 and 32 | Earlier | 178.0 | 37.66 | 26.55 | 67.5% |
| 2,048 and 32 | New options on | 179.4 | 47.37 | 21.11 | 67.5% |

The short input used [Aila's code question](https://github.com/Blackwood416/Aila/blob/26e8ed65ffc2cf50bd78a5d3e02ab70faf08c62f/perf/qwen4exp/prompts/code.json) with the non-thinking template. I encoded `code.json[0].content` as the user message with special-token parsing enabled. The exact text was `<|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n` with each `\n` interpreted as a newline. Send `GEN 128 ckpt=0 temperature=0` followed by a space and the 36 comma-separated IDs. The process order was earlier, on, off, off, on, earlier. The short prompt uses the verification path. The longer inputs were four different 2,048-token code and documentation passages with 32 generated tokens each. Their process order was earlier, on, on, earlier. The slower prefill path with the grouped XMX kernel disabled applies throughout.

With scores captured separately in the main comparison, the enabled and earlier builds matched on all 454 vectors of 248,320 FP32 values. These include two passes through 35 short prompt positions plus 128 predictions, and 32 predictions for each long input. Every timed answer in the table matched its reference token for token. This tests a single model, driver and cache placement. It does not establish parity with drafting, on other models or for untested inputs.

**Keep the new switches experimental.** In a separate attention test, the last control used the same six options and ordinary attention. Its fourth answer first differed at token 5. That process saved token IDs only, so it cannot locate the first changed score. Disabling grouped XMX does not disable all [dense XMX products](A770_DPAS_CORRUPTION.md). I repeated all four passages twice on each of three configurations (earlier binary, new options off, new options on). All 768 follow-up prediction vectors agreed with the original reference.

I also ran the affected passage alone 16 more times with the six switches enabled, eight times with token logging only and eight with full scores. All 16 answers and all 256 available prediction vectors matched the reference. The token chosen in the changed answer ranked second at that position in the reference, only 0.01911 below the winner. This was the smallest gap between first and second among all 128 reference predictions for the four passages. The next smallest gap was 0.05435. The size and cause of the actual change remain unknown.

Counting the initial trials, controls, warmups and repeats with the same six switches, 43 of 44 long answers matched. On the affected passage the counts were 22 of 23 with the six switches, 18 of 18 with them off, and 20 of 20 additional runs on the earlier executable. Each set of eight passage-only repeats shared a process. These counts are too small to tell whether the builds differ in reliability.

### Check the scores separately

For one control process and one test process, set `STRATA_LOGITS_DUMP` to a different unused, writable file path before each launch. Keep the input IDs, cache placement and request order identical. The verifier overwrites the destination at first use. Remove the variable with `Remove-Item Env:STRATA_LOGITS_DUMP` before measuring speed.

Use `python terminal/tools/logits_dump.py control.bin --rows` on each file to check the positions, row counts and non-finite values. For one short request as above, expect 163 rows of 248,320 FP32 scores. A long 2,048-token request with 32 output tokens yields 32 rows starting at position 2,047. The reader reports the five largest scores. To check every bit, compare all the raw rows, or use `Get-FileHash -Algorithm SHA256 -LiteralPath control.bin,test.bin` for runs with identical record headers. Also compare the generated token IDs with dumping disabled. Capturing the scores adds a synchronized transfer at every verifier step and can affect the timing of intermittent faults.

### Which changes helped

In separate short tests on a development build, pairing expert rows gave the largest individual gain, from 39.52 to 43.69 tokens/s. Finishing residual rows within one group reached 42.16, reusing the recurrent state reached 41.38 and building the GPU list during routing reached 40.74. These are one-change comparisons against the same control, each with three measured requests. They do not predict the combined gain by addition.

With those four changes enabled, two process orders gave 50.80 tokens/s overall. Packing the activation during residual mixing raised this to 51.51. Sharing the activation alone gave 50.86 and using both gave 51.77. The small additional gain from sharing is within the variation between sessions. I would leave sharing off for drafting, which was untested here.

I tested the extra reader separately on the final build with the six options on. It increased generation from 52.14 to 52.83 tokens/s on the short question in off/on/on/off order. The two runs per setting each contributed three measured answers. All 80 matrices passed the startup check, and all 454 score vectors matched the earlier binary. In an isolated allocation test, Windows reported a 240 MiB increase in local video memory for 80 separate 2.125 MiB allocations, but only 170 MiB for one contiguous buffer. The current reader uses separate allocations. Given the memory cost, I would keep this reader optional.

The existing prefill option `STRATA_GDN_CONVL2=1` changed the first prediction scores on every long prompt. Two of the four answers diverged, at the second and fifth generated tokens respectively. A repeat with that option stopped on an invalid input or route at the first prediction, layer 36. I excluded this option.

### Test the routing change without a model

In the same oneAPI developer shell, select the A770 and run this from the repository root. The test covers all 256 combinations of hits for the eight experts, ranked and tied logits, two slot layouts, and groups of 32 and 256 threads. It checks the original GPU-only path rejects a miss and the CPU-assisted path lists just the hits. Both must retain the same eight expert IDs and bit-identical weights.

```powershell
icx -fsycl /std:c++20 /EHsc /O2 -Iengine\sycl\include -Iengine\sycl\src\kernels\cuda engine\sycl\tools\a770_route_test.cpp -o build-arc\a770_route_test.exe
if ($LASTEXITCODE -ne 0) { throw "Router test build failed" }
.\build-arc\a770_route_test.exe
if ($LASTEXITCODE -ne 0) { throw "Router test failed" }
```
