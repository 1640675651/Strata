# Expert scheduling on Windows Arc A-series

These settings change how the engine schedules a prompt. They leave the matrix implementations and generation kernels unchanged. See [the intermittent A770 matrix errors](A770_DPAS_CORRUPTION.md) before using this build. A successful prompt, a finite output or an unchanged first token alone cannot verify the result.

These settings target a single Arc A-series GPU and the native GGUF q4_lite route with a fixed expert cache. Start a new process for each comparison. Keep the prompt, ranking, context limit and cache size fixed. The example settings came from an A770 16 GB on PCIe 4.0 ×4 with eight performance cores and a 2,048-token prompt chunk. Other systems may need different settings.

## Pace uploads for later batches

Pacing is on by default on Windows for routed, grouped XMX prefill on Arc A-series. It applies to chunks of at least 128 rows with 2,048 input and 512 hidden values per expert, a GPU expert cache and separate working buffers. It leaves expert order, CPU placement and the number of staging slots unchanged.

The GPU runs up to 16 experts in a batch. Normally the CPU looks seven experts ahead. With pacing, it submits the current batch before starting uploads for the next batch. That way, waiting for a later expert's weights in RAM cannot delay a batch that is ready to run.

The optional 24-slot mode below looks farther ahead. At the start of a batch it can also queue uploads for later batches if the next slot is free. It stops at the first busy slot and retries at the next batch boundary. Both modes still wait for every upload the current batch needs. A late copy can still hold up the batch that uses it.

Look for `pacing routed XMX uploads` in the log. To restore the old scheduling for comparison, set `$env:STRATA_PF_XMX_PACE = "0"` before starting the engine. Remove that variable to return to the default. The two options below are experimental and remain off by default.

## Split small groups onto the CPU

For each layer, keep resident experts on the GPU. Sort missing experts with permanent pinned weights by token count and send the smallest eligible ones to the CPU. The GPU processes the rest. The outputs return to the original row mapping before reduction. CPU quantization and rounding can change scores and generated text.

~~~powershell
Remove-Item Env:STRATA_PF_XMX_PREFETCH -ErrorAction SilentlyContinue
$env:STRATA_PREFILL_CPU_SHARE = "1"
$env:STRATA_PREFILL_CPU_SHARE_NT = "64"
~~~

The fraction caps the number of missing experts selected, rounded up. The row limit is inclusive and defaults to eight. A fraction of one still respects the row limit. This path requires the Q4S-enabled build, native Q4_K or Q5_K gate and up weights with Q4_K, Q5_K or Q6_K down weights, and a CPU pool. It excludes peer and streamed-all operation. Look for the native CPU prefill counts on the first layer or set STRATA_CPU_SHARE_TRACE=1 to see every active layer. This is a fixed rule and requires no calibration file.

## Fetch groups ahead of the GPU

~~~powershell
Remove-Item Env:STRATA_PREFILL_CPU_SHARE -ErrorAction SilentlyContinue
$env:STRATA_PF_XMX = "2"
$env:STRATA_COPY_ENGINE = "1"
$env:STRATA_WIN_L0_DIRECT_COPY = "0"
$env:STRATA_PF_XMX_PREFETCH = "24"
~~~

Only the value 24 enables the experiment. It keeps the existing staging budget and takes precedence over the native CPU split. The copy queue uploads a group in order. The compute queue waits for its last copy, then publishes a completion event before the slots can be reused. The path requires at least 128 prompt rows, in-order compute and dedicated copy queues, no borrowed working buffers, and no transient staging jobs for the group. Look for a routed XMX group prefetch log with 24 slots. If the conditions are unmet, ordinary GPU scheduling remains in use.

Use a fresh shell without the above overrides to return to the default behavior. Neither mode adds a replacement matrix kernel or fixes the arithmetic error.
