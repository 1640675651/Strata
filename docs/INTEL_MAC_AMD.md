# Strata on an Intel Mac with an AMD GPU (Metal)

This page is for people with an Intel Mac that has a Radeon GPU with its own memory. It says what this branch changed so that
Strata runs there, how to build and start it, how fast it is, and where it stops. **Status: experimental.** It was built and
measured on one machine, with three files of one model:

| | |
| --- | --- |
| Mac | MacBook Pro, Core i9-9980HK (8 cores, AVX2), 64 GB RAM |
| GPU | Radeon Pro 5500M, 4 GB of its own memory (VRAM), PCIe x16 |
| System | macOS 13.7.6, Xcode 15.2 |
| Model | Qwen4-35B-A3B: Q4_K_M from `ggml-org` (three GGUF files, 32.9 GB), and Unsloth's UD-Q4_K_M (35.2 GB) and UD-IQ4_XS (32.0 GB) |

> **On this page:** [Results](#results) · [Unsloth's files](#unsloths-files) · [The problem](#the-problem) · [How it runs](#how-it-runs-now) ·
> [What we changed](#what-we-changed-step-by-step) · [Lessons about the Radeon](#lessons-about-metal-on-this-radeon) ·
> [Build and run](#build-and-run) · [Accuracy](#accuracy) · [Limits](#limits) · [Switches](#switches)

## Results

"Reading" is the speed at which the prompt is processed. "Writing" is the speed of the answer. Both are in tokens a second. This table is
for the `ggml-org` file.

| Case | Reading | Writing |
| --- | ---: | ---: |
| 2,048 tokens of code, 32K window | 680 | 27.0 |
| 2,048 tokens of code, 64K window | 732 | 25.6 |
| 4,096 tokens of code, 256K window | 730 and 732 | 27.3 |
| 261,900 tokens, 256K window (full) | 442 | 21.3 |
| 130,800 tokens, 128K window (full), before the last writing step | 458 | 18.5 |

Two numbers in a cell are two runs. The full 256K prompt took 599 seconds until the first token.

For comparison, llama.cpp with the same split (experts on the CPU, the rest on the Radeon) wrote 10.5 tokens a second and read
36 to 43 on this Mac when we began. That was a llama.cpp we had already patched for this machine. Its prompt speed was improved
later (to about 115 at best), so the reading figures are not a comparison of the two programs today.

## Unsloth's files

UD-Q4_K_M and UD-IQ4_XS run from the two files as they were downloaded. No second copy of the model is written, only a small folder
(77 MB and 413 MB) that says where the tables are in the file. All three files, measured in turn on one day:

| | `ggml-org` Q4_K_M | UD-Q4_K_M | UD-IQ4_XS |
| --- | ---: | ---: | ---: |
| Size of one expert | 1.77 MB | 1.84 to 2.30 MB | 1.70 MB |
| Reading, 2,048 tokens, 32K window (range of four runs) | 677 to 732 | 639 to 679 | 615 to 639 |
| Writing, same runs | 25.1 to 26.7 | 25.4 to 25.5 | 26.7 to 27.1 |

UD-Q4_K_M with a 128K window: 16,384 tokens read at 622 and wrote at 23.5 (`ggml-org`: 651 and 25.1); 65,536 tokens read at 538 and
wrote at 19.0, with the CPU's clock lowered by the heat.

- **Mixed formats.** UD-Q4_K_M stores its experts in four formats (IQ4_XS, Q4_K, Q5_K, Q6_K), different from layer to layer. Both chips
  have prompt kernels for each. At start the Radeon's are compared with plain floating-point results.
- **Writing follows the size of the experts.** The CPU reads them from RAM at about 28 GB/s in every format, and that is the limit.
- **Reading** is slower for IQ4_XS: its values need 16-bit arithmetic on the CPU. The Radeon takes a larger share in those layers.
- **Tables in Q5_K and Q6_K** (UD-IQ4_XS: some attention inputs, hyper-connections, the output head) are sent to the Radeon as Q8_0, made at
  each start.

## The problem

Strata's Metal engine was written for Apple Silicon. Four things are different here:

1. **Two memories.** On Apple Silicon the CPU and the GPU share one memory. The Radeon has 4 GB of its own, and everything else
   reaches it over PCIe (6.9 GB/s measured for copies from RAM to VRAM).
2. **The model does not fit.** The routed experts alone are 18.1 GB. The other weights the Radeon needs are about 2.4 GB.
3. **An older Metal.** macOS 13 on a Radeon has no `bfloat`, no `simdgroup_matrix` and no MetalPerformancePrimitives, which the
   fast prompt kernels use.
4. **An x86 CPU.** The Mac build left out Strata's AVX2 code.

## How it runs now

- **Radeon:** everything except most routed experts: attention, the recurrent (GDN) layers, hyper-connections, the router, the
  shared expert and the output head. Its weights are copied into VRAM once, at start.
- **CPU:** the routed experts, 8 threads with AVX2, straight from the mapped model file. They are not copied.
- **Spare VRAM:** holds the experts that are used most. The set changes while the model runs.
- **SSD:** the n-gram table (11.5 GB), a few rows at a time.

**Writing.** Each token goes through 40 layers, and in each one the Radeon and the CPU take turns: the router picks 8 of 256
experts, the Radeon computes the ones it holds, the CPU the others. One token takes about 37 ms: about 19 ms Radeon, 15 ms CPU,
and 3 ms for hand-overs and the gap between tokens.

**Reading.** The prompt is cut into groups of 1,024 tokens (fewer when VRAM is short). Two groups run at once: while the CPU does
the experts of one, the Radeon works on the other. The Radeon also computes the busiest experts of each layer, about 55% of the
expert work, which it copies in from the model file as it goes.

**Long contexts.** From about 64K tokens on, the 8-bit K/V store is kept in RAM, because it would take too much of the 4 GB. The
Radeon keeps the small summary keys it needs to choose the relevant parts of the context, and copies in only the parts it chose
(134 MB of VRAM while reading).

## What we changed, step by step

Speeds are from the measurements made with each commit, before and after. The test prompts were not the same in every row.

| Commit | What it does | Effect (tokens a second) |
| --- | --- | --- |
| `c5c34f5` | The port: Radeon with private memory, experts on the CPU with AVX2, busiest experts in spare VRAM, prompts in groups of 512 with matrix kernels on both chips | first version read 36 and wrote 16.5; with everything in this commit 158 and 20.4 |
| `2a35268` | Two prompt groups at once | reading 154 → 298 at 4,096 tokens |
| `ca7d4f9` | 8-bit weights rearranged in VRAM so that they load faster | writing 20.8 → 23.3 |
| `5e122da` | 8-bit dot products on the Radeon, and the busiest experts computed there while reading | reading 299 → 405 at 4,096 |
| `29b05d2` | Faster AVX2 kernels; n-gram rows read ahead from the SSD | reading 402 → 427 at 4,096 |
| `ddd5ebf` | Faster choosing step and attention for long prompts | reading 416 → 455 at 16,384 |
| `51bc325` | Better 8-bit matrix kernels on the Radeon | reading 456 → 499 at 16,384 |
| `465bea1` | Experts copied beside the running kernels, groups of 1,024 | reading 498 → 673 at 4,096 |
| `c26dc07` | The CPU multiplies 8 tokens side by side | reading 666 → 688 at 16,384 |
| `55b2c99` | Better order of the CPU's work | about 1% less CPU time, no change that shows in whole prompts |
| `e1aa536` | K/V of long contexts in RAM | full 128K: reading 180 → 458, writing 14.8 → 18.5; full 256K: reading 50 → 375, writing 4.0 → 16.7 |
| `159dd40` | Shorter hand-overs, more experts in VRAM while writing | writing 21.3 → 27.0; full 256K 16.7 → 21.3 |

### The 8-bit dot product

The Radeon has an instruction that multiplies and adds four pairs of 8-bit numbers at once (`v_dot4_i32_i8`). Metal on macOS has no
way to ask for it. The engine therefore compiles the kernel with a harmless placeholder instruction, replaces that instruction in
the compiled file, and loads the result. It does this only on GPUs named 5500 or 5300, because a GPU without the instruction could
hang. At every start each of these kernels is compared with the CPU's result. If one is wrong, the engine uses the normal kernels.

### Shorter hand-overs while writing

The Radeon used to stop at every wait for the CPU, 40 times a token, and starting again was slow. Now it keeps looking at a place in
RAM for the CPU's result, for a limited time. In the other direction, the CPU starts as soon as a mark and a checksum in RAM say
that the data is complete.

## Lessons about Metal on this Radeon

These cost us the most time. They may help with other engines too.

- **`supportIndirectCommandBuffers = YES` made kernels up to 5.5 times slower.** It is off on a GPU with its own memory.
- **Small writes into VRAM slow down a long read by about 20%.** The large matrix steps write their results to RAM instead.
- **Rows of 8-bit blocks load slowly as the file stores them** (100 of 187 GB/s). With the codes in one run and the scales behind
  them, the same bytes load much faster.
- **Shared and mapped buffers are read over PCIe each time.** Weights must be copied into private buffers.
- **Steps in a concurrent encoder gave wrong results without the right barriers.** Most paths use a serial encoder.
- **A sum over a threadgroup array was wrong** when the loop's limit depended on `threads_per_simdgroup`. A constant limit is right.
- **Metal lists no GPU to a program that is not linked with CoreGraphics.**
- **A loop on the GPU that waits for the CPU must have a limit**, or macOS ends the command with a timeout.
- **The clock drops when the GPU gets short pieces of work.** Measure after a warm-up.

## Build and run

`setup.sh` and the released packages do not support Intel Macs. Build from this branch by hand, in the repository's folder. You need
Xcode's command line tools, CMake, Ninja and Python 3, about 22 GB of free disk beside the downloaded model (1 GB for Unsloth's files), and Apple's
[metal-cpp for macOS 15.2](https://developer.apple.com/metal/cpp/files/metal-cpp_macOS15.2_iOS18.2.zip), unpacked. We used this
version of metal-cpp with the macOS 14.2 SDK.

**1. Build the engine**

```sh
cmake -S engine/metal -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_DEPLOYMENT_TARGET=13.0 \
      -DMETAL_CPP_DIR=/path/to/metal-cpp -DSTRATA_GEOMETRY=q4_lite -DSTRATA_BUILD_DS4_METAL=OFF
ninja -C build strata
```

**2. Prepare the model** (once).

*Unsloth's files* need no copy. Keep both files in one folder:

```sh
python3 -m venv venv && venv/bin/pip install numpy jinja2 regex
venv/bin/python terminal/tools/qwen4_direct.py --gguf /path/to/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --out model
```

In `strata.json` below, `--pack` is then `model/pack`, `--native` is file 1 and `--ple-gguf` is file 2 of the download.

*The `ggml-org` file* needs a copy in another layout. The first command copies the weights into the layout Strata expects. It does not
compress them again:
we compared all 1,021 tables of the new file with the download, and they are the same byte for byte. The second one writes a small
pack beside it (0.8 GB).

```sh
python3 -m venv venv && venv/bin/pip install numpy jinja2 regex
venv/bin/python terminal/tools/qwen4_split_gguf.py \
    --gguf /path/to/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf --out model/trunk40.gguf
venv/bin/python terminal/tools/iq_pack.py --gguf model/trunk40.gguf --out model/pack --compat-bf16
```

**3. Write `strata.json`** in the repository's folder, with full paths. Keep file 2 of the download: the n-gram table is read from it.

```json
{
 "exe": "/repo/build/strata",
 "args": ["--pack", "/repo/model/pack",
          "--native", "/repo/model/trunk40.gguf",
          "--ple-gguf", "/path/to/Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf",
          "--mmap-experts", "--expert-cache", "64",
          "--expert-profile", "/repo/terminal/data/qwen4_strp_ranks.bin",
          "--prefill", "auto", "--spec", "2", "--suffix-draft", "0",
          "--max-context", "131072"],
 "cwd": "/repo",
 "tokenizer": "/repo/model/pack/tokenizer",
 "model_name": "qwen4-35b-a3b-q4_k_m",
 "log": "/repo/strata-serve.log",
 "lib_dirs": [], "port": 8080, "backend": "metal", "open_browser": false
}
```

**4. Start the server**

```sh
cd terminal && ../venv/bin/python serve/server.py --engine strata --config ../strata.json --port 8080
```

The chat page is at `http://127.0.0.1:8080`, the OpenAI-style API at `http://127.0.0.1:8080/v1`. Ctrl+C stops the server. The first
start after a build compiles the kernels and took about 50 seconds; later ones took about 15.

`--max-context` sets the window. 32K, 64K, 128K and 256K were tested. Larger ones start, but were very slow in the first version
and have not been measured since.

## Without the GPU

`STRATA_CPU_ONLY=1` runs the whole model on the CPU: all layers, the experts, the output head and the sampling. No Metal device is
opened. It needs a CPU with AVX2, FMA and F16C.

```sh
STRATA_CPU_ONLY=1 build/strata ...   # the same arguments as with the GPU, without --mtp, --draft dflash2 and --batch
```

For the chat server, set the variable before starting it. Pictures work too; `"gpu": false` in the config's `vision` section keeps their
reader off the GPU as well.

Measured on this Mac (UD-Q4_K_M, 2,048 tokens of code, 64 new tokens, 8 threads, tokens per second):

| | Reading | Writing | AVX2 use, reading | AVX2 use, writing |
| --- | --- | --- | --- | --- |
| Strata, CPU only | 103 | 8.4 | 34% | 3.5% |
| llama.cpp, our AVX2 build | 58.6 | 7.0 | 19% | 2.7% |
| Strata with the Radeon | 649 | 24.5 | | |

AVX2 use is the share of 858 billion multiplications a second, what the 8 cores reach in a loop of 4-bit products. 8-bit
weights, which most matrices outside the experts have, need two instructions for 16 products: they can reach 54% of it at most, and our
kernel alone reaches 45 to 48%. By layer type, while reading:

| Work | Share of the time | AVX2 use |
| --- | --- | --- |
| Experts | 28% | 42% |
| Recurrent layers: state, with its projections | 29% | 33% |
| Recurrent layers: other matrices | 8% | 37% |
| Attention: matrices | 8% | 39% |
| Attention: keys and values | 4% | 22% |
| Mixing of the residual streams | 15% | 26% |
| Router and shared expert | 5% | 33% |
| N-gram block | 1% | 27% |

Writing waits for RAM, not for arithmetic: each token reads about 3 GB of weights, which at 8.4 tokens a second is 25 of the 31 GB/s this RAM
delivers. `--suffix-draft 3` helps where text repeats, because several tokens then share one read: 8.4 → 13.0 on a code prompt, same output.

The 64 tokens were the same as with the Radeon, and so were 48 after a 6,000-token prompt. On 1,024 tokens of two texts the loss was
0.008 ± 0.006 above the GPU's, and the distance to llama.cpp was the same (KL 0.06). `STRATA_METAL_PROFILE=1` prints the time of each layer
type; with `STRATA_CPU_PEAK_GMACS=858` also its AVX2 use.

## Accuracy

The result is not bit-identical to other engines, because the CPU and the Radeon round differently, and which of them computes an
expert depends on what is in VRAM.

- **8-bit hyper-connections.** The file stores 122 of these tables in 16 bits. Strata's Metal engine rounds them to 8 bits when it
  loads the model (184 MB), here as on Apple Silicon. All numbers on this page include that. `STRATA_HC_Q8=0` keeps the 16-bit
  tables; it was not tested on this Mac.
- **Against llama.cpp** (first version, two texts): the average loss was 2.09 and 1.39, llama.cpp's CPU result 2.11 and 1.40. The
  difference in probabilities (KL 0.04 to 0.07) was close to the one between llama.cpp's own CPU and GPU results (0.03 to 0.04).
- **Unsloth's files** against llama.cpp's CPU result for the same file: KL 0.05 on average for both (two texts, 254 tokens). The average loss
  on 1,024 tokens of two other texts was 1.673 (`ggml-org`), 1.659 (UD-Q4_K_M) and 1.668 (UD-IQ4_XS), each ± 0.01 against the first: too
  close to call one better.
- **Each later step** was compared with the one before, and the differences stayed in that range. The last one: KL 0.013, loss
  -0.003 ± 0.006.
- **Several steps are bit-identical** when the same experts are in VRAM: `2a35268`, `c26dc07`, `55b2c99`, `e1aa536` and `159dd40`.
- **Long prompts:** five facts hidden in a 64K document were all found.

In practice, the text can take another turn where two words are almost equally likely.

## Limits

- **Tested on one Mac only.** Another Radeon should fall back to the slower kernels, but nobody has tried one. We do not know how
  little RAM is enough; this Mac has 64 GB.
- **Three model files.** The fast prompt path takes experts in Q4_K, Q5_K, Q6_K and IQ4_XS, gate and up of a layer in one format. Other files of
  this model were not tried. `.strata` files, Hadamard-folded files and Loop adapters are
  refused on a GPU with its own memory. The general kernel test fails here for IQ4_NL, IQ4_XS, IQ3 and NVFP4 weights. Of these the files
  above use only IQ4_XS, for experts, and those kernels were compared with plain floating-point results separately.
- **Not tested:** images, draft models (MTP, DFlash2) and several requests at once.
- **Heat.** After a minute or more of steady load macOS lowers the CPU's clock (to about 40% in our long runs). Reading and
  writing get slower until the Mac has cooled down.
- **VRAM is used almost completely.** Other programs that need the Radeon make it slower.
- **A stalled CPU ends the engine.** If the CPU stops for more than about half a second at the wrong moment while writing, the
  engine ends with an error. `STRATA_METAL_LOOK=0` avoids this and costs about 3 ms a token.
- **Saved sessions** of builds before `ddd5ebf` are refused.

## Switches

All are environment variables. The defaults are what we measured as best on this Mac; the switches are for tests.

| Variable | Meaning |
| --- | --- |
| `STRATA_METAL_EXPERT_CACHE_MB` | VRAM for the busiest experts; `0` turns it off. Default: what is free |
| `STRATA_METAL_EXPERT_LEND=0` | do not use the prompt's work space for more experts while writing |
| `STRATA_METAL_CPU_THREADS` | threads for the experts |
| `STRATA_METAL_PROMPT_CHUNK` | tokens in a prompt group; `0` = the old path with 8 tokens |
| `STRATA_METAL_PROMPT_PAIR=0` | one prompt group at a time |
| `STRATA_METAL_PROMPT_EXPERTS=0,0,0` | no routed experts on the Radeon while reading |
| `STRATA_METAL_PROMPT_COSTS=auto` | share the prompt's experts between CPU and Radeon by this Mac's speeds instead of fixed limits. They are measured at the first start (19 s with 8 threads) and kept in `~/.cache/strata-metal/speeds-*.txt`, one file for each number of CPU threads; delete it to measure again. Off by default |
| `STRATA_METAL_PROMPT_ATTN=0` | the old attention kernel for prompts |
| `STRATA_METAL_KV_RAM` | K/V in RAM: `0` no, `1` the codes, `2` their scales too. Default: `1` for windows of about 64K and more |
| `STRATA_METAL_DP4A=0` | no 8-bit dot products |
| `STRATA_METAL_PACKED=0` | keep the file's weight layout in VRAM |
| `STRATA_METAL_OUT_RAM=0` | results of the large matrix steps in VRAM |
| `STRATA_METAL_LOOK=0`, `STRATA_METAL_MARK=0` | the slower, plain hand-overs |
| `STRATA_METAL_AHEAD=0`, `STRATA_METAL_CONC=0` | do not prepare the next token early; no overlapping steps on the Radeon |
| `STRATA_CPU_ONLY=1` | everything on the CPU, see [Without the GPU](#without-the-gpu) |
| `STRATA_METAL_PROFILE=1` | print how long the CPU and the Radeon took |

## Where the code is

| File (in `engine/metal`) | What it holds |
| --- | --- |
| `src/mtl_rt.mm` | memory, hand-overs, the dot product replacement |
| `src/engine/window.cpp` | writing, weight upload, VRAM planning |
| `src/engine/prompt_big.inc`, `kernels/prompt_ml.metal` | reading in large groups |
| `src/engine/cpu_moe.hpp`, `src/engine/cpu_gemm.cpp` | the experts on the CPU |
| `src/engine/cpu_window.cpp`, `src/engine/cpu_simd.hpp` | the model without the GPU, and its AVX2 kernels |
| `src/engine/expert_slots.hpp` | which experts are in VRAM |
| `src/gguf_lite.cpp` | several GGUF files as one, and joined tables as their parts |
| `kernels/qsa2.metal`, `kernels/gemv.metal` | attention for prompts, matrix kernels for writing |
