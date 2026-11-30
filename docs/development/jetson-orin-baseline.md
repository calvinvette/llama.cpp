# Jetson AGX Orin Phase 1 baseline

This record tracks qualification of the stock CUDA server at revision `57577675aaefbc37119e7246f526843af2f44836` on one SM87 Jetson AGX Orin.
The baseline uses full requested GPU offload, FP16 K and V caches, and CUDA graphs enabled at build time.

## Platform

- NVIDIA Jetson AGX Orin Developer Kit, aarch64, 30,697 MiB of system RAM reported by tegrastats.
- Ubuntu 22.04.5, kernel 5.15.148-tegra, L4T 36.4.4, CUDA 12.6.68. NVIDIA pairs this BSP with JetPack 6.2.1. The `nvidia-jetpack` metapackage is absent on this host. [NVIDIA JetPack 6.2.1](https://developer.nvidia.com/embedded/jetpack-sdk-621)
- GCC/G++ 11.4.0, CMake 3.31.6, Release.
- MAXN mode 0, `schedutil` CPU governor, `nvhost_podgov` GPU governor, dynamic EMC (frequency override 0).
- The stock clock policy was observed with `sudo -n jetson_clocks --show`.

## Build

From the repository root, create a detached worktree and separate build directory.

```sh
WORK="$HOME/jetson-orin-phase1"
mkdir -p "$WORK"
git worktree add --detach "$WORK/source" 57577675aaefbc37119e7246f526843af2f44836
cmake -S "$WORK/source" -B "$WORK/build-orin" -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=87 -DGGML_CUDA_GRAPHS=ON -DLLAMA_BUILD_TESTS=ON
cmake --build "$WORK/build-orin" -j 3 --target llama-server llama-bench test-backend-ops llama-perplexity
BIN="$WORK/build-orin/bin"
```

All four targets built successfully. `llama-server --version` reported build 12853 at `57577675a`. The build used three jobs to limit memory pressure. CMake selected the CUDA 12.6 toolkit and architecture 87. It reported missing NCCL, which applies to multi-device runs, and provisioned the prebuilt UI from its `latest` fallback. `cuobjdump --list-elf "$BIN/libggml-cuda.so"` found 152 device code objects, all for `sm_87`.

## Models and commands

```sh
QWEN="$HOME/models/Qwen3-4B-Q4_K_M.gguf/Qwen3-4B-Q4_K_M.gguf"
GEMMA="$WORK/models/gemma-3-1b-it-Q4_K_M.gguf"
TESS="$HOME/models/Tess-4.5-26B-A3B-GGUF/Tess-4.5-Inkling-2-Mini-NVFP4.gguf"

mkdir -p "$WORK/models"
curl --fail --location --output "$GEMMA" \
  https://huggingface.co/ggml-org/gemma-3-1b-it-GGUF/resolve/f9c28bcd85737ffc5aef028638d3341d49869c27/gemma-3-1b-it-Q4_K_M.gguf
```

For each model, set `MODEL` to its GGUF path and use a free loopback port. Port 18787 was selected because port 8787 was occupied. Before each launch, record file-cache residency with `fincore --bytes "$MODEL"`. For the first load of an unused model, request file-specific cache eviction with `posix_fadvise(..., POSIX_FADV_DONTNEED)` and verify residency again. Start `tegrastats --interval 250` and sample `MemAvailable` from `/proc/meminfo` every 250 ms over the run. Record time from process launch to the first successful health poll as startup time. File residency shows whether the fresh process loaded from a warm OS cache.

```sh
PORT=18787
SLOTS=1
"$BIN/llama-server" -m "$MODEL" -ngl 99 -c "$((4096 * SLOTS))" -np "$SLOTS" \
  --host 127.0.0.1 --port "$PORT" --metrics -ctk f16 -ctv f16 -lv 4 > server.log 2>&1
```

From a second terminal with the same `PORT` and `SLOTS` values, wait for `curl -fsS "http://127.0.0.1:$PORT/health"` to succeed, then run the client. Repeat in a fresh server process with `SLOTS=2` and 8192 total context.

```sh
python3 scripts/bench_jetson_orin_http.py --port "$PORT" --slots "$SLOTS" \
  --rounds 3 --runs 20 --prompts "prompts-${SLOTS}.json" > "http-${SLOTS}.jsonl"
curl -fsS "http://127.0.0.1:$PORT/metrics" > "metrics-${SLOTS}.txt"
```

For the Tess main-model text run, add `--reasoning-effort none --reasoning-budget 0 --smoke-cap 256` to the client command.

The client uses the ID from `/v1/models` for normal and streaming `/v1/chat/completions` checks. It uses temperature 0, seed 42, disables thinking through the chat template, and disables prompt reuse. It constructs fixed text prompts of exactly 512 and 2048 tokens after chat templating. Timed requests ignore EOS and require the full 64 or 128 tokens and a `length` finish. The short factual check allows EOS and verifies the answer, usage, finish reason and stream terminator. Each workload gets one warmup per server process. Each reported latency tail has 60 groups of requests per workload and slot count.

Stop the benchmark server before running `llama-bench`. Use five repetitions of standalone prefill and decode as well as the two combined workloads.

```sh
"$BIN/llama-bench" -m "$MODEL" -ngl 99 -p 512,2048 -n 64,128 \
  -pg 512,64 -pg 2048,128 -ctk f16 -ctv f16 -r 5 -o json > bench.json 2> bench.log
```

Report medians from `samples_ts` for `llama-bench` and server timings for HTTP prefill and decode. Client TTFT measures submission to the first SSE event with generated text. Client inter-token latency measures intervals between generated-text events. Compare event and token counts to detect coalescing. Report nearest-rank p95 for both latencies. Aggregate throughput is total generated tokens per group divided by wall time from the first submission to the last completed stream. Report peak sampled system RAM from tegrastats, minimum Linux `MemAvailable`, and the measured `tj` range.

Phase 1 records the unchanged parent. When comparing a later candidate, replay this matrix with the same weights and settings and alternate parent and candidate at least three times.

## Tess GGUF inventory

The 17,627,963,520-byte Tess main GGUF uses architecture `inkling2_loop`. It has 24 model blocks, 2304 embedding width, and eight active experts out of 128. The inventory has 518 F32, 186 Q8_0 and 40 NVFP4 tensors. The projector and DSpark files are separate from the main model.

| Expert tensor | Shape in GGUF order | NVFP4 blocks | Q8_0 blocks | Companion F32 scale shape and range |
| --- | --- | ---: | ---: | --- |
| `ffn_down_exps.weight` | `[1152, 2304, 128]` | 20 | 4 | `[128]`, 5.34791e-05 to 3.16986e-04 |
| `ffn_gate_up_exps.weight` | `[2304, 2304, 128]` | 20 | 4 | `[128]`, 3.77341e-05 to 2.73769e-04 |

The NVFP4 blocks have one scale tensor per expert weight tensor. The shared `inkling2_loop.expert_weights_scale` metadata value is 8.0. The pinned GGUF reader produced the complete tensor shape and type inventory.

```sh
PYTHONPATH="$WORK/source/gguf-py" /usr/bin/python3 -m gguf.scripts.gguf_dump \
  --json "$TESS" > "$WORK/tess-gguf.json"
PYTHONPATH="$WORK/source/gguf-py" /usr/bin/python3 - "$TESS" <<'PYTHON'
import sys

from gguf import GGUFReader

for tensor in GGUFReader(sys.argv[1]).tensors:
    if tensor.name.endswith("_exps.scale"):
        print(tensor.name, tensor.tensor_type.name, tensor.shape, tensor.data.min(), tensor.data.max())
PYTHON
```

## Results

Qwen3, Gemma and the Tess main GGUF passed the one- and two-slot text routes on CUDA0 with CUDA graphs enabled. The smoke requests returned `Paris` in both response modes with matching token counts and finish reasons. All 1,080 measured requests evaluated the full prompt, reached the output cap and ended with `length` and a `[DONE]` event. Both streams in each two-slot group emitted text before either one finished. The Tess server used only its main GGUF during qualification.

### CUDA placement and startup

| Model | Slots | GPU layers | Smoke prompt / output tokens and finish | Startup (s) | File cache at start (MiB) | Peak system RAM (MiB) | Min. available (MiB) | Tj (C) |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |
| Qwen3 4B Q4_K_M | 1 | 37/37 | 26 / 2, `stop` | 5.044 | 0.0 | 9,030 | 21,322 | 48.0-64.8 |
| Qwen3 4B Q4_K_M | 2 | 37/37 | 26 / 2, `stop` | 2.671 | 2381.6 | 10,098 | 20,261 | 61.6-65.9 |
| Gemma 3 1B Q4_K_M | 1 | 27/27 | 23 / 2, `stop` | 2.134 | 0.0 | 6,632 | 23,723 | 62.0-64.4 |
| Gemma 3 1B Q4_K_M | 2 | 27/27 | 23 / 2, `stop` | 1.870 | 768.7 | 6,909 | 23,444 | 60.5-63.0 |
| Tess 4.5 NVFP4 | 1 | 49/49 | 27 / 11, `stop` | 18.063 | 0.0 | 20,989 | 9,352 | 54.8-65.6 |
| Tess 4.5 NVFP4 | 2 | 49/49 | 27 / 11, `stop` | 18.317 | 7221.4 | 24,540 | 5,776 | 60.3-67.8 |

### HTTP workloads

| Model | Slots | PP / TG | Prefill (tok/s) | Decode (tok/s) | TTFT p50 / p95 (ms) | Inter-event gap p50 / p95 (ms) | Aggregate (tok/s) | Text events / tokens |
| --- | ---: | --- | ---: | ---: | --- | --- | ---: | --- |
| Qwen3 4B Q4_K_M | 1 | 512 / 64 | 1715.9 | 38.6 | 305.1 / 306.8 | 25.8 / 26.3 | 33.0 | 3,840 / 3,840 |
| Qwen3 4B Q4_K_M | 1 | 2048 / 128 | 1698.6 | 36.8 | 1218.1 / 1220.4 | 27.1 / 27.5 | 27.4 | 7,680 / 7,680 |
| Qwen3 4B Q4_K_M | 2 | 512 / 64 | 880.3 | 34.7 | 589.1 / 630.4 | 28.7 / 29.2 | 53.2 | 7,680 / 7,680 |
| Qwen3 4B Q4_K_M | 2 | 2048 / 128 | 1642.5 | 28.3 | 1943.8 / 2605.8 | 31.1 / 31.6 | 39.5 | 15,360 / 15,360 |
| Gemma 3 1B Q4_K_M | 1 | 512 / 64 | 4151.6 | 91.5 | 142.1 / 144.7 | 10.8 / 11.3 | 77.1 | 3,840 / 3,840 |
| Gemma 3 1B Q4_K_M | 1 | 2048 / 128 | 5311.2 | 91.0 | 424.7 / 436.0 | 10.9 / 11.3 | 70.3 | 7,680 / 7,680 |
| Gemma 3 1B Q4_K_M | 2 | 512 / 64 | 2436.8 | 73.9 | 229.8 / 258.5 | 13.4 / 14.0 | 118.1 | 7,680 / 7,680 |
| Gemma 3 1B Q4_K_M | 2 | 2048 / 128 | 2748.8 | 72.6 | 797.7 / 828.8 | 13.6 / 14.2 | 100.6 | 15,360 / 15,360 |
| Tess 4.5 NVFP4 | 1 | 512 / 64 | 306.1 | 19.3 | 1976.1 / 2004.2 | 51.4 / 52.0 | 12.9 | 3,540 / 3,840 |
| Tess 4.5 NVFP4 | 1 | 2048 / 128 | 333.1 | 19.0 | 6626.2 / 6697.4 | 52.6 / 53.1 | 9.9 | 3,180 / 7,680 |
| Tess 4.5 NVFP4 | 2 | 512 / 64 | 164.2 | 14.3 | 3537.3 / 3873.1 | 69.6 / 70.1 | 16.9 | 5,104 / 7,680 |
| Tess 4.5 NVFP4 | 2 | 2048 / 128 | 163.3 | 13.7 | 13370.3 / 13472.0 | 72.2 / 72.6 | 11.6 | 4,980 / 15,360 |

### llama-bench

Rates are median tokens per second. Combined rates count prompt and generated tokens together.

| Model | PP512 | PP2048 | TG64 | TG128 | PP512+TG64 | PP2048+TG128 | Peak system RAM (MiB) | Tj (C) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Qwen3 4B Q4_K_M | 1754.1 | 1692.8 | 41.1 | 41.1 | 302.5 | 477.8 | 8,754 | 63.3-65.8 |
| Gemma 3 1B Q4_K_M | 5429.0 | 6243.1 | 106.1 | 106.6 | 821.8 | 1391.5 | 7,360 | 61.2-62.8 |
| Tess 4.5 NVFP4 | 412.2 | 384.1 | 19.7 | 20.0 | 126.9 | 180.6 | 20,555 | 57.6-64.2 |

### Initial Tess smoke failure

The default 32-token Tess smoke request exhausted its output budget and returned an empty assistant answer. The first client error was `RuntimeError: unexpected smoke-test answer: ''` with either slot count. Reproduce it with the Tess launch command and the client in `--smoke-only` mode using its default settings. Setting `reasoning_effort: none` alone produced the same result. The qualified route uses the explicit effort level, a zero reasoning budget and a 256-token smoke cap. The workload caps are still 64 and 128 tokens.

### Output and measurement notes

The dense models delivered one text event per counted output token in the measured runs. Tess delivered fewer text events, so its client latency describes the gaps between emitted text events. Decode and aggregate rates use the server's completion token count.

Each model produced one output hash per prompt in the one-slot runs. The two-slot runs had multiple output hashes for some repeated prompts. The first Qwen3 prompt differed from its most frequent output in 5 of 60 short groups and 11 of 60 long groups. The corresponding Gemma counts ranged from 4 to 11 of 60 across its four prompt and length combinations. Tess had variants in 7 and 4 of 60 short groups for its two prompts, and stable outputs for the two long prompts.

Raw build output, model metadata, native benchmark results, HTTP streams and tegrastats are under `$HOME/jetson-orin-phase1` on the Orin. The dense runs and the three native benchmarks are under `exclusive/`. The qualified Tess HTTP runs are under `tess-text/`. The pre-existing service was restored and passed `/health` on port 8787.
