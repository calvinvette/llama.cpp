# Jetson AGX Orin Phase 2 qualification

Tests use the stock Phase 1 build at `57577675aaefbc37119e7246f526843af2f44836` on L4T 36.4.4 and CUDA 12.6.68. The [Phase 1 baseline](jetson-orin-baseline.md) records the build, model files and HTTP workload.

## Device discovery and buffer policy

- CUDA enumerated one Orin device with compute capability 8.7 and 16 SMs. It reported 49,152 bytes of default shared memory per block, 166,912 bytes with opt-in, and 65,536 registers per block. CUDA reports integrated memory, host mapping and cooperative launch support.
- The CUDA CMake build selected architecture 87. `cuobjdump --list-elf` listed 152 `sm_87` device images. In `common.cuh`, SM87 meets the Ampere MMA guard and falls below the Blackwell MMA guard.
- A probe against the pinned GGML libraries reported `CUDA0` as `GGML_BACKEND_DEVICE_TYPE_IGPU`. Its device buffer passed `ggml_backend_dev_supports_buft`. Its CUDA host buffer was rejected. In `ggml-cuda.cu`, `ggml_cuda_init` sets the device type from `cudaDeviceProp::integrated` and separately disables direct use of CUDA host buffers because of reported output corruption. `ggml_backend_cuda_device_supports_buft` and the graph executor use that separate flag.
- The Linux allocation query in `ggml_backend_cuda_device_get_memory` uses the runtime integrated property to select the UMA read of `/proc/meminfo` after a successful CUDA memory query. The stock device allocator calls `cudaMalloc` under the default environment. CUDA host buffers are accounted for separately.

## Observed dispatch

Set `BIN` and `MODEL` as in Phase 1. Capture separate Gemma, Qwen and Tess processes with Nsight Systems. Use `PP=512 TG=0` for prefill and `PP=0 TG=8` for decode.

```sh
nsys profile --trace=cuda --cuda-graph-trace=node --sample=none --cpuctxsw=none \
  --export=sqlite --output="$TRACE" "$BIN/llama-bench" -m "$MODEL" \
  -ngl 99 -p "$PP" -n "$TG" -r 1 -o json
```

Trace counts include the bench warmup and one measured repetition. Kernel names and graph node IDs come from `CUPTI_ACTIVITY_KIND_KERNEL` joined to `StringIds` in the Nsight exports.

| Model | PP512 main quantized matmul (launches / graph launches) | TG8 main quantized matmul (launches / graph launches) | Attention kernel in PP512 / TG8 |
| --- | --- | --- | --- |
| Gemma 3 1B Q4_K_M | `mul_mat_q` (358 / 179) | `mul_mat_vec_q` (1413 / 1256) | `flash_attn_ext_f16` / `flash_attn_ext_f16` |
| Qwen3 4B Q4_K_M | `mul_mat_q` (428 / 214) | `mul_mat_vec_q` (1953 / 1736) | `flash_attn_ext_f16` / `flash_attn_ext_f16` |
| Tess 4.5 NVFP4 | `mul_mat_q` (896 / 448) | `mul_mat_vec_q` (4041 / 3143) | `flash_attn_tile` / `flash_attn_ext_vec` |

The dense traces match the quantized matrix-matrix and matrix-vector routes selected by `ggml_cuda_mul_mat`. Tess additionally ran the `ampere_sgemm_128x128_tn` kernel in prefill. Tess kernel templates contained both Q8_0 and NVFP4 types. Prefill recorded 720 Q8_0 and 176 NVFP4 `mul_mat_q` launches. Decode recorded 3249 Q8_0 and 792 NVFP4 `mul_mat_vec_q` launches. These identify the stock CUDA routes used by the mixed-format main GGUF.

## Fallback checks

The CUDA `SSM_CONV` predicate requires an inner width divisible by 128. A scheduler probe tested an F32 state of shape `[5, 7, 1]` and weights of shape `[3, 7]`. CUDA declined the convolution and the CPU accepted it. The graph scaled the input by two on CUDA0, computed the convolution on CPU, and scaled the result by one half on CUDA0. The same graph handled 16 alternating inputs of 1 and -2 with unit weights and returned exactly 3 and -6 for every output element.

With `CUDA_VISIBLE_DEVICES=` and `-ngl 0`, the same server detected no CUDA device, loaded Gemma into CPU-mapped buffers, and served `Paris` in both normal and streaming requests. The CPU smoke check reported 23 prompt tokens, two completion tokens, a `stop` finish, and a stream terminator.

The stock cooperative softmax in `softmax.cu` uses one block per SM when the large-column shape and runtime capabilities permit it. The pinned backend tests passed four wide-row cases against CPU:

```sh
"$BIN/test-backend-ops" test -b CUDA0 -o SOFT_MAX -p 'ne=\[(200000|200001),'
```

For the two unmasked cases, a launch probe queried `cudaFuncGetAttributes` and `cudaOccupancyMaxActiveBlocksPerMultiprocessor` on the selected callable. It measured 256 threads and 47 registers per thread, 256 bytes of static shared memory and zero dynamic shared memory. The runtime reported five resident blocks per SM, for 80 across 16 SMs. The actual cooperative grid used 16 blocks. Nsight recorded two cooperative `soft_max_f32_parallelize_cols` launches and two regular `soft_max_f32` launches for the masked cases. None of the three profiled model workloads called a cooperative launch.

## Memory and serving checks

The short Gemma diagnostic with the existing Tess service resident passed 16 two-slot groups. System memory peaked at 25,731 MiB and Linux `MemAvailable` reached a minimum of 4,541 MiB. The isolated check restored the Phase 1 stock CUDA configuration on a separate listener and began at 8192 total context. The system had 24,790 MiB of `MemAvailable` after the existing service exited.

Each isolated baseline server had two slots, 8192 total context and FP16 K/V. Two rounds of three groups per shape exercised both Phase 1 workloads. All 72 timed requests across the three models returned the expected usage and finish signal. Every output hash matched an output observed for that model and prompt in Phase 1. The deterministic chat check passed on each model. The Tess process used only the main GGUF. Draft state was zero throughout these runs.

The stock server reported these buffer reservations in MiB. The host column sums the CUDA host model, compute staging and output buffers. System telemetry includes memory outside the reported buffers, including the OS and file cache. The system and CUDA figures describe the same physical memory on Orin.

| Model | GPU layers | CUDA weights | CUDA KV + recurrent | CUDA compute | CUDA host buffers | Peak system RAM | Minimum MemAvailable |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma 3 1B Q4_K_M | 27/27 | 762.54 | 76.00 | 54.52 | 322.03 | 6,029 | 24,306 |
| Qwen3 4B Q4_K_M | 37/37 | 2375.91 | 1152.00 | 81.01 | 329.46 | 6,998 | 23,339 |
| Tess 4.5 NVFP4 | 49/49 | 16330.67 | 743.31 | 168.08 | 496.36 | 22,598 | 7,747 |

The sampled minima for the first and second measured rounds were 24,371 and 24,306 MiB for Gemma, 23,339 and 23,343 MiB for Qwen3, and 7,966 and 7,747 MiB for Tess. Tess released its allocations at teardown and `MemAvailable` returned to 24,083 MiB. The Phase 1 repeated runs provide the longer serving sample.

The context sweep reserves 4096 MiB of sampled `MemAvailable` for the system. Before each 4096-token increase, it subtracts 400 MiB from the last observed minimum to cover the additional Tess KV reservation. A 250 ms runtime check stops a test if available memory falls below the reserve. The sweep covers a bounded range with the same weights and FP16 K/V types.

At each larger context the server ran one measured group for each Phase 1 shape after warmup, then one concurrent pair of near-context requests. Each request used a templated prompt 256 tokens below the per-slot context, and a 128-token generation cap. The client verified overlap, full prompt evaluation, usage, finish reason and stream termination.

| Tess total context | Context per slot | CUDA KV + recurrent (MiB) | CUDA compute (MiB) | Minimum MemAvailable (MiB) | Near-context pair |
| ---: | ---: | ---: | ---: | ---: | --- |
| 8192 | 4096 | 743.31 | 168.08 | 7,747 | Phase 1 workload |
| 12288 | 6144 | 871.31 | 174.08 | 8,582 | Both completed 5888 / 128 |
| 16384 | 8192 | 999.31 | 180.08 | 7,825 | Both completed 7936 / 128 |

Each step added 128 MiB of reserved KV and 6 MiB of reported compute scratch. The different run lengths and cache residency affect the system minima, so the larger-context minima are measured headroom for those requests. At 16384 total context, two of the four short-matrix output hashes differed from the Phase 1 samples. All four passed the usage and stream checks. The 8192 context run matched the baseline outputs and remains the reference for output verification.

## Decision

Keep the stock CUDA dispatch and allocator, including the current CUDA host-buffer policy. The baseline workloads passed with full GPU layer placement, measured memory stayed bounded during repeated requests, and both the mixed graph and CPU-only fallbacks executed successfully. The largest tested Tess configuration used 16384 total context with two slots and retained 7,825 MiB of available system memory at its sampled minimum. The 4096 MiB reserve applies to this qualification sweep.

Raw logs, device probes, exact launch commands and Nsight exports are under `$HOME/jetson-orin-phase2`. The pre-existing Tess service was restored and passed `/health` on port 8787.
