# Jetson AGX Orin plan for llama-server

Target one aarch64 Jetson AGX Orin (Ampere SM87), one CUDA device, and the normal GGUF HTTP serving path. Start on JetPack 6.2 / CUDA 12.6. Qualify JetPack 7 / CUDA 13 separately when a device is available. A successful first release serves an existing dense GGUF correctly, preserves existing CUDA fallbacks, and shows what changed for a real request. Tess adds a separate mixed-format MoE and DSpark qualification. Phases 1-5 have qualification records; Phase 6 remains future work.

## Source review and transfer decisions

| Source | Finding | Decision for llama.cpp |
| --- | --- | --- |
| [Orin port, hardware boundaries and measurements](https://github.com/calvinvette/ninfer-jetson-orin/blob/c756f3f84664cfb6e76c90d664d86cc1c7d88255/README.md) | AGX Orin has 16 SMs and shared LPDDR. Cooperative launch capacity, register pressure, shared memory per block and tile size affect viable schedules. For the reported Q4/Q5 projection, R64C128S2 cut operator time by 37.3% at 1024 tokens. Server-relevant evidence was much smaller: about 3.1% higher prefill throughput in the standalone short workload and effectively unchanged decode. | Query actual device limits. Benchmark prefill, verification batches and one-token decode separately. Treat the tile as a candidate for GGML's different quant blocks, and measure HTTP independently. |
| [Orin experiment ledger](https://github.com/calvinvette/ninfer-jetson-orin/blob/c756f3f84664cfb6e76c90d664d86cc1c7d88255/NINFER_JETSON_ORIN_PORT_EXPERIMENTS.md) | Device allocations and host buffers compete for the same physical RAM. Explicit device allocation worked. INT8 KV increased capacity, while the best draft depth and KV type varied by workload. The follow-on Flash-Next work also encountered storage stalls during expert streaming. | Budget system memory including the page cache, reserve space for the OS, and test the existing KV types. Compare graph and cache policies under comparable I/O and clocks. |
| [SM86 fork](https://github.com/Don-Chad/ninfer-3090/tree/115dee6b4d2df1c2d491da498515bdeb4f7e3f01), [Q8 draft projections](https://github.com/Don-Chad/ninfer-3090/blob/115dee6b4d2df1c2d491da498515bdeb4f7e3f01/src/ops/attn_input_proj/q8/q8_dflash2_attn_input.cu) | Separate Ampere schedules for decode, partial draft tiles and larger matrix products. One launch tunes register use to finish 384 blocks in a single wave on the desktop GPU. The fork combines graph replay, compact batches, quantized KV and real-text draft-depth sweeps. | Keep the strategy of choosing by dimensions and active tokens. Recompute residency for Orin. Preserve GGML's CPU, cuBLAS and other CUDA routes. Measure accepted tokens per unit time across requests. |
| [Upstream NInfer engine](https://github.com/Neroued/ninfer/blob/22c225b6017d228ed21c9bf1464d3d9ff24b46de/docs/maintainer/engine-architecture.md), [speculative decoding](https://github.com/Neroued/ninfer/blob/22c225b6017d228ed21c9bf1464d3d9ff24b46de/docs/maintainer/speculative-decoding.md) | Separates state ownership and accepted-token publication from execution. Shares context and expert resources across active requests. Graph replay requires valid buffers and state transitions. | Keep ggml backend allocation, llama-context sequence state and server-slot ownership intact. Validate reuse, cancellation and partial acceptance at those boundaries. |
| [Upstream Inkling2](https://github.com/Neroued/ninfer/blob/22c225b6017d228ed21c9bf1464d3d9ff24b46de/docs/maintainer/inkling2-model.md), [performance report](https://github.com/Neroued/ninfer/blob/22c225b6017d228ed21c9bf1464d3d9ff24b46de/docs/performance/inkling2-mini.md) | Current upstream includes the base architecture used by Tess. Its relative attention, loop, softcapped experts and DSpark Markov head are more relevant to Tess than Qwen MTP. RTX 5090 kernel results are specific to Blackwell. | Use Inkling semantics for correctness and identify matching GGUF operator shapes. Compare Tess against the same Tess weights. Keep GGUF and the existing Inkling graph builder as the product interface. |

At llama.cpp baseline `57577675aaefbc37119e7246f526843af2f44836`, [Inkling2 Loop](../../src/models/inkling2-loop.cpp), [DSpark](../speculative.md), [Ampere NVFP4 MMQ configurations](../../ggml/src/ggml-cuda/mmq-config-ampere.cuh), [graph replay](../../ggml/src/ggml-cuda/graph.cuh) and a [host-expert cache](../moe-cache.md) already exist. Source presence establishes where to investigate. Execution, numerical correctness and speed on SM87 each need a measurement. Upstream NInfer's artifact format, Qwen schedules, Windows launcher and Blackwell instructions have no role in this port.

## Phase 1. Establish an unchanged server baseline

See the [Phase 1 baseline record](jetson-orin-baseline.md) for the pinned build, workload and measurements.

Build the pinned parent in a separate directory. Use the same switches for each candidate build. On the Orin, start with:

```sh
cmake -S . -B build-orin -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=87 -DGGML_CUDA_GRAPHS=ON -DLLAMA_BUILD_TESTS=ON
cmake --build build-orin -j --target llama-server llama-bench test-backend-ops llama-perplexity
MODEL="$HOME/models/Qwen3-4B-Q4_K_M.gguf/Qwen3-4B-Q4_K_M.gguf"
build-orin/bin/llama-server -m "$MODEL" -ngl 99 -c 4096 -np 1 \
  --host 127.0.0.1 --port 8787 --metrics
```

Use a free port. Wait for /health, check /v1/models, then submit a deterministic chat request to /v1/chat/completions using the advertised ID. Record token counts, finish reason, stream termination, GPU layer placement and actual backend. Exercise one non-Qwen dense GGUF supported by the checkout before promoting a general CUDA change. For MoE use an explicitly named GGUF that fits the device. For Tess record the actual GGUF tensor types, dimensions and scales from metadata, and qualify text first with the main model only.

Record revision, compiler, JetPack/L4T, CUDA, device RAM, power mode, clock policy, temperature and tegrastats over the measured interval. Use a fixed prompt corpus, output cap, sampling settings and KV/context reservation. Measure PP512/TG64 and PP2048/TG128 with llama-bench for attribution. Exercise the same lengths over HTTP with one slot, then two distinct simultaneous requests with sufficient total context. Record median prefill/decode tokens/s, client TTFT, inter-token latency, aggregate output tokens/s and peak system memory. Separate cold load and warm requests. Warm up once and alternate baseline/candidate at least three times. Collect enough requests to report a tail percentile meaningfully.

**Exit:** reproducible baseline commands and results per model, explicit supported/failed route and first error for any failure. Fix a baseline failure before tuning that route.

## Phase 2. Qualify SM87 dispatch and memory handling

See the [Phase 2 qualification record](jetson-orin-sm87-qualification.md) for dispatch traces, memory headroom and fallback results.

Inspect ggml/src/ggml-cuda/{CMakeLists.txt,common.cuh,ggml-cuda.cu}. Confirm the build contains SM87 device code and inspect device discovery and the actual selected kernels. Distinguish compute capability, integrated-device reporting and permitted buffer access. The CUDA backend deliberately disables one integrated-memory fast path due to reported output corruption. Keep its existing behavior unless an isolated lifetime/coherence fix passes alternating writes, reads, graph replay and repeated slot reuse on hardware.

Account for weights, KV, scratch, draft state, host staging and system-available memory together. Establish a measured headroom limit before stepping context upward. Compare stock allocation first. Consider pinned staging, pool changes or cooperative dispatch only for a demonstrated bottleneck. For a cooperative kernel, check device support and resident blocks per SM at its actual shared-memory and register footprint, and fall back if the full grid cannot reside.

**Exit:** correct output on the baseline workloads, clear placement, bounded memory across repeated requests, and a legal fallback on unsupported shapes/devices. If stock behavior meets the gate, record that and advance without a patch.

## Phase 3. Qualify quantized math, then tune one hot path

See the [Phase 3 qualification record](jetson-orin-quant-math.md) for the CUDA row fix, independent oracle and prefill comparison.

Start with ggml/src/ggml-cuda/{ggml-cuda.cu,mmq.cu,mmvq.cu,mmq-config-ampere.cuh,convert.cu,fattn.cu}. Trace MUL_MAT and routed MUL_MAT_ID separately. For Tess inspect per-expert scale application and actual GPU placement for both prefill and decode. SM87 can execute software unpacking with supported arithmetic. It has no native NVFP4/MXFP8 tensor-core path. A source checkpoint label does not determine which blocks survived conversion into the GGUF. If an encountered format lacks a legal kernel, qualify the existing conversion or CPU fallback first. For a new route specify the packed representation, scale, accumulation and output boundary.

Use test-backend-ops against CPU and a small independent FP32/FP64 calculation from decoded GGUF codes/scales at the relevant shapes. Cover single-token, draft-width, large prefill and a partial tile, including multiple selected experts with distinct scales. Compare exact indexing/packing and toleranced numerical outputs. Set tolerances from the operator contract and baseline error before tuning. Compare short-sequence logits and fixed-corpus perplexity on the same GGUF.

Profile a baseline request to select one costly operator. For prefill compare existing MMQ and cuBLAS choices. For decode examine MMVQ and bandwidth. Try a change to tile size, staging or fusion only for the selected operator. Keep it behind a narrow device/type/shape predicate. Repeat Phase 1 and record resource use and both operator and HTTP impact. **Exit:** correct results including tails and an improvement beyond run-to-run variation at the claimed scope. Drop a losing schedule.

## Phase 4. Validate context, graph replay and concurrency

See the [Phase 4 context and replay record](jetson-orin-context-qualification.md) for KV quality and memory measurements, graph timing, and the unresolved mixed-batch logit tolerance failure.

Use src/llama-kv-cache*.cpp, src/llama-context.cpp, ggml/src/ggml-cuda/graph.cuh and tools/server/server-{context,slot-sched}.cpp. Compare default FP16 KV to supported q8_0 K/V with the same context and Flash Attention policy. Measure memory saved, perplexity change, TTFT and generation rate. Compare graphs enabled against GGML_CUDA_DISABLE_GRAPHS=1 in a fresh process. Check replay after batch shape changes, divergent prompts, context reuse and slot release. Trace capture/update cost only if HTTP timings warrant it.

Exercise two interleaved distinct prompts, shared-prefix hits and misses, a cancelled stream followed by slot reuse, and a prompt near the admitted context limit. Compare each sequence to its isolated run. Check logits within the established numerical error and investigate token divergence at close logits. Verify no cross-request tokens, stale KV or missing finish events. **Exit:** reproducible capacity and latency at one and multiple slots, measured graph benefit or a documented default, and passing serving checks.

## Phase 5. Qualify speculation and conditional MoE work

See the [Phase 5 speculation qualification record](jetson-orin-speculation-qualification.md) for repeated depth measurements, serving checks and the target-only deployment decision.

Start with the implementation behind docs/speculative.md and the server's existing draft handling. Establish Tess target-only output before attaching a matching DSpark GGUF. Exercise a small draft-depth sweep including 1, 3 and 7 at short and long output lengths. Record drafted/accepted/emitted tokens, verification cost and wall time. Force or observe full acceptance, partial rejection, first-token rejection and EOS within a proposed block. Check committed tokens and subsequent state against target-only evaluation of the committed prefix. For stochastic decoding use a distributional check. Recheck streaming, cancellation, and simultaneous requests. Qualify vision with the matching projector separately if required for deployment.

For memory-limited MoE only, compare full GPU residency with the existing src/llama-moe-cache.cpp route at bounded cache sizes and CPU shares. Record cache hits, staging time, storage reads, page faults and system memory alongside HTTP timing. Compare cold and warm file cache separately. Shared LPDDR invalidates desktop PCIe assumptions. Discard runs with storage timeouts or thermal throttling for attribution. **Exit:** specify when a draft or cache improves end-to-end serving and when target-only or resident inference wins.

## Phase 6. Release decision and handoff

Rebuild the selected changes and repeat the matching Phase 1 HTTP matrix on JP6. Recheck the CPU fallback and a discrete CUDA GPU where available, preferably SM86. Track JP7 qualification separately with its actual toolkit and driver. For each proposed default, require passing functional gates, a repeatable improvement at its intended workload or a measured capacity gain, and no unexplained regression beyond baseline variation elsewhere. Retain the stock route if results overlap. Publish actual memory limits, quality deltas and tested combinations, and clearly mark unavailable hardware or models as unverified.

Give each implementer one numbered phase, one baseline revision and one named artifact at a time. Their handoff should state the files/symbols inspected, exact build and request commands, measured result, and a keep/drop/defer decision. A failed gate should include the smallest reproduction and the last passing revision. Merge independently reversible changes only after the corresponding gate, so a failing dispatch, graph or cache optimization can be reverted independently.
