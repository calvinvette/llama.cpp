# Jetson AGX Orin Phase 3 quantized math

This qualification uses the same Orin, CUDA 12.6.68, SM87 build switches and Tess main GGUF as the [Phase 1 baseline](jetson-orin-baseline.md). The stock reference is `57577675aaefbc37119e7246f526843af2f44836`. The [Phase 2 record](jetson-orin-sm87-qualification.md) describes device placement and memory policy.

## CUDA routes and scale application

- Dense `MUL_MAT` dispatch in `ggml-cuda.cu` tests MMVQ, few-row MMQ and MMQ before the applicable BLAS route. Routed `MUL_MAT_ID` has separate shape predicates and reads expert IDs. Its MMQ path groups activation rows by expert and scatters the result back to the original token and slot. Its MMVQ paths use the selected expert to address the original packed weights.
- Tess contains NVFP4 and Q8_0 expert projections. NVFP4 stores 64 E2M1 values per 36-byte block, with four UE4M3 scales for groups of 16 values. Each scale group packs its lower and upper eight values as matching low and high nibbles. On SM87 `mmq.cu` uses Q8 activations for this packed format. The Blackwell native FP4 route is gated by compute capability. `convert.cu` provides the floating-point unpacking used by conversion paths.
- The separately stored F32 weight scale is indexed by expert ID and is applied to the dot product in the MMQ or MMVQ epilogue when folded. The unfused route applies it in the scaling epilogue. This scale is distinct from the within-block UE4M3 scales and from the model's expert routing weight. The stock routed BLAS-compatible path gathers activations, runs individual expert projections, scatters results and applies the scale.
- The baseline HTTP trace recorded 49/49 Tess layers offloaded. For the 512/64 request, Nsight recorded 868 ms across MMQ kernels, including 622 ms in the NVFP4 J32 variant. MMVQ accounted for 2281 ms of kernel time over the complete request. For the 2048/128 request, the NVFP4 J32 variant accounted for 2467 ms. Q8_0 and NVFP4 templates both occur in the trace. The attention code dispatched `flash_attn_tile` in prefill and `flash_attn_ext_vec` in decode.

## Independent oracle and tail fix

The oracle read exact blocks from Tess tensors `blk.0.ffn_down_exps.weight` (NVFP4) and `blk.20.ffn_down_exps.weight` (Q8_0). It decoded the bytes independently in NumPy and accumulated dots in FP64 before conversion to F32. It used the actual NVFP4 expert scales, with differing scales across the selected IDs. The CUDA upload and readback compared packed blocks, IDs and scales exactly. The oracle exercised dense and routed layouts with K=1152, M in {129, 2304}, and N in {1, 4, 7, 17, 129, 512}. It used eight distinct expert choices per token from the 128-expert bank. M=129 exercises a partial output tile. The comparison used the backend test contract of NMSE at most `5e-4`.

The initial CUDA oracle failed only for routed M=129, N=1. NVFP4 reached NMSE `1.487e-2` and Q8_0 reached `1.101e-2`. The single-token kernel treated the whole token stride as its output-row bound, so a tail row could reach the next expert slot. The correction carries the actual matrix row count to the kernel, clamps tail loads to an existing row and limits writes to valid output rows. It also clamps tail loads in the multi-token routed kernel.

| Check | Stock | With row fix |
| --- | ---: | ---: |
| Added backend regression cases | 2/4 | 4/4 |
| Filtered CUDA vs CPU matmul suite | 297/297 before adding regressions | 301/301 |
| Independent CUDA cases | 46/48 | 48/48 |
| Worst CUDA NMSE for NVFP4 | 0.014867 | 0.00001545 |
| Worst CUDA NMSE for Q8_0 | 0.011011 | 0.00001599 |

```sh
"$BIN/test-backend-ops" test -b CUDA0 -o MUL_MAT,MUL_MAT_ID \
  -p 'type_a=(q4_K|q8_0|nvfp4).*n=(1|4|7|16|17|65|129|512),'
```

## Prefill trial

The J16 trial uses the existing 16-column MMQ template for SM87 NVFP4 routed matmul with K=1152, M=2304, N=512, 128 experts and eight selected experts. It checks shared-memory capacity before overriding the stock J32 selection. All other shapes follow their original selection. The cuBLAS comparison uses the production conversion and per-expert fallback code for the same routed operator. The variants link the rebuilt CUDA objects against the same pinned build, with separate shared libraries and the original CMake compile flags.

The quality check reads the first 512 tokens of the pinned `docs/build.md` corpus, then captures logits after prefill and after eight single-token teacher-forced steps. Perplexity uses the same corpus in four 512-token chunks. The quality gates are unchanged top-1 IDs, normalized logit squared error at most `5e-4`, and relative perplexity drift at most 0.2%. The two stock repetitions, the row fix and the tile trial all produced byte-identical logits for nine rows of 200,058 entries and perplexity of 4.4815.

The PP512 trace confirmed that the affected Tess projections moved to J16 and the other NVFP4 projections still used J32. The J16 kernel used 95 registers per thread and 46,144 bytes of dynamic shared memory. J32 used 124 registers per thread and 48,256 bytes. Both used 256 threads per block. The routed cuBLAS trace showed NVFP4-to-FP16 dequantization, Ampere half GEMM, and the expert scale epilogue. The cuBLAS result passed the independent oracle at NMSE `3.153e-6`.

## Performance decision

Three alternating runs compared J32 with J16, both with the row fix. Each operator sample is the median of 11 synchronous computations after warmup. The overall median for the routed prefill operator was 6.252 ms with J32, 9.462 ms with J16, and 24.364 ms with the routed cuBLAS path. The ranges across run medians were 6.217-6.341 ms, 9.405-9.565 ms and 24.008-26.774 ms, respectively.

For the one-token routed MMVQ sample, the row fix measured 0.750 ms with a 0.746-0.751 ms range. Stock measured 0.807 ms with a 0.623-0.809 ms range. The eight selected expert matrices contain 11,943,936 packed weight bytes. That is 15.9 GB/s of logical weight bandwidth at 0.750 ms. This estimate includes the cost of the whole operation and describes logical traffic rather than hardware DRAM transactions.

The native bench re-ran PP512, PP2048, TG64, TG128 and both combined shapes. The HTTP client re-ran both Phase 1 shapes with one and two slots, using one warmup and one measured group per shape at each alternation. All 36 measured Tess streams met the Phase 1 request checks. The fixed build also passed eight measured streams each on Qwen3 and Gemma at two slots. The sample supports the schedule decision and the prior [Phase 1 baseline](jetson-orin-baseline.md#http-workloads) provides the larger latency-tail sample.

| Native workload | J32 median (tok/s) | J16 median (tok/s) |
| --- | ---: | ---: |
| PP512 | 411.92 | 386.85 |
| PP2048 | 383.60 | 362.88 |
| TG64 | 20.76 | 20.82 |
| TG128 | 20.90 | 20.91 |
| PP512+TG64 | 130.65 | 128.51 |
| PP2048+TG128 | 184.31 | 179.92 |

| HTTP slots | Prompt / output | Aggregate J32 / J16 (tok/s) | TTFT J32 / J16 (s) |
| ---: | --- | ---: | ---: |
| 1 | 512 / 64 | 13.149 / 13.168 | 1.983 / 1.976 |
| 1 | 2048 / 128 | 9.998 / 9.822 | 6.770 / 6.985 |
| 2 | 512 / 64 | 16.664 / 16.524 | 3.596 / 3.661 |
| 2 | 2048 / 128 | 11.545 / 11.323 | 13.424 / 13.861 |

Tegrastats reported peak system use up to 21,755 MiB for J32 and 21,555 MiB for J16. The maximum temperatures were 63.0 C and 62.7 C. The two-slot runs preserve the same context reservation, so these are observed system peaks including load and cache effects.

Keep the MMVQ row fix and stock MMQ dispatch. Drop J16 because it increased isolated operator time by 51% and reduced native prefill by 5-6%, with a repeatable loss on the long HTTP workloads. Keep cuBLAS available through the existing fallback.

Raw inputs, reproductions, logs and profiler exports are under `$HOME/jetson-orin-phase3`. The original Tess service was restored and passed `/health` on port 8787.
