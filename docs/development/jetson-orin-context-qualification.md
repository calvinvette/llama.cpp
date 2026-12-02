# Jetson AGX Orin Phase 4 context and replay qualification

This run uses the Phase 1 SM87 build at `57577675aaefbc37119e7246f526843af2f44836` with the Phase 3 CUDA row fix from `795e6d63c`. The test models were the [baseline](jetson-orin-baseline.md) Tess main GGUF and Qwen3 4B Q4_K_M. All runs used the same Orin, L4T 36.4.4, CUDA 12.6.68 and MAXN power mode with dynamic GPU clocks.

## Context and graph contracts

- `llama-kv-cache.cpp` allocates per-layer key and value buffers in their requested types and tracks occupied cells by sequence. The SWA implementation in `llama-kv-cache-iswa.cpp` separates the full and sliding caches. The Tess context also reserves recurrent state.
- `llama-context.cpp` requires Flash Attention for the quantized V path. The server read the same Flash Attention policy and per-slot context under both cache types, so the memory comparison uses identical reservation.
- The CUDA backend captures after a compatible graph reaches a stable shape and rechecks properties before replay. `graph.cuh` reads `GGML_CUDA_DISABLE_GRAPHS` at process scope. The GGML graph reuse count in the server log is a different counter from CUDA graph capture.
- `server-slot-sched.cpp` chooses free slots and can restore a prefix state from the host prompt cache. `server-context.cpp` uses the common token prefix and a compatible checkpoint to decide which positions to reuse. Slot release makes the slot available for the next request.

## Measurement setup

All servers requested full GPU offload, enabled Flash Attention, and reserved 4096 tokens per slot. The Phase 1 HTTP harness submitted short and long chat workloads targeting 512 prompt / 64 output tokens and 2048 prompt / 128 output tokens. Each KV, graph and slot combination used a fresh process. Each workload had a warmup followed by three measured request groups. The archived traces include individual requests and 250 ms samples from `tegrastats` and `/proc/meminfo`.

Use the Phase 1 build flags with a checkout containing `795e6d63c`. The original run reused the Phase 1 binaries and pointed `LD_LIBRARY_PATH` at the separately rebuilt CUDA library from Phase 3.

```sh
"$BIN/llama-server" -m "$MODEL" -ngl 99 -fa on -ctk "$KV" -ctv "$KV" \
  -c "$((4096 * SLOTS))" -np "$SLOTS" --host 127.0.0.1 --port 18787 --metrics -lv 4

python3 scripts/bench_jetson_orin_http.py --port 18787 --slots "$SLOTS" \
  --rounds 3 --runs 1 --prompts "$TRACE/prompts.json"
```

Use `KV=f16` or `KV=q8_0` for both caches. For the graphs-off comparison, launch the server with `GGML_CUDA_DISABLE_GRAPHS=1`. The graphs-on launches unset this variable. Tess used the Phase 1 request settings `--reasoning-effort none --reasoning-budget 0 --smoke-cap 256`.

Perplexity uses the same fixed corpus as Phase 3, the stock checkout's `docs/build.md` at the pinned revision, over four 512-token chunks.

```sh
"$BIN/llama-perplexity" -m "$MODEL" -ngl 99 -fa on -ctk "$KV" -ctv "$KV" \
  -c 512 -b 512 -ub 512 --chunks 4 -f corpus.txt
```

## Results

TTFT is the median client time to the first streamed content. Prefill and decode rates are the median server rates in tokens/s per request. With two slots, both requests in each group use the same nominal prompt length and output cap.

### Tess

| Slots | K/V | Graphs | 512/64 TTFT (ms) | 512/64 prefill / decode | 2048/128 TTFT (ms) | 2048/128 prefill / decode | Peak RAM (MiB) |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | FP16 | On | 2136 | 305.34 / 19.95 | 6844 | 329.32 / 19.60 | 20430 |
| 1 | FP16 | Off | 2097 | 310.43 / 17.25 | 6798 | 330.18 / 16.95 | 20334 |
| 1 | q8_0 | On | 2067 | 304.46 / 19.63 | 6849 | 327.35 / 19.19 | 19878 |
| 1 | q8_0 | Off | 2041 | 308.86 / 16.83 | 6773 | 330.35 / 16.52 | 19830 |
| 2 | FP16 | On | 3713 | 164.02 / 14.16 | 13550 | 163.07 / 13.53 | 22031 |
| 2 | FP16 | Off | 3669 | 165.66 / 12.81 | 13470 | 163.59 / 12.34 | 21807 |
| 2 | q8_0 | On | 3675 | 162.88 / 13.95 | 13626 | 161.47 / 13.24 | 20769 |
| 2 | q8_0 | Off | 3631 | 165.12 / 12.60 | 13501 | 162.56 / 12.05 | 20511 |

At 4096 tokens per slot, the combined base and sliding CUDA KV buffers fell from 368 to 195.5 MiB per slot, a 46.9% reduction. The two-slot reservation fell from 736 to 391 MiB. Graphs increased median decode rate by 9.6% to 16.7% across these workloads. Median TTFT increased by 0.6% to 1.9% with graphs enabled. With graphs enabled and FP16 KV, two slots delivered 16.42 aggregate output tokens/s on the short workload and 11.50 on the long workload, up from 12.75 and 9.94 with one slot. The smallest sampled `MemAvailable` across Tess configurations was 8363 MiB.

Fixed-corpus perplexity was 4.4815 +/- 0.30669 with FP16 and 4.5026 +/- 0.30927 with q8_0, a 0.47% increase in the point estimate over these four chunks.

### Qwen3 4B Q4_K_M

| Slots | K/V | Graphs | 512/64 TTFT (ms) | 512/64 prefill / decode | 2048/128 TTFT (ms) | 2048/128 prefill / decode | Peak RAM (MiB) |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | FP16 | On | 410 | 1733.13 / 37.80 | 1319 | 1703.28 / 36.02 | 6473 |
| 1 | FP16 | Off | 392 | 1730.83 / 34.95 | 1320 | 1705.08 / 33.44 | 6378 |
| 1 | q8_0 | On | 391 | 1618.86 / 36.63 | 1352 | 1608.58 / 33.85 | 6365 |
| 1 | q8_0 | Off | 373 | 1651.00 / 34.00 | 1333 | 1629.31 / 31.35 | 6630 |
| 2 | FP16 | On | 705 | 880.39 / 34.93 | 2009 | 1644.30 / 28.53 | 7296 |
| 2 | FP16 | Off | 705 | 882.52 / 32.01 | 2003 | 1647.55 / 26.47 | 7543 |
| 2 | q8_0 | On | 711 | 835.07 / 33.30 | 2045 | 1572.07 / 25.62 | 7120 |
| 2 | q8_0 | Off | 709 | 837.00 / 30.43 | 2037 | 1578.06 / 23.82 | 7415 |

The CUDA KV reservation fell from 576 to 306 MiB per slot (46.9%) and from 1152 to 612 MiB for two slots. Graphs increased median decode rate by 7.5% to 9.4%. With graphs enabled and FP16 KV, two slots delivered 51.00 aggregate output tokens/s on the short workload and 38.89 on the long workload, up from 30.83 and 26.42 with one slot. The smallest sampled `MemAvailable` across Qwen configurations was 22730 MiB.

Fixed-corpus perplexity was 10.6830 +/- 1.11396 with FP16 and 10.6618 +/- 1.11290 with q8_0, a 0.20% decrease in the point estimate over these four chunks.

## Serving and numerical checks

The native `/completion` stream used raw token IDs, greedy sampling, a fixed seed and eight pre-sampling log probabilities. The client checked completion counts and the terminal stop event on every completed request. Comparisons use isolated requests under the same model, KV type and graph setting.

- Submit isolated 512- and 129-token prompts with distinct first tokens. Submit them concurrently with 12 and 40 output tokens, confirm overlap in their streaming intervals and repeat with the slot assignments reversed.
- Extend the 512-token prompt by 12 tokens and compare isolated evaluation with a same-slot prefix hit. Then submit a 205-token unrelated prompt and check that it reuses zero tokens and matches its isolated run.
- Disconnect another stream after four tokens while its slot is still processing. Wait for the slot to become idle and run the unrelated prompt again in that slot.
- Evaluate a 3968-token prompt and generate 12 tokens. Repeat after another request reused its slot. Test the same workload with one and two slots.

The direct `libllama` probe uses both isolated token sequences and feeds the same twenty subsequent tokens in every configuration. It compares twenty-one full-vocabulary logits rows per sequence against an isolated run, once with both prompts in one shared decode batch followed by concurrent single-token batches, and once after removing sequence 0 and reusing it while sequence 1 remains resident. The comparison uses the Phase 3 per-row normalized squared error limit of `5e-4`.

All 16 paired HTTP configurations completed, including both prompt orders, prefix hit and miss, stream cancellation followed by slot reuse, and near-limit prompt reuse. The isolated and reused near-limit outputs matched token-for-token. Cache misses reported zero cached prompt tokens. Prefix hits restored 512 tokens for Qwen and Tess. Cancelled streams returned their slots to idle, and the following unrelated requests matched their isolated outputs. Qwen produced a token divergence in one initial interleaved stream at position 13 when its best isolated token had log probability `-0.00031` and the concurrent stream selected a token with log probability `-4.19`. The reversed slot order did not reproduce this HTTP token divergence.

The full-logit sequence-release comparison matched the isolated run exactly for both models. Mixed-batch logits did not pass the numerical gate. Maximum per-row NMSE was 0.475 for Qwen FP16 KV and 0.255 for Tess FP16 KV. The worst rows occurred immediately after the neighboring sequence stopped contributing tokens. Qwen's top token changed at that row. Disabling graph reuse had no effect. Disabling CUDA fusion reduced Qwen's maximum NMSE to 0.00422, and disabling Flash Attention reduced it to 0.00941. CPU Qwen produced the same top token but reached 0.00322 NMSE. Both remain above the Phase 3 limit. Changing the maximum batch capacity from 1024 to 2048 did not affect Qwen's errors; both runs retained `n_ubatch=512`. A separate run set both `n_batch` and `n_ubatch` to 1024, so the combined 641-token prompt batch fit in one microbatch. The resulting mixed-batch error was unchanged. With `n_batch=1024` and `n_ubatch=129` or 65, the maximum NMSE fell to 0.007696 at row 13 and no top token changed. Those two settings produced bitwise-identical logits for both neighboring prompts; the 65-token run padded the two-sequence ubatches to 66 tokens. The result is over 15 times the `5e-4` limit.

Swapping the two sequence IDs in the Qwen probe changed the outcome. When the long-lived prompt used sequence 0 and the prompt that ended first used sequence 1, all 21 logits rows for sequence 0 exactly matched its isolated run, for both neighboring prompts. The original assignment produced the large error on sequence 1. The discrepancy therefore follows sequence 1 in this probe, rather than the neighboring prompt or sequence 0's release.

Setting `kv_unified=true` in the direct probe reduced the maximum Qwen NMSE from 0.475 to 0.00694 at row 13, with no top-token changes. This points to the separate per-sequence KV-stream path as a factor, but it still exceeds the `5e-4` limit and does not isolate the responsible operation. A follow-up with `LLAMA_KV_ROWS_DISABLE=1` kept the unified cache but used the dense full-cache mask path; its maximum NMSE was 0.01076 at row 13 with no top-token changes. This is worse than unified KV with fused KV rows, but both unified configurations remain above the limit. With unified KV and fused KV rows, `n_ubatch` values 17, 33, 49, 65 and 97 produced maximum NMSE values of 0.00660, 0.00477, 0.00514, 0.00369 and 0.00774. None changed the top token; the results vary with batch shape and all exceed the limit. The 65-token ubatch is the best tested setting, at 7.4 times the limit. A separate precision probe used `n_ctx=2048` and non-unified KV. FP32 KV with Flash Attention disabled reached 0.00410 maximum NMSE at row 13 with no top-token changes. Enabling Flash Attention with the same FP32 KV reproduced 0.4752 at row 13 with a top-token flip. FP32 KV therefore does not resolve the Flash Attention mixed-stream result, and the non-Flash route still exceeds the numerical limit.

Removing sequence 0's KV entries after its final mixed decode and before sequence 1 continued alone produced the same logits as the run without removal, including the row-13 error. A separate two-slot HTTP run with `--kv-unified` completed the original interleaved request pair without token divergence in either slot. Its common-token log-probability differences remained nonzero, so this does not satisfy the full-logit gate or identify a production fix.

The same direct mixed-batch probe against the unmodified Phase 1 CUDA library produced identical logits and the same row-13 top-token change as the Phase 3 patched CUDA library. The mixed-batch discrepancy predates the Phase 3 partial-row fix.

A separate CUDA build with `GGML_CUDA_FORCE_CUBLAS=ON` also failed the direct Qwen full-logit gate. With FP16 KV, Flash Attention enabled, and `n_ubatch=1024`, the mixed sequence-1 logits reached maximum NMSE 3.158 at row 13 and first exceeded `5e-4` at row 6; no argmax changed. The forced-CUBLAS isolated logits also differed from the regular CUDA isolated reference, with maximum NMSE 0.502 at row 13 and no argmax changes. Disabling Flash Attention in the forced-CUBLAS run reduced mixed-batch NMSE to 0.04049 at row 13 with no argmax changes, but it first exceeded `5e-4` at row 3. Neither forced-CUBLAS configuration passes the full-logit gate, and its isolated numerical change prevents treating it as a drop-in route for this gate.

The open batch-invariance draft at commit `08b981f447f4d52703091cfba3c8cac0cdd3eb86` was tested with `batch_invariant=true`, FP16 KV, Flash Attention enabled, and `n_ubatch=1024`, using the original sequence IDs 0 and 1. It removed argmax changes in all three direct probes, but did not pass the full-logit gate: maximum NMSE was 0.00444 at row 6 for Qwen3-4B, 0.02907 at row 3 for Qwen3.8-27B, and 0.14809 at row 3 for Tess-4.5-26B. The first threshold crossings were rows 6, 3, and 0 respectively. Batch invariance alone therefore does not satisfy the Phase 4 tolerance on these Orin workloads.

A follow-up Qwen3-4B probe on the same draft added `GGML_CUDA_DISABLE_FUSION=1`. With Flash Attention enabled and FP16 KV, `n_ubatch=1024` matched all 21 full-vocabulary rows exactly for both neighboring prompts, with CUDA graphs enabled and disabled. Keeping `n_batch=1024` and reducing `n_ubatch` to 512, 256, and 65 also matched both prompts exactly. Repeating the 1024-token microbatch probe with Q8_0 KV produced the same exact match. A temporary `llama-bench` build with `batch_invariant=true` measured Qwen3-4B at 522.7 prompt and 41.74 decode tokens/s for `pp512+tg64`; adding fusion disable measured 517.5 and 41.23 tokens/s, respectively. Both used two samples, `n_batch=1024`, `n_ubatch=512`, FP16 KV, and Flash Attention. The roughly 1% difference is preliminary and applies only to this 4B workload.

The same batch-invariance draft was then checked on Qwen3.8-27B Q4_K_XL and Tess-4.5-26B NVFP4. With FP16 KV, Flash Attention enabled, `n_batch=n_ubatch=1024`, and CUDA fusion disabled, maximum per-row NMSE was 0.09779 for Qwen3.8-27B and 0.06194 for Tess; both neighboring prompts produced the same result, and neither model changed its top token. Neither model passed the `5e-4` gate.

Additional Qwen3.8-27B and Tess probes used `batch_invariant=true`, fusion disabled, unified KV, FP16 KV, Flash Attention enabled, and `n_ubatch=65`. Maximum NMSE was 0.04365 for Qwen3.8-27B and 0.05170 for Tess, with no top-token changes. With the same batch-invariant, fusion-disabled, unified-KV setup and `n_ubatch=1024`, disabling Flash Attention produced maximum NMSE of 0.14559 and 0.09502. A control without `batch_invariant`, using fusion disabled and `n_ubatch=65`, reached 0.17260 and 0.16051. All probes used the same two neighboring prompts and compared 21 full-vocabulary rows against isolated runs. The larger-model tests therefore do not qualify fusion disable, smaller microbatches, unified KV, or disabled Flash Attention as a production fix. Their throughput has not been measured.

With `n_seq_max=3` on Qwen3-4B, assigning the long-lived sequence ID 1 with neighbor ID 0 retained the error, while assigning it ID 2 matched all 21 isolated logits rows. Sequence ID 1 also matched all rows with neighbor ID 2. Follow-up probes on the current non-CUBLAS SM87 build found the same exact match for sequence IDs 0 and 2 on Tess-4.5-26B and Qwen3.8-27B: all 21 logits rows matched the isolated reference, including both distinct Qwen3.8 neighbor prompts. The result did not extend to IDs 1 and 2. That pair reached maximum NMSE 0.32084 at row 18 for Tess and 0.07466 at row 12 for Qwen3.8, with no argmax changes. These probes used `n_seq_max=3`, so avoiding the failing 0/1 pair requires an extra KV stream and an explicit slot-to-sequence mapping. The result identifies a possible workaround for these probes, not a safe production fix.

The 0/2 mapping was rechecked against the batch-invariance draft. With `n_seq_max=3`, separate KV streams, FP16 KV, Flash Attention, `batch_invariant=true`, fusion disabled, and `n_batch=n_ubatch=1024`, Qwen3.8-27B and Tess again matched all 21 isolated logit rows exactly for both neighboring prompts. With unified KV and the same 0/2 IDs, but `batch_invariant=false` and fusion enabled, maximum NMSE was 0.04602 for Qwen3.8-27B and 0.11350 for Tess at row 13, with no top-token changes. This supports the sequence-ID mapping only for the separate-stream path; server-level correctness, context capacity, and throughput remain unqualified.

Repeating the sequence-ID-1 probe through the legacy `llama_decode` batch API reproduced the same row-13 error as `llama_process` with `llama_batch_ext`, so the result is not specific to the extended batch builder. Reversing the sequence-group insertion order made all 21 rows match exactly, but this did not preserve co-batching: the non-unified KV allocator only admits increasing sequence IDs in its sequential split, so the reversed groups were evaluated in separate ubatches. Reversing only the prompt groups likewise split prompt prefill and reduced row-13 NMSE to 0.00103. Reversing only later paired decode tokens split those ubatches but retained row-13 NMSE 0.474. The activation capture shows small drift during mixed prompt prefill, while the final prompt-logit row has NMSE 0.0002096. With the same subsequent tokens forced in both runs, logit NMSE first exceeds `5e-4` at row 5 (0.000892), peaks at row 13 (0.4752) with a top-token flip, and falls below the limit again for rows 14-20. The logits error therefore develops during continued decode from a small prefill discrepancy; it is not a monotonic increase. No safe production fix is identified.

A graph-evaluation callback compared every token in the isolated 129-token prompt with its 129-token slice in the first 258-token mixed prefill ubatch. A raw-input capture then compared the logical cache rows after accounting for tensor view offsets and strides: the isolated sequence-1 view starts at offset 8 MiB, matching stream 1's 8 MiB offset in the mixed tensor. Layer-0 Q and mask values matched bitwise. Of 132,096 sequence-1 K values, 69 differed after FP16 cache conversion; 24 of 132,096 V values differed. Layer-0 Flash Attention output NMSE was `4.82e-10` (maximum absolute difference `1.12e-4`). At layer 1, Q/K/V NMSE reached `3.93e-6`, `1.07e-6` and `9.29e-6`; the attention output reached `8.29e-6`. For both captured layers, Q/K/V, mask and attention outputs were bitwise identical between the two different neighboring prompts. This rules out a wrong stream offset or neighbor-content leakage in these captured inputs; small cache and attention arithmetic differences grow across layers. The cause is localized to batch-shaped arithmetic, but no safe production fix is identified.

This direct `libllama` probe evaluates both prompts in one `llama_process` decode batch. It then batches one token from each sequence until sequence 0 stops, after which it decodes sequence 1 alone. The HTTP server schedules and splits prompt batches before evaluating them. The probe therefore establishes an issue in the direct mixed-sequence path, while the exact matching serving trigger remains to be isolated. No production change was made because the available experiments do not identify a safe fix.

CUDA Runtime capture and replay calls were traced during the serving checks. `cudaGraphLaunch` immediately following a capture submits that capture's executable. Subsequent launches of existing executables measure replay. The HTTP timing runs used the regular backend with the trace disabled.

One-slot CUDA graph-on runs recorded 12 captures and 81 replay launches for Qwen, and 63 captures and 567 replays for Tess. Two-slot Qwen runs recorded 39 captures and 438 replays, and Tess recorded 315 captures and 3423 replays. The trace measured cumulative capture durations of 64 ms for two-slot Qwen and 223 ms for two-slot Tess. These counts confirm graph capture and replay through the CUDA Runtime API. The separate graphs-on/off HTTP matrix showed a repeatable decode-rate gain for both models.

Raw logs, prompt fixtures and diagnostic sources are under `$HOME/jetson-orin-phase4` on the test host.

## Local sequence-ID remapping prototype

On 2026-12-02, a temporary server prototype mapped public slot 0 to llama sequence 0 and public slot 1 to sequence 2, with `n_seq_max=3`. It used separate KV streams, FP16 KV, Flash Attention, batch invariance, disabled CUDA fusion, `n_batch=n_ubatch=1024`, and `-c 12288` to retain 4096 tokens per sequence. No production source was changed.

The full two-slot HTTP suite passed for Qwen3.8-27B Q4_K_XL and Tess-4.5-26B NVFP4. For each model, eight comparisons covered interleaved requests in both slot orders, prefix reuse and miss, a disconnected stream followed by slot reuse, and a 3968-token prompt after slot reuse. Every comparison matched the isolated generated tokens and had zero common top-logprob delta. Prefix reuse restored 512 tokens, misses reused zero tokens, and the 3968-token requests completed with 4096 tokens per sequence. The earlier direct full-logit probes also matched all 21 rows for sequence IDs 0 and 2 on both models.

This validates the remap for these two models and these FP16, no-MTP prototype settings. It does not measure throughput or qualify quantized KV, MTP, other server features, or the production context-sizing contract. In particular, the prototype increased the global context to 12288 to retain the existing per-slot capacity with three sequence IDs; the production behavior for `-c` remains unresolved.
