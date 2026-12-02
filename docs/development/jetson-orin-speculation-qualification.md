# Jetson Orin speculation qualification

## Decision

Keep target-only Tess as the default on this Orin. DSpark depth 1 improved steady-state decode by 3.0% on the short case and 8.4% on the long case, but its greedy output diverged from the target-only sequence in every repeat. Depths 3 and 7 were slower than target-only on both cases. The shared-prefix test also diverged at the first generated token with speculation enabled. The speed result makes depth 1 a candidate for further investigation, but this run does not qualify it as a default.

The run passed basic serving checks for streaming, EOS inside a proposed block, cancellation followed by slot reuse, and two simultaneous requests. It did not pass output parity for every tested state path. No server source change was needed for this qualification.

## Setup

- Device: Jetson AGX Orin Developer Kit, JetPack 6.2 / L4T R36.4.4, CUDA 12.6.68.
- llama.cpp revision: `b7da0aa19047` (`feature/nvidia-jetson-orin`), built `llama-server` from the current checkout.
- Target: `Tess-4.5-Inkling-2-Mini-NVFP4.gguf`; draft: matching `dspark-Tess-4.5-Inkling-2-Mini-BF16.gguf`.
- Target and draft ran fully on CUDA. The target model buffer used 16,330.67 MiB; the draft used 703.25 MiB. For the tested one-slot context, the target KV buffer used 368 MiB and the draft KV used 30 MiB. The model pair fit without the MoE expert cache, so that conditional path was not tested.
- Context 4096, one slot, batch 1024, microbatch 512, Flash Attention on, FP16 K/V, all layers offloaded, greedy chat requests. Each case had one warmup and three measured repeats. Prompt caching was disabled.
- The short request generated 32 tokens; the long request generated 128. The requests used the normal Tess chat template with reasoning disabled, fixed seed 42, and `ignore_eos=true` for comparable output lengths.
- Local request and server logs are retained under `/home/calvin/jetson-orin-phase5/` on the test machine; they are not part of this repository.

The measured server command was:

```sh
build/bin/llama-server -m "$TESS" -ngl 99 -c 4096 -np 1 -b 1024 -ub 512 \
  -fa on -ctk f16 -ctv f16 --metrics -lv 4 --host 127.0.0.1 --port 8787
```

For draft runs, the matching draft was added with `-md "$DSPARK" --spec-type draft-dspark --spec-draft-n-max N --spec-draft-ngl 99` for `N=1,3,7`.

## Repeated HTTP results

Values are means across three measured requests after one warmup. Decode rate is `predicted_per_second` from the server timing record. Wall time and TTFT are client measurements. Drafted and accepted counts were stable across repeats for each prompt and depth.

Each measured request emitted the requested 32 short or 128 long tokens. `predicted_ms` includes target verification and speculative work; the API does not expose target verification as a separate duration. The server's speculative counters report draft-side durations over four requests (one warmup plus three measured). For the long prompt, `dur(b,g,a)` was 0.023 / 4677.562 / 0.307 ms at depth 1, 0.027 / 6087.150 / 0.314 ms at depth 3, and 0.025 / 9158.219 / 0.247 ms at depth 7. These fields measure speculative begin, draft generation and state acceptance, not target verification in isolation.

| Route | Short decode tok/s | Short wall / TTFT (s) | Short drafted / accepted | Long decode tok/s | Long wall / TTFT (s) | Long drafted / accepted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Target only | 18.35 | 2.274 / 1.032 | - | 18.48 | 7.577 / 1.153 | - |
| DSpark depth 1 | 18.91 | 2.194 / 0.971 | 19 / 11 (57.9%) | 20.03 | 7.036 / 1.110 | 79 / 48 (60.8%) |
| DSpark depth 3 | 15.78 | 2.508 / 1.040 | 46 / 15 (32.6%) | 15.92 | 8.641 / 1.160 | 195 / 61 (31.3%) |
| DSpark depth 7 | 10.28 | 3.560 / 1.391 | 95 / 16 (16.8%) | 10.93 | 12.276 / 1.501 | 382 / 71 (18.6%) |

The three target-only samples ranged from 18.31 to 18.39 tok/s short and 18.45 to 18.51 tok/s long. Depth 1 was faster in all three repeats for both cases. Depth 3 and 7 were slower in all repeats. Thus depth 1's measured gain exceeds the sample-to-sample spread, while deeper drafting loses on these workloads.

## Output and serving checks

- Against target-only greedy output, all three depth-1 repeats first differed at zero-based output position 21 in the short request and position 24 in the long request. At the short divergence the target selected `/` at log probability -0.925 while DSpark selected ` or` at -0.914. At the long divergence the target selected ` from` at -1.388 while DSpark selected ` actual` at -1.518. These are close alternatives, but the emitted sequences are not identical.
- Depth 3 matched the target-only short sequence in all repeats. Its long sequence first differed at zero-based position 44, where the target chose `,` at -1.054 and DSpark chose ` with` at -1.028.
- Depth 7 matched the target-only short sequence in all repeats. Its long sequence first differed at zero-based position 24, between ` from` and ` actual`.
- Server traces observed full, partial, and zero-token acceptance at depth 3, including first-token rejection. Depth 7 also observed zero and partial acceptance. The depth-1 and depth-3 request totals are in the table.
- A non-streaming depth-7 request proposed an EOS token inside its final draft block; the target accepted the EOS and the server returned `Paris` with a normal `stop` finish reason.
- Two simultaneous depth-3 requests completed with the same token sequences as their isolated runs. A canceled stream was followed by a successful request on the reused slot, matching its isolated run. A streamed request completed with its finish event.
- With prompt caching enabled, a reused 512-token shared prefix produced a different first output token from the isolated request (`Willow` vs. `marsh`). The top candidates were close (maximum observed top-logprob delta 0.309), but this leaves prefix reuse with speculation unqualified. A cache miss matched its isolated run.
- A request near the admitted context limit completed after slot reuse and matched its isolated run. Two-slot residency fit; available system memory during that run was about 7.1 GiB.

## Scope and follow-up

This was a deterministic text-path qualification on one Tess target/draft pair. It did not test stochastic distributional equivalence, the vision projector, JP7, or the memory-limited MoE cache path. Depth 1's speed gain needs a targeted investigation of logit/output divergence and shared-prefix reuse before promotion. Keep target-only as the deployment default; consider depth 1 only as an opt-in after those checks pass. Phase 6 release qualification remains separate.
