## Overview

Use wider Q4_K and Q5_K weight reads for single-column MMVQ compiled for SM61. Each participating thread reads 32 contiguous quantization bytes, reducing scattered loads in Pascal's decode path.

The specialization requires K >= 2048, the existing non-small-K path, and 16-byte alignment of all applicable weight pointers. It retains the current warp/row settings, expert indexing, fusion, and fallback paths. The minimum correction uses an integer sum of Q8_1 values; FP32 grouping differs from the original narrow vec-dot path, so this is not a bitwise-equivalence claim.

Fourteen cases in the existing backend harness cover the K threshold, incomplete final iterations, positive activations, broadcast dimensions, skipped experts, and gate/bias fusion. They have not been run on this extraction.

## Additional information

The implementation comes from [Q4_K wide reads](https://github.com/average-user-887/llamascal/commit/3fd2a2c32a76937a1715237ec9b27fc05e30503b) and [Q5_K wide reads](https://github.com/average-user-887/llamascal/commit/79d959e4a2a5e662d29983ce79525fa42cba69fc), adapted to upstream `757b728aa93d7d14052e14abc0d2badb9f4ff380`. Pascal's two-warp dispatch is already upstream through [#25479](https://github.com/ggml-org/llama.cpp/pull/25479); this change adds the remaining wide reads without replacing the current launch table.

Source and diff review are complete. No new build, correctness, or performance run has been performed for this extraction. Historical results below establish provenance and motivation; current-upstream performance remains unmeasured.

<details>
<summary>Historical Pascal measurements and baseline differences</summary>

The pinned [Pascal ledger](https://github.com/average-user-887/llamascal/blob/930c296809994aa59c8eb2375a589d1b1e9553bb/audit/docs/LEDGER.md#L20-L28) contains the original operator sweeps, ABBA measurements, and correctness records.

| Historical measurement | Recorded result | Scope |
| --- | --- | --- |
| Q4_K wide sweep, two warps / one row per block | 222 GB/s; older narrow baseline 163-178 GB/s | Closest recorded launch topology to this extraction |
| Q4_K 12288 x 4096 operator | 170.7 to 259.0 GB/s | Historical v2 bundle with four rows per block |
| Q5_K corresponding operator | 172 to 251 GB/s | Same historical v2 bundle |
| P104, Qwen3.5-9B, depth 0 | 29.84 / 37.03 / 37.02 / 29.84 tok/s in ABBA order | +24.1% for Q4+Q5 wide reads plus older launch tuning |
| Same model, depth 8192 | 28.46 / 35.00 / 35.02 / 28.45 tok/s | +23.0% for the same bundle |
| Historical Q4/Q5/Q6_K backend checks | 562/562 passed | Fork implementation; not this extraction |

Flash Attention was enabled in the end-to-end comparisons. The decode-path check used `-ub 1` and recorded mean KLD 0.000604 with 98.43% same-top agreement; the near-zero result from the larger-batch MMQ path is not used as evidence for MMVQ.

The old end-to-end percentages include launch changes already upstream and a four-row layout that this extraction does not adopt. They must not be interpreted as measured gains from this patch.

</details>

## Requirements

- I have read and agree with the [contributing guidelines](https://github.com/ggml-org/llama.cpp/blob/master/CONTRIBUTING.md).
- AI usage disclosure: YES. The historical fork implementation was developed with AI assistance. ChatGPT extracted and adapted the change, added test cases, performed static source review, and prepared this description. The contributor is responsible for the submitted code.

_Written with ChatGPT_
