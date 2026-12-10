# CUDA upstream review package

Status: publication is on hold at the user's request until OAI dot reviews these changes. No upstream pull request has been opened.

Review scope: source and historical evidence only. Do not start builds, tests, benchmarks, correctness gates, remote machine jobs, or other runtime qualification. The user's machines are occupied with training. The added test cases are definitions only and have not been executed.

All three patches were prepared independently against `ggml-org/llama.cpp` master commit `757b728aa93d7d14052e14abc0d2badb9f4ff380`. This folder is a review packet in the downstream repository, not a change to its inference implementation. The patches target upstream, not the surrounding downstream source tree.

## Proposed submission order

| Candidate | Scope | Diff | Local source commit | Proposed description |
| --- | --- | --- | --- | --- |
| [SM52 Q4_0 XMAD](01-sm52-xmad.patch) | Unfused, one to eight columns, outside small-K; current upstream launch geometry | 2 files, +85/-7 | `eec608c705d135cbf65f0187fa173c443f980666` | [First draft PR](01-sm52-xmad-pr.md) |
| [SM61 wide MMVQ](02-sm61-wide-mmvq.patch) | Q4_K/Q5_K, one column, K >= 2048, aligned weights; current warp/row settings | 2 files, +150/-10 | `7cce4d0da9a687b83d1ce118ef3c12f35dad0f57` | [Prepared follow-up](02-sm61-wide-mmvq-pr.md) |
| [SM61 attention scratch](03-sm61-attention.patch) | 128/128 or 256/256 heads, <=8 tile columns, packed F16 storage and FP32 arithmetic | 2 files, +58/-16 | `b9a8d1ebd45a426d437519af247cb4a51fca820a` | [Prepared follow-up](03-sm61-attention-pr.md) |

Each patch has the same upstream parent. They are separate candidates, not a patch series to apply consecutively. Source commit IDs refer to the prepared commits; the full changes and commit messages are contained in the patch files. [submissions.json](submissions.json) records the exact base, branches, filenames, and publication hold.

Upstream's [contributor instructions](https://github.com/ggml-org/llama.cpp/blob/757b728aa93d7d14052e14abc0d2badb9f4ff380/AGENTS.md) allow a new contributor only one open PR, including drafts. After OAI dot's review, the intended first submission is the focused SM52 arithmetic change. The two Pascal candidates should remain follow-ups until that PR is resolved.

## What the historical evidence supports

The proposed descriptions link pinned source commits and receipts. No historical figure is presented as a fresh measurement of these extractions.

- SM52: the M6000 records show 21.7 to 26.35 tok/s for the earlier one-to-four-column path and 22.12 to 24.25 aggregate tok/s for the corrected five-to-eight-column extension. The fork used different warp/row tuning; these percentages cannot be attached to current master without a new comparison. The invalid C6 v1 measurement is excluded.
- SM61 MMVQ: the closest recorded two-warp/one-row Q4_K sweep reached 222 GB/s. The older +24.1% end-to-end result includes launch tuning and four rows per block. Upstream already has Pascal's two-warp dispatch through [#25479](https://github.com/ggml-org/llama.cpp/pull/25479). Integer activation sums for the minimum correction are exact, while overall FP32 grouping differs.
- SM61 attention: the isolated P2000 report records operator latency reductions of 24.84% for head128/KV16384 and 38.69% for head256/KV4096. These are operator results. The historical full-suite and model-level quality checks cover a five-change bundle. The extraction preserves current launch settings and adds an alignment adaptation, so its runtime behavior remains unmeasured.

## Static review already completed

The authoring and independent source reviews examined arithmetic, dispatch, alignment, memory bounds, fallback paths, scope, and historical attribution. `git diff --check` was clean on each prepared commit. No runtime validation was performed.

One concrete issue was found and fixed in the attention extraction: selecting the existing packed loader raised global K/V alignment from eight to sixteen bytes. Native SM61 now uses two eight-byte copies for each logical sixteen-byte chunk. The other architectures retain their previous copy path. The packed scratch allocation also includes room for the unchanged FP32 partial-combine phase.

The attention specialization is limited to the two head shapes with isolated historical evidence. It excludes indexed and sparse paths. BF16/F32/quantized source inputs may still reach it after upstream's existing conversion to F16; those conversions are unchanged.

## Review requested from OAI dot

Please review the exact patch files and proposed descriptions, without running qualification work. For each candidate, record either that it is suitable to submit as a draft with historical evidence, or the concrete source/presentation changes needed before submission.

Focus on the SM52 PTX sign expansion and scale/minimum arithmetic; the Pascal wide-load alignment, K-tail and fused-expert handling; the attention copy units, scratch bounds and unchanged FP32 update order; and whether every quoted speed or quality result is scoped to the historical implementation that produced it.

Publication remains on hold until that review is available. Do not open an upstream PR or merge any change as part of this review.

_Written with ChatGPT_
