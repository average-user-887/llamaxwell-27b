## Overview

Use packed signed 16-bit multiply-adds for Q4_0 MMVQ on SM52. This reduces repeated byte expansion on Maxwell, which lacks the packed byte dot-product instruction used by newer GPUs.

The specialization covers unfused Q4_0 with one to eight output columns outside the existing small-K path. It expands Q8_1 activations once per column, reuses them across output rows, and preserves upstream's launch parameters, FP32 scale/minimum calculation, reduction, and output indexing. Other cases retain the existing vec-dot path.

Eight cases in `test-backend-ops` cover all affected column counts with repeated K iterations, an odd row count, and broadcast dimensions. They have not been run on this extracted patch.

## Additional information

This is a focused extraction from the SM52 implementation in [llamaxwell-27b](https://github.com/average-user-887/llamaxwell-27b/commit/117caed9fae4072bec9985892f86a97d839e3341), based on upstream commit `757b728aa93d7d14052e14abc0d2badb9f4ff380`. Source and diff review are complete. This draft uses historical evidence only; no new build, correctness, or performance run has been performed for the extraction.

<details>
<summary>Historical M6000 measurements and their scope</summary>

The original implementation was measured on a Quadro M6000 24GB. These results compare versions of the fork, not this patch against current upstream.

| Recorded change | Historical result | Source |
| --- | --- | --- |
| Q4_0 XMAD path, one to four columns; 27B short generation | 21.7 to 26.35 tok/s, about +21.4% | [November 10 experiment record](https://github.com/average-user-887/llamaxwell-27b/blob/294f3dd9609ec9771bfc6619a10e01079d1c973b/data/EXPERIMENTS-20261110.md) |
| Extend the same path to five to eight columns; two-slot MTP generation | 22.12 to 24.25 aggregate tok/s, +9.6% | [November 23 corrected C6 record](https://github.com/average-user-887/llamaxwell-27b/blob/294f3dd9609ec9771bfc6619a10e01079d1c973b/results/card2-mmvq-n8-20261123/README.md) |

The November 23 comparison used the same corrected v2 library with the extension off/on/on/off. Aggregate generation was 22.07 / 24.37 / 24.13 / 22.17 tok/s; single-slot generation and prefill were flat. The invalid v1 library is excluded.

The November 10 record reports identical KLD output and passing Q4_0/Q8_0 backend checks. The corrected C6 record reports 118/118 Q4_0 CUDA-vs-CPU operator checks with the extension both on and off, and byte-identical per-token KLD output at batch size six. Its gate script failed on zero variance, so that record does not contain an automated KLD gate verdict.

The fork used different warp/row tuning. This extraction keeps current upstream's settings, so the historical percentages are supporting evidence for the approach, not a measured gain for this PR. No fork tuning flags, dispatch logging, or deployment changes are included.

</details>

## Requirements

- I have read and agree with the [contributing guidelines](https://github.com/ggml-org/llama.cpp/blob/master/CONTRIBUTING.md).
- AI usage disclosure: YES. The historical fork implementation was developed with AI assistance. ChatGPT extracted the change onto current upstream, added test cases, performed static source review, and prepared this description. The contributor is responsible for the submitted code.

_Written with ChatGPT_
