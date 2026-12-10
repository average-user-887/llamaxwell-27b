## Overview

Store the small-query SM61 attention tile's K/V scratch data in packed F16 pairs. This reduces shared-memory use while retaining FP32 dot products, softmax, and output accumulation.

The specialization covers equal K/Q and V head dimensions of 128 or 256 with at most eight tile columns. Indexed bias, row-indexed K/V, sparse attention, larger tiles, and other compiled architectures keep their existing storage path. Non-F16 source inputs retain the existing conversion to F16 before the tile kernel.

The packed loader preserves the old path's eight-byte source alignment, and scratch capacity includes the unchanged FP32 partial-combine phase. Launch parameters and accumulator order are unchanged.

## Additional information

This extracts the packed K/V storage change recorded in the [November 27 Pascal report](https://github.com/average-user-887/llamascal/blob/930c296809994aa59c8eb2375a589d1b1e9553bb/audit/docs/DAY-RESULTS-20261127.md), adapted to upstream `757b728aa93d7d14052e14abc0d2badb9f4ff380`. The head-dimension scope follows the isolated historical measurements. It does not include the separate DKQ=112 padding work in [#34262](https://github.com/ggml-org/llama.cpp/pull/34262) or the integer K.Q arithmetic proposed in [#34201](https://github.com/ggml-org/llama.cpp/pull/34201).

Source and diff review are complete. Existing backend cases cover these head dimensions, small and large query counts, masks, sinks, softcap, and source-type conversions, but no build, test, or performance run has been performed for this extraction.

<details>
<summary>Historical P2000 operator measurements and their scope</summary>

The original `30f5bbc` change was measured on a Quadro P2000. The report records an ABBA comparison for `FLASH_ATTN_EXT`; the percentages below are operator latency changes, not end-to-end generation speedups.

| Historical shape | Recorded operator latency change |
| --- | ---: |
| Head dimension 128, K/V length 16384 | -24.84% |
| Head dimension 256, `nr23=[6,1]`, K/V length 4096 | -38.69% |
| Head dimension 256, `nr23=[6,1]`, K/V length 16384 | -24.40% |
| Large-query prefill controls, `nb=512` | -0.01% / +0.18% |

The original unrestricted packed-storage experiment slowed prefill by about 23-24%; the small-query guard is retained for that reason. The historical parent also used different DKQ=256 launch settings. This extraction keeps current upstream's launch settings and preserves eight-byte loads, so the recorded speedups are motivation rather than a performance measurement of this patch.

The report's 20834/20834 backend checks and model-level KLD results cover the complete five-change v17 bundle. They are not isolated correctness results for this extracted attention change.

</details>

## Requirements

- I have read and agree with the [contributing guidelines](https://github.com/ggml-org/llama.cpp/blob/master/CONTRIBUTING.md).
- AI usage disclosure: YES. The historical fork implementation was developed with AI assistance. ChatGPT extracted and adapted the change, performed static source review, fixed the packed-load alignment, and prepared this description. The contributor is responsible for the submitted code.

_Written with ChatGPT_
