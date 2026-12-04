# Dense27 warm-context review bundle

Archived SM52 CUDA overlays for the Quadro M6000 and GeForce GTX 970. This is a prerelease for review of measured profiles. It supplies four CUDA libraries, their archived source slices and deltas, the shared server implementation overlay, and sanitized benchmark receipts. The recipes use Linux x86-64, CUDA 12.8, GCC 14, and a compatible Qwen3.8 27B Q4_0-head4 GGUF. Model and checkpoint payloads stay private.

| Exact workload | Archived shipped | Archived candidate | Profile |
| --- | ---: | ---: | --- |
| 59,616 input positions, request wall | 166.386174 s | 149.280805 s | 59k-prefill |
| 54,152 input positions, request wall | 80.063310 s | 71.104487 s | 54k-prefill-generation |
| 49,510 input positions, warm request wall | 10.800312 s | 10.077796 s | 49k-fastest-warm |
| 49,510 input positions, first and warm request wall | 11.133410 / 10.800312 s | 10.550962 / 10.200521 s | 49k-faster-first |

These are whole-profile observations from separate leases, with the original M6000 placement and the candidate sidecar. The same-library prefill comparison at 59K changed four to six configured attention widths and measured 150.009924 to 147.577058 s server prefill. The 54K profile ran both optimizations on the same response, with prefill 77.931098 to 69.165154 s and generation 2.040346 to 1.869582 s across the shipped and candidate observations. The stock-gate 49K profile took 33.176764 s through startup, cache restore and the first answer, versus 26.183962 s shipped. The 13-turn crossover projects the observed warm savings from one warm observation per profile.

The separate GTX 970 Qwen3.5-2B replay recorded 26.955 to 53.679 generation tokens/s and 14.796189 to 12.721210 s request wall. This is a companion receipt for a different runtime and model. See receipts.json for the exact comparison scope and parity checks.

## Verify and inspect

Extract the archive into a fresh directory, then run:

    sha256sum --strict -c SHA256SUMS

profiles.json gives the measured mapped binary and vendor identities, runtime flags, and argv templates with model and scratch path placeholders. Use the same host runtime ABI and map bin/common/libllama-server-impl.so and the selected CUDA library into an isolated copy of that runtime. The compatible host executable and its remaining dependencies are external inputs. The archive is an overlay and source snapshot for review, with the upstream base and archived tested artifact hashes recorded in profiles.json.

The GPU IDs in the four CUDA libraries and source slices are replaced by fixed-length literals for the M6000 and GTX 970 roles. The release preparation checked the complete byte diff and preserved the ELF text and CUDA fatbinary sections byte-for-byte. The archived and uploaded SHA-256 values are both recorded. The archive bytes can be inspected directly. For local replay, bind the two already-known device IDs in the recorded order:

    python3 bind-devices.py 54k-prefill-generation --m6000 "$M6000_ID" --gtx970 "$GTX970_ID" --out ./libggml-cuda-bound.so

Binding the original IDs recovers the exact archived library byte for byte. Other device IDs and portability remain unverified. The source slices and deltas show the archived implementation and are supplied for analysis with their pinned dependencies.

The original benchmark records cover visible bytes, input/cache accounting, completion counts, MTP and native stopping. The dense SSE transport did not expose ordered generated token IDs. This archive was assembled from existing evidence, with static checksum and sanitization checks.

## Review artifacts

[Download the review archive and outer checksum](https://github.com/average-user-887/llamaxwell-27b/releases/tag/warm-replay-review-20261204).
The source of the review branch is `294f3dd9609ec9771bfc6619a10e01079d1c973b`. The [sanitized receipts](receipts.json) and [per-profile manifest](profiles.json) index the archived measured binary identities. Additional archived source slices are in the release archive.

2026-12-04 · Experimental review prerelease · Archived warm-context measurements, sanitized source deltas and binary overlays. Independent review pending.
