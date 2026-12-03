# llamaxwell-27b: change and model timeline

Dates are UTC. This is a reconstruction of verifiable public milestones, not a complete log of local experiments. An attribution trailer does not identify who pushed the branch. Reconstruction credit is not original authorship.

| Date | Change and disposition | Recorded attribution |
| --- | --- | --- |
| Nov 10 | [Source reconstruction](https://github.com/average-user-887/llamaxwell-27b/commit/bbaf7c3) and [audit](https://github.com/average-user-887/llamaxwell-27b/commit/768fdf95) for the earlier deployed fadec2 source. | Claude Fable 5.2, co-credit for reconstruction/audit only |
| Nov 10 | [Q4_0 XMAD change](https://github.com/average-user-887/llamaxwell-27b/commit/9a287a6d) shipped in [prod-20261110-xmad](https://github.com/average-user-887/llamaxwell-27b/releases/tag/prod-20261110-xmad). Release reports short tg1 21.7→26.35 tok/s on its ABAB harness, with stated exactness; not a general workload claim. | Claude Opus 5.5, co-credit |
| Nov 23 | [N8 code](https://github.com/average-user-887/llamaxwell-27b/commit/3eeaaed0) and [validation](https://github.com/average-user-887/llamaxwell-27b/commit/117caed9): same-library ABBA toggle, two-slot aggregate 22.12→24.25 tok/s (+9.6%), operator checks 118/118. Long/agentic workload and live deployment not independently verified. | Claude Opus 5.5, code co-credit; Claude Sonnet 5.5, validation co-credit |
| Nov 26 | [C6 prefill/concurrency work](https://github.com/average-user-887/llamaxwell-27b/commit/84ebac94). | OpenAI Codex, assisted; variant unstated |
| Nov 27 | [v13 receipt](https://github.com/average-user-887/llamaxwell-27b/commit/536ce109): vs C6, +4.03% generation / −2.97% wall at 77,920 cached tokens, one matched-clock pair. [v14 N3 receipt](https://github.com/average-user-887/llamaxwell-27b/commit/294f3dd9): +1.02–1.31% solo at 4K with clocks confounded; −0.21% two-slot, parity checked separately. Evidence on main, not a new binary release. | Exact model not recorded on cited receipts |

See the [PR receipt template](../.github/pull_request_template.md) for recording future work. Do not rank agents or compare throughput across dissimilar GPUs and workloads.
