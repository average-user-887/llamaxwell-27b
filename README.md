# llamaxwell-27b

Experimental CUDA work for running a dense 27B GGUF model with MTP speculative decoding on the **NVIDIA Quadro M6000 (Maxwell, `sm_52`)**. This public repository is a source and benchmark audit, not a general-purpose installer. **Model weights are not included.**

## Start here

| I want to… | Where to start |
| --- | --- |
| Understand the code base | Upstream [llama.cpp `b11552`](https://github.com/ggml-org/llama.cpp/tree/b11552), pinned at `23b0202a189c44a54625aadcb37a946dd1d6278d`. |
| Inspect the experimental artifacts | [GitHub Releases](https://github.com/average-user-887/llamaxwell-27b/releases). Read the matching release notes and verify the provided checksums before using an asset. |
| Know what is required | The archived review kits target **Linux x86-64** and Maxwell. Use the matching host runtime described by the release and bring your own compatible dense 27B GGUF. The overlays are not standalone binaries and are not interchangeable with arbitrary llama.cpp builds. |

## What has been verified

The project records hardware results and their conditions by release. The later warm-replay archive is an **experimental prerelease**; it is not an all-platform release or a guarantee of comparable timings. The earliest deployed CUDA library has a reconstructed source tree, and a byte-for-byte rebuild of that historic library has **not** been verified. Compare only measurements with matching model, workload, and settings.

## License and issues

See [LICENSE](LICENSE) and [upstream llama.cpp](https://github.com/ggml-org/llama.cpp) for attribution. For ordinary bug reports, include the release tag, GPU, CUDA/driver version, and a minimal sanitized reproduction. Strip local paths, private endpoints, hardware identifiers, credentials, and prompt contents before sharing logs.
