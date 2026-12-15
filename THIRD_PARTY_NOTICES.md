# Third-party credits and license scope

Copyright 2026 IN1407 and LMengine contributors. Original LMengine contributions
are licensed under [Apache-2.0](LICENSE). Existing third-party copyright,
attribution, patent, and license conditions continue to apply to upstream
material and adaptations. This document does not relicense upstream code.

No pretrained model weights, compiled engines, or cloned upstream repositories
are distributed in this repository. Setup commands fetch upstream sources;
model downloads are initiated separately by the user. Their licenses must be
reviewed independently. Apache-2.0 is not a promise that every optional source
or checkpoint can be used commercially.

## Runtime and reference sources

The optional Rust build resolves [PyO3](https://github.com/PyO3/pyo3),
[Serde](https://github.com/serde-rs/serde), [serde_json](https://github.com/serde-rs/json),
[tiny_http](https://github.com/tiny-http/tiny-http) and
[cc](https://github.com/rust-lang/cc-rs) through [Cargo.lock](Cargo.lock).
These direct dependencies offer MIT or Apache-2.0 terms. Run
`cargo metadata --locked --all-features --format-version 1` to inspect
the resolved dependency versions and license fields.

LMengine implements its own scheduler informed by
[vLLM's scheduling design](https://github.com/vllm-project/vllm/tree/main/vllm/v1/core/sched).
The ordinary GGUF profiles use the pinned llama.cpp engine and draw on
[Betelgeuse n-gram drafting](https://github.com/Betelgeuse-AI/Betelgeuse/blob/main/docs/ngram-mod.md).
The optional external server recipe follows the
[Betelgeuse Qwen4 profile](https://github.com/Betelgeuse-AI/Betelgeuse/blob/main/docs/betelgeuse-512k.md).
Neither project is vendored. The latent adapter follows the
[Coconut paper](https://arxiv.org/abs/2412.06769).

| Project / authors | Use in LMengine | Upstream license |
| --- | --- | --- |
| [SamsungLabs/LittleBit](https://github.com/SamsungLabs/LittleBit) — Banseok Lee and collaborators | LittleBit/LittleBit-2 training and checkpoint-format reference; optional pinned checkout | [CC BY-NC 4.0](docs/licenses/LittleBit.txt); noncommercial conditions remain applicable to that source and derived material |
| [llama.cpp / GGML](https://github.com/ggml-org/llama.cpp) — ggml authors and contributors | Native execution engine, C API, server, tools, and base code appearing in patches | [MIT](docs/licenses/llama.cpp.txt) |
| [InferSSD](https://github.com/wici-ai/inferssd) — WiCi AI and contributors | Optional SSD expert-offload engine and launcher | [Apache-2.0](docs/licenses/InferSSD.txt), plus [upstream notices](docs/licenses/InferSSD-NOTICE.txt) including MIT components |
| [MLX](https://github.com/ml-explore/mlx) and [MLX-LM](https://github.com/ml-explore/mlx-lm) — Apple and contributors | Apple Silicon arrays, model registry, tokenizer, generation, and serving | MIT |
| [Transformers](https://github.com/huggingface/transformers) — Hugging Face and contributors | Model graphs, tokenizers, conversion references, and research architecture integrations | Apache-2.0; individual files may retain additional notices |
| [Based](https://github.com/HazyResearch/based) — Hazy Research and contributors | Portable hybrid-model adapter following author inference code | [Apache-2.0](docs/licenses/Based.txt) |
| [TorchScale](https://github.com/microsoft/torchscale) — Microsoft and contributors | RetNet reference integration | [MIT](docs/licenses/TorchScale.txt) |
| [UniLM / YOCO](https://github.com/microsoft/unilm) — Microsoft and contributors | Adapted YOCO decoder and retention equations | [MIT](docs/licenses/YOCO.txt), plus [UniLM notices](docs/licenses/UniLM-NOTICE.txt) |
| [Flash Linear Attention](https://github.com/fla-org/flash-linear-attention) — Songlin Yang, Yu Zhang, Zhiyuan Li and contributors | Portable HGRN2 adapter equations and checkpoint naming | [MIT](docs/licenses/FLA.txt) |
| [OpenNLPLab/HGRN2](https://github.com/OpenNLPLab/HGRN2) — HGRN2 authors | Research comparison/reference checkout; our HGRN2 adapter follows FLA | No root license file found at the pinned checkout; no general redistribution grant is asserted here |
| [StripedHyena](https://github.com/togethercomputer/stripedhyena) — Together AI and contributors | Author-reference Hyena blocks and filter recurrence | [Apache-2.0](docs/licenses/StripedHyena.txt) |
| [Transformer-XL](https://github.com/kimiyoung/transformer-xl) — Transformer-XL authors | Optional author-reference integration | [Apache-2.0](docs/licenses/Transformer-XL.txt) |
| [Megalodon](https://github.com/XuezheMax/megalodon) — Max Ma and contributors | Adapted portable EMA and normalization implementation | [MIT](docs/licenses/Megalodon.txt) |
| [TTT-LM-PyTorch](https://github.com/test-time-training/ttt-lm-pytorch) — test-time-training contributors | Optional author-reference integration | [MIT](docs/licenses/TTT.txt) |
| [Ouro](https://huggingface.co/ByteDance/Ouro-1.4B) — ByteDance and contributors | Adapted recurrent-depth decoder following the pinned Qwen-derived checkpoint code | Apache-2.0 as declared by the release; retain its file-level notices |

Adaptations replace some author kernels with portable operations and add local
checkpoint loading, caching, and serving. Source docstrings identify the relevant
upstream implementations. Exact research revisions are recorded in
[reference-sources.json](docs/reference-sources.json); the Ouro revision is in
[latent-sources.json](docs/latent-sources.json). Native runtime revisions are
pinned in `littlebit_runtime/cli.py` and InferSSD in `littlebit_runtime/ssd.py`.

Coconut's continuous hidden-state feedback is an architectural reference for
the latent experiment. LM Studio is a feature reference for model discovery
and local serving. Neither project's repository is bundled here.

Python packages and upstream engines also have transitive dependencies with
their own notices. This list covers direct runtime/reference sources, not an
exhaustive dependency bill of materials. Preserve the licenses distributed
with installed packages and fetched repositories.

## Model weights

There are no bundled or preinstalled models in the GitHub repository. References
to model names, hashes, test fixtures, and download examples are not weights.
Downloaded checkpoints retain their own licenses and any applicable base-model
conditions. The LMengine Apache-2.0 license does not cover those checkpoints.
