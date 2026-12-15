# Added architecture implementations

All twelve researched families now have CPU PyTorch reference inference paths with local checkpoint loading and per-sequence state. Run them with `reference-run` / `reference-server`. **These reference implementations are separate from native GGUF/MLX ports.** Their tensor operations support CUDA through PyTorch; NVIDIA execution is untested on this Mac.

Validation uses small seeded checkpoints, independent reference equations, strict weight loading, prefill and cached decoding. No full pretrained checkpoint for these twelve families has been loaded here. Published variants, original tokenizers and distributed artifacts need separate validation.

| Family | Checkpoint path | State and limits |
| --- | --- | --- |
| RecurrentGemma / Griffin | Transformers HF dense or LittleBit | Recurrent/convolution state and local attention cache. |
| Zamba2 | Transformers HF dense or LittleBit | Hybrid Mamba2/attention cache and shared transformer weights. |
| Based | Based GPT config plus dense state dict | BaseConv, Taylor attention, sliding attention; base SwiGLU/pre-norm layout, author's halved window convention. |
| xLSTM Large | Transformers HF dense or LittleBit | Matrix memory and normalizer state. |
| RetNet | TorchScale config plus decoder state dict | Recurrent retention; `chunkwise_recurrent=false`. |
| HGRN2 | FLA HF dense or LittleBit | Expanded state, lower bounds and causal convolution; no hybrid attention or AttnRes. |
| YOCO | Author params/checkpoint or local JSON/state dict | Shared cross-decoder K/V, retention or sliding self-decoder; one device. |
| StripedHyena | Standalone author config/state dict | Official filters/engine with portable attention and FFT prefill. Hessian remote tensor mapping unverified. |
| Transformer-XL | Author's serialized `model.pt` | Adaptive log probabilities and segment memory. Explicit pickle opt-in and exact word tokenizer required. |
| Megalodon | ModelConf JSON plus consolidated state dict | Complex EMA, grouped timestep moments, chunk-local attention; no distributed shard consolidation. |
| TTT-Linear | HF-format author TTT checkpoint | Per-sequence fast weights and partial mini-batch state. |
| BLT | Transformers HF dense or LittleBit | Entropy/static patching; exact byte-prefix replay, slower than a patch cache. |

HGRN2 and the four Transformers families support LittleBit replacements for compatible linear layers. Other standalone ports currently load dense weights. Missing/extra weights produce an error.

## Run

```sh
./bin/lmengine reference-setup
uv pip install --python .venv/bin/python -r requirements-reference.txt
./bin/lmengine architectures --json
./bin/lmengine reference-run --model /path/to/local/hf-model \
  --device cpu --prompt 'Once upon a time' --max-tokens 32
./bin/lmengine reference-server --model /path/to/local/hf-model \
  --device cuda --port 8083
```

Pinned author sources: [reference-sources.json](reference-sources.json). Supply correct local Hugging Face tokenizer files in the model directory or with `--tokenizer /path/to/tokenizer`. BLT needs its matching byte tokenizer and Transformers HF checkpoint layout. Transformer-XL needs the checkpoint's exact word-to-ID mapping. Base research models remain base models; serving them through chat does not instruction-tune them.

Standalone JSON model types: `based`, `retnet`, `hgrn2`, `yoco`, `stripedhyena`, `megalodon`, `ttt`. Based's original GPT config is recognized by its `based.models.*` mixer. RetNet uses RetNetConfig fields, `vocab_size`, and `pytorch_model.bin` containing its decoder state dict. YOCO accepts original `params.json` + `checkpoint.pth` with `--architecture yoco`, or `config.json` + `pytorch_model.bin`. StripedHyena uses standalone author config fields in JSON plus `pytorch_model.bin`. Megalodon uses ModelConf fields, `model_type=megalodon`, and consolidated `pytorch_model.bin` or `model.safetensors`.

Transformer-XL requires an explicit choice because its artifact is executable Python pickle data:

```sh
./bin/lmengine reference-run --model /path/to/trusted/model.pt \
  --architecture transformer-xl --trust-pickle \
  --tokenizer /path/to/exact-word-tokenizer --prompt 'the city' --max-tokens 32
```

For web discovery, place compatible `config.json`, weights and tokenizer files under `models/`, then restart the web command. This Mac uses CPU reference workers. `web --backend cuda` selects CUDA workers. Pickle/custom-code models require explicit CLI launch.

## Latent reasoning

In the workspace, select **Loop**, **Coconut**, or **Both** for Llama, Qwen2, Qwen3
or GPT-2. These switches use ordinary embeddings without checkpoint-specific
markers. Each loop pass gets an independent KV cache at the same positions.
Coconut adds one or more continuous positions after the prompt. Both repeats
the model on those positions as well. The separate Rust GGUF worker was checked
on CPU and Metal against all four architectures, including Qwen2. For trained
marker protocols use the commands below. See [the controls](../README.md#inference-modes)
and [measured behavior](runtime-validation.md#combined-mode-example).

The described vector feedback matches [Coconut](https://arxiv.org/abs/2412.06769): a final normalized hidden vector becomes the next input embedding, retaining the cache and advancing the position. Useful reasoning requires latent-trained weights. The loop on ordinary weights does not establish improved reasoning.

The new `llama-latent` executable builds inside modified llama.cpp and uses CPU/Metal/CUDA through GGML. CUDA is untested. Native hidden states/logits match Transformers on tiny GPT-2, Llama and Qwen3 models, including marker positions and successive latent steps. Qwen2 shares the supported layout but has no dedicated native fixture. MLX tests cover all four families.

```sh
./bin/lmengine latent --backend metal --model /path/to/coconut.gguf \
  --prompt 'Your question' --latent-steps 6 \
  --start-token-id START_ID --end-token-id END_ID --n-predict 128
./bin/lmengine mlx-latent --model /path/to/coconut-hf \
  --prompt 'Your question' --latent-steps 6 \
  --start-token-id START_ID --end-token-id END_ID --max-tokens 128
```

Use the checkpoint's real marker IDs. `--experimental-no-markers` selects an untrained vector-feedback experiment. Native `--trace FILE` writes float32 hidden states followed by vocabulary logits per output position for numeric diagnosis.

[Ouro](https://ouro-llm.github.io/) is another plausible match: 1.4B/2.6B releases, with the larger one compared to dense 8B models. Its recurrent depth differs from Coconut's embedding feedback; consult the local Ouro adapter's validation.

The additional Ouro adapter preserves the released four-normalization decoder layout, recurrent iterations, early-exit output selection and separate KV state for every iteration/layer. It uses the local weights without executing a checkpoint's Python files. All iterations are still computed, so selecting an earlier output does not save compute. Tiny tests compare the port against the pinned author's layer bodies and cached replay. The current adapter targets SiLU/default-RoPE Ouro configurations and dense HF weights.

The official **Ouro-1.4B** checkpoint was downloaded separately for local validation, pinned and SHA-256 verified as recorded in [latent-sources.json](latent-sources.json). It is not bundled or preinstalled by this repository. Real CPU inference with four recurrent iterations continued `The capital of France is` with ` Paris.`. Cached one-token decode versus full-prefix replay had maximum absolute logit error `3.43323e-05`. The float32 model parameters occupy 5,738,610,692 bytes; process RAM includes further allocations. This validates the 1.4B release, not every Ouro variant or a reasoning benchmark.

```sh
./bin/lmengine reference-run --model /path/to/Ouro-1.4B \
  --prompt 'The capital of France is' --max-tokens 16
```

## Verification and licenses

```sh
uv pip install --python .venv/bin/python -r requirements-dev.txt
.venv/bin/python -m pytest tests -q
LITTLEBIT_TEST_GPU_LAYERS=99 .venv/bin/python -m pytest tests/test_latent_native.py -q
LITTLEBIT_TEST_BUILD=build/cpu .venv/bin/python -m pytest tests/test_latent_native.py -q
```

Author repositories retain their licenses. Adapted files cite their sources; Based/YOCO/Megalodon license copies are in [licenses](licenses). Samsung LittleBit remains CC BY-NC 4.0; model licenses are separate.
