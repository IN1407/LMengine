# Saved model variants

Use the three buttons at the top of Chat. Choose a model from the menu or add
its directory through **Folders**. Click **Create model** after reviewing the
name, existing features, compatibility and additional storage. The original
remains available. The new entry also appears under **Local server**.

## Capability checks

| Local source | Loop and Coconut | LittleBit |
| --- | --- | --- |
| GGUF | Llama, Qwen2, Qwen3 and GPT-2 with a matching Rust worker | Separate packed GGUF for these families, single-file input only |
| Transformers | Llama, Qwen2, Qwen3, GPT-2, Mistral, Mixtral, OPT, Phi-3, Qwen2 MoE and Qwen3 MoE | Local safetensors required. Dense Llama, Qwen2 and Qwen3 export to GGUF. The others use packed overlays |
| Apple MLX | Llama, GPT-2, Qwen2, Qwen3, Qwen3 MoE, Qwen3.5 and compatible Qwen4 text decoders | Floating or affine quantized safetensors with supported projections. Packed overlays share the rest of the checkpoint |
| Ouro via PyTorch | Keep trained loop depth and optionally add Coconut | Safetensors overlay |
| Trained Coconut adapter | Detect existing Coconut. Additional passes require a compatible adapter | No automatic conversion for custom code |

This matrix describes the code paths. Model-specific tensor names, dimensions,
tokenizers, custom architectures and missing shards can still prevent conversion
or inference. CUDA was unavailable for this validation. Qwen4 requires
`requirements-mlx.txt` on Apple Silicon, uses text only and expects local PLE
tables. The loader reads quantized n-gram rows on demand for the indexed
checkpoint tested here. A continuous position uses the boundary token ID only
for the n-gram lookup. Its decoder input is the previous hidden vector.

The builder reads model metadata, adapter type, factor keys and validated local
recipes. A filename alone never establishes a feature. The model selector controls
Loop, Coconut and LittleBit. Settings and presets ignore legacy feature overrides.
New variants inherit saved generation settings independently for chat and server.
Manifests reference a discovered
model ID and a fingerprint of its path and file metadata. They do not execute
checkpoint code. The app hides stale recipes after a rescan. Source checkpoints
and extra folders stay read-only. Select the original to return to ordinary
generation with the original model's settings.

Each model uses its own chat template and renderer. The
SmolLM2 CPU check used a temporary GGUF copy with a conditional Jinja template.
The combined variant received two passes, one latent step and the LittleBit
flag while retaining the system and user turns and reasoning effort. The installed
Qwen4 MLX checkpoint produced identical prompts across the original, the three
single features and the combined variant with thinking disabled.

## Checks on December 19, 2026

On an M3 Pro, each run started a fresh gateway after creating the variants in
an isolated primary library. The sources were in separately registered model
folders. For each source and backend the test sent two prompts to the original
and all seven combinations, once streamed and once as a single response.
Temperature was zero with a 12-token limit. The client supplied no mode override.
The harness compared response text, token IDs, token counts and inference
metadata for each pair. These checks test execution and persistence. They
cannot establish reasoning quality.

All 48 pairs matched, covering 96 requests across the three model and
backend combinations. Removing the explicit pass and step counts on the
second run reproduced the first run's token IDs in all 48 cases.

- **Qwen4-35B-A3B-MLX-4bit on Metal.** The overlay holds 120 packed shared
  expert projections across 40 layers and occupies 19,124,272 bytes. Routed
  experts, attention and vision weights are untouched. The worker reported
  19,721,649,688 bytes of model arrays on the original and 19,668,292,888
  with LittleBit, a saving of about 51 MiB. This excludes the on-demand tables,
  cache and other process allocations. It is a partial conversion.
- **SmolLM2-135M-Instruct Q8_0 on CPU and Metal.** Packing every eligible
  projection destroyed the response to a simple sky-color question. The
  selected policy packs the feed-forward up projections in layers 13–16 of
  this 30-layer model. The separate file is 141,713,856 bytes compared with
  144,811,360 originally. LittleBit alone mentioned blue. Loop and the
  three-feature variant produced punctuation on short prompts.
- **Browser.** Playwright checked the feature-first and model-first orders,
  mixed duplicates, reload, Chat, Raw output, two pinned local API workers,
  removal of an extra folder and layouts from 320 to 1320 pixels wide.

### Qwen4 answer checks

These are the observed answers within the first twelve generated tokens.
The questions were “What is the capital of France?” and “How many days are
in a week?” A missing answer includes any reply that hit the limit first.

| Selection | France | Days in a week |
| --- | --- | --- |
| Original | Paris | 7 |
| Loop | Paris | Repeated “officially” |
| Coconut | Paris | 7 |
| LittleBit | Paris | 7 |
| Loop + Coconut | Repeated “love” | Missing |
| Loop + LittleBit | Paris | 7 |
| Coconut + LittleBit | Missing | 7 |
| Loop + Coconut + LittleBit | Echoed question, missing answer | 7 |

**Quality check failed.** Keep these choices opt-in. The builder performs
inference and weight conversion without training. It cannot make arbitrary
models accurate under recurrent or continuous input, or guarantee compression
without quality loss.

## Reproduce

Run from the repository root with the configured virtual environment. For
the browser check, use a Python interpreter with Playwright and Chromium
installed and pass a real supported GGUF. The tool uses temporary folders.

```sh
.venv/bin/python -m pytest tests -q
LMENGINE_TEST_BACKEND=metal .venv/bin/python -m pytest tests/test_gguf_modes.py -q
LMENGINE_DISABLE_RUST=1 .venv/bin/python -m pytest tests -q
python3 tools/check_workspace.py "$GGUF_PATH" --screenshots build/variant-ui
```

For the gateway check, create all seven combinations through the builder in a
test library. Use the source ID from `/api/models` and the same primary directory.
Use default pass and step settings and no saved overrides. The command exits
on a missing recipe, worker failure, incomplete stream or mismatched response.
Inspect the JSON lines against the expected answers separately.

```sh
.venv/bin/python tools/check_modes.py "$SOURCE_ID" --variants --directory "$LIBRARY" \
  --backend metal --tokens 12 --prompt "What is the capital of France?" \
  --prompt "How many days are in a week?"
.venv/bin/python tools/check_modes.py "$GGUF_ID" --variants --directory "$GGUF_LIBRARY" \
  --backend cpu --tokens 12
```

Repeat the GGUF command with `--backend metal`. The default prompts are
“Name one color of the sky.” and “What is two plus two?”.
