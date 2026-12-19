# Runtime acceptance checks

For the current top-bar builder, see [saved model variants](variant-validation.md).
The older measurements below use “Both” for Loop and Coconut selected together.

Keep ordinary generation identical with the new switches off. Every experimental
mode must change the actual forward pass, report its settings and use fresh
request-local caches. Loop shares weights across passes at the same positions.
Coconut advances the position with a final hidden vector before sampling. Both
repeats the decoder at that extra position as well. Input model
directories must stay read-only. No checkpoint code may run during discovery.

## Release checks

- Compare all four modes against tiny independently evaluated Transformers
  graphs, including incremental decode, limits, cancellation and invalid options.
  Check the Rust worker against float32 reference logits on the CPU. Verify
  MLX numerics against a manual embedding pass when MLX is available.
- Run the full Python suite with Rust enabled and the compatibility path forced.
  Cover folder persistence, path collisions, removal, malformed configs,
  queue ordering, independent unloading, settings round trips and raw streams.
- Run Cargo tests, rustfmt and Clippy with warnings denied. Check the actual
  CPU and Metal builds against two installed GGUFs with temporary settings.
- Use five paired runs per model, backend and workload. Record prompt throughput,
  first-token latency, decode tokens per second, peak sampled process RSS,
  draft acceptance and token sequence agreement for greedy inference.
  Keep speculative optimizations opt-in unless the target workload gains at
  least 10% in speed or memory with no correctness failures and no other key
  metric more than 5% worse. The decision date is December 14, 2026.
- Provide a single-switch rollback and leave default inference available without
  Rust. Keep hardware-specific paths disabled on unverified hardware. Report
  unsupported combinations instead of silently changing behavior.

## Results on December 15, 2026

The first project run passed 154 tests and 44 subtests. The expanded checks ran
on an Apple M3 Pro with Python 3.13, Rust 1.100.1, and patched llama.cpp
`184862801a8747ca9fc0a84501419581aa9d37aa`. The Rust toolchain for this
checkout is local to the ignored build directory. A normal Cargo installation
also works.

| Check | Result |
| --- | --- |
| Full Python suite with Rust | 200 passed, 106 subtests passed |
| Python compatibility run | 196 passed, 90 subtests passed, four Rust-specific tests skipped |
| Rust default features | Seven passed |
| Rust with all features and targets | Seven library tests and three worker tests passed |
| rustfmt and Clippy | Formatting passed, Clippy passed with warnings denied |
| GGUF numerical replay | All 16 architecture and mode combinations passed on both CPU and Metal |
| Live two-model serving | Independent cancellation, deterministic retry, continuous batching, unload and single-model recovery passed on CPU and Metal |
| Chromium workspace | Folder, settings, reload, combined chat, Raw view, profile conflict, packing, two simultaneous API requests and removal passed on CPU and Metal |

In a separate live run with Rust disabled, ordinary CPU GGUF chat reproduced
the same eight SmolLM2 IDs shown by the Metal baseline. The Transformers
worker still ran Both on MPS. No Rust-only GGUF modes were offered.

The Python suite reports a PyTorch deprecation warning for the upstream RetNet
TorchScript path. Compiling the C++ bridge reports two unused functions in the
upstream llama.cpp Jinja headers. Neither warning indicates a failed check.
The [performance report](optimization-results.md) records all gate decisions,
including regressions. See [IMPOSSIBLE.md](../IMPOSSIBLE.md) for failed checks
and retest instructions.

## Combined mode example

The prompt was “Name one color of the sky.” with the SmolLM2-135M-Instruct
GGUF on Metal, temperature zero, and an eight-token limit. Streamed and plain
HTTP returned the same text and token IDs for each mode.

| Mode | Passes | Extra positions | Actual text |
| --- | ---: | ---: | --- |
| Off | 1 | 0 | The sky is a beautiful and vibrant color |
| Loop | 2 | 0 | `_-------` |
| Coconut | 1 | 1 | `-` followed by end of generation |
| Both | 2 | 1 | `---_----` |

The Both response included these fields. The example omits unrelated fields.

```json
{
  "inference": {"mode": "both", "passes": 2, "latent_steps": 1, "experimental": true},
  "raw": {"response_token_ids": [29, 29, 29, 79, 29, 29, 29, 29]}
}
```

The eight Off IDs were [504, 6376, 314, 253, 3953, 284, 8685, 2380].

These results demonstrate how sharply quality can deteriorate on untrained
weights. A packed Qwen3 LittleBit model also emitted only spaces in a five-token
Both run on GGUF and MLX. Training a model for binary factors does not train it
for repeated passes or latent feedback. Use **Off** for ordinary generation.

## Runtime boundaries

- The Rust extension walks the library, groups split GGUFs, reads bounded GGUF
  headers, picks the next runnable request, plans memory and native flags,
  translates generation options and packs Q1 sign blocks. The Python fallback
  implements the same contracts. Tests include 600 randomized backend and
  settings combinations, queue comparisons and sign-byte parity.
- The GGUF experimental worker owns HTTP/SSE, token limits, stop sequences, UTF-8
  boundaries, chunked prefill, recurrent and latent passes and request-local
  generation. The C++ bridge keeps llama.cpp's model, sampler, chat-template and
  tensor operations. Independent caches share one set of weights. The physical
  prefill chunk is bounded by both batch limits, context length and 512.
  The gateway reports active settings and effective values in `/api/models`.
- The ordinary GGUF server retains continuous batching. The gateway controls
  processes, settings and cancellation. Chat and Local server share a worker
  for a matching model ID and compatible load settings. The scheduler counts
  reservations across both panels. An unbounded GGUF request runs alone.
  The MLX Qwen4 worker interleaves two sessions with separate KV caches and
  random keys. Ejecting one panel releases only its claim on the weights.
- PyTorch and MLX keep their framework loaders, caches, sampling and tensor
  operators. The Python gateway and browser remain compatible with the existing
  local API. The desktop GUI, shared library loading and CUDA build have not
  been tested on Windows or Linux in this run.
- The GGUF probe checks independently computed Transformers logits at the last
  prompt position and after two incremental tokens, with two-token chunks,
  up to three passes and two latent steps. Absolute and relative tolerances
  are 0.0004 and 0.002. Reference tests also check cache identity, lengths,
  fresh-request replay, overflow, and markerless MLX embeddings.

## Local controls

The workspace uses same-origin loopback endpoints. The optional OpenAI-compatible
server exposes generation and model listing separately. It ignores per-request
load options, including attempts to override a pinned worker's inference mode.

| Workspace endpoint | Meaning |
| --- | --- |
| `GET /api/folders` | Return the primary and additional folders, counts and availability |
| `POST /api/folders` | Supply `{"action":"add","path":"~/Models"}` or use `remove` with a saved path |
| `GET /api/models` | Check model IDs, existing features, chat formatting, packing actions, optimization profiles, worker status and queue |
| `GET /api/chat/runtime` | Check chat workers and queue without scanning the library. MLX reports completed and total weight bytes in `load_progress` during loading |
| `POST /api/chat/eject` | Supply `{"model":"gguf/example.gguf"}` to release the idle primary chat session. Active Chat requests and changed model IDs return HTTP 409 |
| `GET /api/server` | Return API status, worker identity, sharing state, queue and recent request metadata |
| `GET /api/server/log?request=ID` | Inspect an active or recent request and response in memory. Expired entries return HTTP 404 |
| `POST /api/variants` | Supply `{"model":"gguf/example.gguf","features":["loop","coconut","littlebit"]}` to create or reuse a variant. Include `"action":"preview"` to check compatibility and see which features are present first |
| `POST /api/littlebit` | Supply `{"model":"gguf/example.gguf"}` to start or reuse an export, or `{"action":"cancel"}` to cancel |
| `GET /api/littlebit` | Read progress and the resulting model ID or an error |
| `POST /v1/chat/completions` | On the workspace port, supply optional `inference_mode`, `loop_passes`, `latent_steps` and `optimization` alongside text chat fields |

Saved variants determine the active features in Chat and Local server. The
workspace API still accepts per-request mode overrides for ordinary base
models. The default is `off`. Other values are `loop`, `coconut` and `both`.
Use `chat_template_kwargs` for the boolean `enable_thinking` and
`preserve_thinking` options or a string `reasoning_effort` when the model
supports them. The worker supplies active feature values to templates that
reference them. It uses the same settings to count and generate tokens.

Optimization defaults to `off`. Use `repeat`, `prefill`, `memory` or, on a
compatible external CUDA setup, `basinkv`. A profile requires ordinary GGUF
inference with SSD offload disabled. The native prompt-cache cap is 1/32 of
installed RAM, bounded between 32 and 1,024 MiB. Q8 limits the cap to 128 MiB.
This cap applies to cached prompts only. Weights, live sequence KV, draft
tables, temporary buffers and other processes use additional memory.

### LittleBit checks

The offline job works in a hidden staging folder. It validates the output
header and checks a path, inode, size and modification-time fingerprint before
publishing. This fingerprint is for reuse and change detection, not file
authentication. It never writes conversion results over the source. A
pre-existing output must carry the expected manifest and LittleBit metadata.

| Source in the temporary test library | Action | Projections | Output bytes |
| --- | --- | ---: | ---: |
| SmolLM2-135M-Instruct GGUF | Initialize | 210 | 79,035,840 |
| SmolLM2-135M-Instruct HF safetensors | Initialize | 210 | 79,035,840 |
| tiny1m Q4_0 GGUF | Initialize | 28 | 461,824 |
| Qwen3 LittleBit checkpoint | Export existing factors | 252 | 3,071,347,712 |

All four copies ran on Metal with Off and Both. Tests also cover source byte
preservation, idempotent reuse, cancellation without publishing partial output,
and linked paths. The original SmolLM2 GGUF occupied 270,886,400 bytes. Smaller
files do not establish equal quality or a corresponding reduction in RAM.
The temporary validation copies were removed after the checks.

## Optional Betelgeuse server

The portable profiles use the installed llama.cpp build. The
[ngram-mod method](https://github.com/Betelgeuse-AI/Betelgeuse/blob/main/docs/ngram-mod.md)
uses the target to verify draft tokens. The optional
[BasinKV recipe](https://github.com/Betelgeuse-AI/Betelgeuse/blob/main/docs/betelgeuse-512k.md)
requires a separate trusted Betelgeuse build. This Mac cannot validate the CUDA
path. Discovery never installs, looks for, or executes software in a model
folder. Only set `LMENGINE_BETELGEUSE_SERVER` to an absolute path to a trusted
`bel-server` executable that you administer.

The opt-in launch checks require Linux x86-64, a CUDA backend, one selected
SM86 GPU with at least 12,000 MiB of VRAM, driver 580 or later and at least
15 GiB of system RAM. Use the qwen4exp architecture with
`Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` and its second PLE shard.
A real load checks the installed binary's help and device listing, including
NVFP4, host KV and expert-cache controls. If needed, select one adapter using
`CUDA_VISIBLE_DEVICES`. Clear manual placement, cache, batch and RoPE overrides.
Compatible checks make a launch possible. They do not establish that the desired
context will fit, generate correctly or improve speed.

The recipe uses one sequence. It selects the short profile through 32,768
positions and a larger host cache above that. The upper allocation limit is
524,288. Full populated-context operation at that size is unverified. Hardware
validation and the open retest are recorded in [IMPOSSIBLE.md](../IMPOSSIBLE.md).

## Reproduction

Run from the project root with the pinned dependencies, both native builds,
optional MLX dependencies and research fixtures installed. For a standard Rust
installation, the commands below use the current Cargo on PATH. In this local
checkout the ignored toolchain can be selected first if needed.

```sh
if [ -x build/rust-tools/cargo/bin/cargo ]; then
  export CARGO_HOME="$PWD/build/rust-tools/cargo"
  export RUSTUP_HOME="$PWD/build/rust-tools/rustup"
  export PATH="$CARGO_HOME/bin:$PATH"
fi
export PYO3_PYTHON="$PWD/.venv/bin/python"
export LMENGINE_NATIVE_DIR="$PWD/build/cpu/bin"

./bin/lmengine build-rust --backend cpu
./bin/lmengine build-rust --backend metal
cargo fmt --all -- --check
cargo test --locked
cargo test --locked --all-features --all-targets
cargo clippy --locked --all-features --all-targets -- -D warnings
.venv/bin/python -m pytest tests -q
LMENGINE_DISABLE_RUST=1 .venv/bin/python -m pytest tests -q
LMENGINE_TEST_BACKEND=metal .venv/bin/python -m pytest tests/test_gguf_modes.py -q
```

After the first build these Cargo checks can run offline with `--offline`.
For the model checks, substitute your own local file paths and workspace model ID.
The browser check needs Python Playwright and its Chromium browser. It copies
one GGUF to a temporary library and removes the copy on exit.

```sh
small=models/SmolLM2-135M-Instruct.gguf
tiny="$(find models -name tiny1m.Q4_0.gguf -print -quit)"
.venv/bin/python tools/check_modes.py gguf/SmolLM2-135M-Instruct.gguf \
  --backend metal --modes off loop coconut both --tokens 8
.venv/bin/python tools/check_concurrency.py "$small" "$tiny" --backend cpu
.venv/bin/python tools/check_concurrency.py "$small" "$tiny" --backend metal
python3 tools/check_workspace.py "$small" --backend metal --screenshots build/ui-metal
.venv/bin/python tools/bench_profiles.py "$small" "$tiny" --backends cpu metal \
  --profiles off repeat prefill memory --pairs 5 --tokens 64 --output build/bench-check.json
```

If Chromium was installed inside this checkout use
`PLAYWRIGHT_BROWSERS_PATH="$PWD/build/playwright"` for the browser command.
The benchmark writes samples incrementally and appends a summary after all
trials. Its gate evaluates matching trial numbers, with missing data counted
as a failure. Run it without other workers generating text at the same time.
