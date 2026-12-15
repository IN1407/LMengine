# LMengine

A local inference runtime and dark blue chat workspace built around a modified
llama.cpp, with a separate MLX backend for Apple Silicon. Run supported GGUF
models, load packed LittleBit checkpoints, download models from Hugging Face,
and serve a local OpenAI-compatible chat endpoint without an API key.

**No model weights are included or preinstalled.** Choose your own models after
installation. Downloaded weights, caches, virtual environments, upstream source
clones, and build outputs are excluded from this repository.

Original LMengine contributions are licensed under **Apache-2.0**. Upstream
components retain their own licenses, including Samsung LittleBit's
**CC BY-NC 4.0** conditions. See [License and credits](#license-and-credits).

## Features

- Streaming chat with saved conversations, rename/delete controls, and model switching during a conversation.
- Sidebar token counts, generation speed, allocated model-weight memory, and inference-process RAM readings.
- Hugging Face search, quantization/file choices, grouped split shards, progress, cancel, and resumable downloads.
- Add local model folders and switch between **Off**, **Loop**, **Coconut**, and **Both** above the message box.
- One-click LittleBit export or experimental initialization, with progress, cancellation and separate output files.
- Two models on one local API port, independent streams in separate chats, and a live request queue.
- Optional Rust inference workers, model discovery, scheduling and settings translation.
- Opt-in GGUF profiles for verified n-gram drafting, prefill tuning and Q8 KV caching.
- Native CPU/Metal execution and a CUDA build option; separate packed-weight MLX inference on supported Macs.
- Optional InferSSD offload for supported routed-expert MoE GGUFs.
- Additional research architecture adapters and experimental latent-vector feedback. See [support and validation limits](docs/architecture-support.md).

## Requirements

- macOS, Linux, or Windows 10/11, Git, Python 3.13, a C/C++ build toolchain, CMake, and Ninja.
- [uv](https://docs.astral.sh/uv/) for the installation commands below.
- Apple Silicon and Metal for MLX; NVIDIA hardware and a CUDA toolkit for CUDA builds.
- OpenSSL development headers/libraries for HTTPS support in the native tools.
- Optional stable Rust 1.83+ and Cargo for the native runtime extension and GGUF experimental modes.

CUDA is implemented through GGML's CUDA backend but has not been compiled or
tested on NVIDIA hardware in this project. CPU, Metal, and MLX paths have been
tested on an Apple M3 Pro. Windows requires Visual Studio Build Tools with
**Desktop development with C++** (including the Windows SDK). Windows launchers
and executable discovery are covered by automated tests on macOS; a real
Windows build and Linux desktop click test still require those operating systems.

## Install and launch

### Desktop setup

After cloning or extracting the repository, choose the setup entry for your OS:

| OS | Setup | Desktop launcher created |
| --- | --- | --- |
| macOS | Double-click `setup.command` | `LMengine.command` |
| Windows | Double-click `setup.cmd` | `LMengine.cmd` |
| Linux | Run `./setup.sh` in a terminal | `LMengine.desktop` and a companion `LMengine.sh` |

On Linux, double-click **LMengine.desktop** after setup. Your desktop environment
may ask you to select **Allow Launching** or **Trust and Launch** for the new
shortcut. The launcher opens a terminal and then your default browser; it does
not depend on the file manager's setting for executing shell scripts. Keep the
companion `LMengine.sh` next to the desktop entry. Setup uses the configured XDG
Desktop location. Windows uses the system Desktop location, including redirected
or OneDrive Desktops.

On macOS or Linux, you can also run:

```sh
./setup.sh
```

Git, uv, and a C/C++ toolchain must already be installed. Setup creates the
Python environment, installs dependencies, fetches pinned source, builds the
native backend, and creates the Desktop launcher for your OS.
Apple Silicon uses Metal and installs MLX support;
other machines select CUDA when `nvcc` is available, otherwise CPU. Setup does
not download models. Dependency installation and compilation need network
access and can take several minutes.

Double-click the Desktop command to start LMengine and open your default browser
once the app is ready. Keep its Terminal window open; press **Ctrl+C** to stop
the app. If the workspace is already running on the selected port, the launcher
opens it without starting another server. The default web port is `8080`.

For an existing installation, create or repair just the Desktop launcher with:

```sh
./setup.sh --launcher-only
# Other options:
./setup.sh --backend cpu --no-mlx
./setup.sh --launcher-only --desktop-dir /path/to/Desktop
./bin/lmengine-desktop --port 8085
```

On Windows, the equivalent options are:

```bat
setup.cmd --launcher-only
setup.cmd --backend cpu
setup.cmd --backend cuda
setup.cmd --launcher-only --desktop-dir "D:\Desktop"
bin\lmengine.cmd web --port 8085
```

Windows setup detects an installed Visual Studio C++ toolchain with `vswhere`
when launched from Explorer. If detection fails, run `setup.cmd` from the
**x64 Native Tools Command Prompt for Visual Studio**. CUDA also requires an
installed, compatible NVIDIA CUDA toolkit. Setup does not change PowerShell
execution policy. Windows uses `.venv\Scripts\python.exe` and native `.exe`
builds; MLX remains Apple-only.

The Desktop launcher points to this checkout. If you move the folder, rerun
setup from its new location. Existing unrelated Desktop files are preserved;
setup chooses a numbered filename when necessary.

### Manual installation

```sh
git clone https://github.com/IN1407/LMengine.git
cd LMengine
uv venv --python 3.13 .venv
./bin/lmengine setup
uv pip install --python .venv/bin/python -r requirements.txt cmake ninja

# Choose one native backend:
./bin/lmengine build --backend metal  # Apple Silicon
# ./bin/lmengine build --backend cpu
# ./bin/lmengine build --backend cuda

# Optional MLX support on Apple Silicon:
# uv pip install --python .venv/bin/python -r requirements-mlx.txt

mkdir -p models
./bin/lmengine web --port 8080
```

Open [http://127.0.0.1:8080](http://127.0.0.1:8080). Your model library starts
empty. Use **Folders** to add a directory or **Discover models** to download a compatible model.
The basic setup and build commands leave model selection to you.

Setup fetches pinned LittleBit and llama.cpp source revisions and applies the
patches in `patches/`. Existing conflicting source changes produce an error.
Build output goes to `build/<backend>/bin`. Extra CMake options follow `--`:

```sh
./bin/lmengine build --backend cuda -- -DCMAKE_CUDA_ARCHITECTURES=89
```

Use `-DOPENSSL_ROOT_DIR=/path/to/openssl` after `--` if CMake cannot find your
OpenSSL installation. `bin/littlebit` remains an alias for existing scripts.

### Rust runtime

When Cargo is available, the native build also attempts to install the Rust
extension and worker. To add them to an existing build, match its backend and
restart LMengine.

```sh
./bin/lmengine build-rust --backend metal
./bin/lmengine-desktop --backend metal
```

Use `--backend cpu` or `--backend cuda` with the corresponding native build. The `--core-only` option
builds just the extension for library scans, GGUF metadata, scheduling, memory
profiles, sampler settings and Q1 packing. The GGUF worker uses the existing
llama.cpp kernels through a narrow C++ bridge. PyTorch and MLX keep their native
tensor operators. Ordinary inference remains available without Rust.

For a compatibility run, start with `LMENGINE_DISABLE_RUST=1 ./bin/lmengine web`. This selects the
Python policies and disables experimental GGUF modes. Set the mode to **Off**
on any model previously saved with those modes. See [runtime validation](docs/runtime-validation.md).

## Use a local folder

1. Click **Folders**, paste a full path such as `~/Models` or `/Volumes/SSD/Models`, then click **Add folder**.
2. Choose a model if several are found. You can also choose a single checkpoint directory.
3. Pick an inference mode above the message box, or select **LittleBit** to make a separate GGUF. Send a message to load your selection.

Additional folders are read-only sources. The primary model directory stores
the folder list in `.lmengine-folders.json`, settings, downloads and packed copies.
Removing a folder keeps its files and any already loaded API worker. A disconnected
drive can be removed while offline. Re-adding the same folder keeps its saved
model settings. Scans skip hidden directories and external symlinks. Checkpoints
that require custom Coconut code are disabled in added folders.

### Inference modes

| Button | What runs | Defaults |
| --- | --- | --- |
| Off | Ordinary generation using the selected model's own backend | One normal forward pass |
| Loop | Reuse the decoder weights at the same positions, with independent KV state for each pass | Two passes per position |
| Coconut | Feed the final prompt hidden state into the decoder at the next position before sampling | One extra latent position |
| Both | Apply Loop to the prompt, latent positions and generated text | Two passes and one extra latent position |

Loop, Coconut and Both are **untrained experiments** on ordinary weights. A
model can repeat punctuation, emit spaces or stop immediately. They use more
compute. Each pass needs its own KV cache, and each latent step consumes one
position in the context. Turn the mode **Off** for normal replies. The Raw view
shows the generated token IDs. Latent positions have no printable token IDs.

Supported experimental decoders are Llama, Qwen2, Qwen3 and GPT-2 on compatible
GGUF, Transformers and MLX workers. Model-specific research and trained Coconut
adapters keep their native behavior. These experiments require SSD offload and
optimization profiles to be off. GGUF uses the default F16 KV cache without
context shifting. MLX uses full-precision KV state. **Parameters** adjusts
Loop passes (2–8) and Coconut steps (1–16). Chat and **Local server** save
separate per-model settings. An external client cannot reconfigure a loaded worker.

### Optimize a GGUF

Choose **Off** for inference mode, turn off SSD offload, then use **Optimize**.
All profiles start off. These are optional techniques adapted from the
[Betelgeuse documentation](https://github.com/Betelgeuse-AI/Betelgeuse).

| Choice | Behavior |
| --- | --- |
| N-gram drafting | Propose 2–8 tokens from matching eight-token sequences, then let the target model verify. Check accepted and drafted counts on the response. |
| Tuned prefill | Choose logical and physical batch sizes using context length and installed RAM. Manual batch overrides take precedence. |
| Q8 KV cache | Request Flash Attention with Q8 key/value caches and a prompt-cache cap of 128 MiB. Quantization can change the answer. |
| BasinKV | Specialized opt-in external CUDA server for one supported hardware and checkpoint configuration. Local tests cover the launch checks only. Unavailable on CPU and Metal. |

Drafting doubled decode speed on one repeated-text workload and slowed down
others. See [paired measurements and tradeoffs](docs/optimization-results.md)
and [BasinKV prerequisites](docs/runtime-validation.md#optional-betelgeuse-server).

## Download and select models

In **Discover models**, search by name, organization, `owner/repository`, or a
Hugging Face repository URL. Open a repository, inspect the sizes and file
lists, and download a variant directly or select several variants together.

Split GGUF shards download as a complete set. Safetensors variants include
configuration and tokenizer metadata while keeping alternative weights
separate. Incomplete shard sets are disabled. Downloads continue when the
dialog closes; Retry reuses validated partial files at the pinned revision.
Compatible completed models appear in the model selector automatically.

Downloads are stored beneath `models/hf/`; unfinished files remain hidden in
`models/.hf-downloads/`. Job history lasts for the server session. Private and
gated repositories require an existing local Hugging Face login and approved
access. Review the checkpoint's license before downloading or using it.

LMengine rescans the models folder every five seconds while the app is open.
Ordinary local dense text checkpoints use the installed Transformers causal-LM
registry, so supported architectures do not require individual discovery entries.
This fallback supports CPU, Apple MPS, and CUDA. Existing GGUF, MLX, research,
and Coconut routes retain their dedicated loaders. Transformers fallback uses
local files and built-in classes; custom code and specialized quantization
formats require their own adapters. Unknown architectures, invalid configurations,
missing weights, and incomplete shards appear as unavailable with a reason in
both model pickers. Compatibility detection does not guarantee that every model
variant or GPU operator has been validated.

Downloading a checkpoint does not add support for an unsupported architecture.
GGUF, MLX, LittleBit, and research checkpoints use different loaders. Research
PyTorch adapters are not native GGUF or MLX ports.

A trusted Gemma 4 checkpoint in the primary library with `coconut_config.json` declaring one latent step,
`coconut_gemma.py`, and merged `model.safetensors` is discovered as a Coconut
model. The worker uses that checkpoint's feedback code and JSON assistant-message
protocol. It runs on Apple MPS, CUDA, or CPU; it does not use the GGUF or MLX
loader. A large BF16/F16 checkpoint can require substantial memory, and the
current generation loop recomputes the full prefix for every token.

### System prompt and Raw view

Open **System prompt** in the sidebar to save instructions for the current chat.
Each request sends them as a system message to the selected model's chat
formatter. Changing models uses the new model's template. Jinja templates that
reject system roles report an error rather than dropping the instructions (while
`llama.cpp`'s chat adapter folds system instructions into the first user message
when a template lacks a dedicated system role). MCPilot retains its trained JSON
message protocol, including the system message.

Normal chat hides turn markers and separates thinking/reasoning blocks. Each new
assistant reply has a **Raw** button showing the complete token-decoded prompt
and sampled response, including special and stopping tokens. Raw traces are
saved with chat history in browser storage. They become available when
generation finishes; older or interrupted replies may have no trace. MCPilot's
continuous latent slot is described separately because it has no printable token
representation. API clients can request the same trace with `include_raw: true`.
Native GGUF workers need the included `server-raw.patch` and a rebuilt
`llama-server` for full streamed response token traces.

### Model parameters and Presets

Click **Parameters** in the chat topbar (or configure a model inside **Local
server**) to set per-model overrides saved in `models/.lmengine-settings.json`:

- **Inference** settings include `inference_mode`, `loop_passes`, `latent_steps` and `optimization`.
- **Context & token limits**: `context_length` (shows native model context
  alongside active context), `max_input_tokens`, `overflow_policy` (`error` vs
  rolling `truncate` preserving system prompts and the latest message),
  `max_tokens` (`-1` for unlimited), `n_keep`, and `enable_thinking`.
- **Sampling & penalties**: `temperature`, `top_p`, `top_k`, `min_p`,
  `typical_p`, `seed`, `stop`, `repeat_penalty`, `repeat_last_n`,
  `presence_penalty`, `frequency_penalty`, DRY, XTC, and Mirostat.
- **Load & hardware options** (reload the worker when changed): `gpu_layers`,
  `threads`, `batch_size`, `ubatch_size`, `flash_attn`, `kv_offload`,
  `cache_type_k` / `cache_type_v`, `kv_bits` (MLX), `load_mode` (`mmap`/`mlock`),
  `rope_freq_base`, `rope_freq_scale`, and `ctx_shift`.
- **Presets**: save named parameter sets and apply, update, or delete them on
  either Chat models or Local API Server models.

## Local API server

Open **Local server**, choose an available port (default `1234`), press
**Start server**, select an installed model, configure any per-model load or
default generation settings (including an optional default `system_prompt`), and
press **Load model**. External API clients calling `/v1/chat/completions` use
the loaded server context/hardware configuration and inherit omitted generation
parameters from that model's saved server settings (while still allowing explicit
per-request sampling overrides). Copy the base URL, normally `http://127.0.0.1:1234/v1`,
into an OpenAI-compatible client. **No API key is required.** If a client
insists on a key field, use a placeholder such as `local`; LMengine does not
validate it or contact OpenAI.

Supported endpoints:

| Method | Endpoint | Behavior |
| --- | --- | --- |
| GET | `/v1/models` | Lists all explicitly loaded, ready API models |
| GET | `/health` | Reports API readiness and scheduler activity |
| POST | `/v1/chat/completions` | Text chat with ordinary JSON or streaming replies |

```sh
curl http://127.0.0.1:1234/v1/models
# Replace MODEL_ID with the ID shown in the panel or returned above.
curl http://127.0.0.1:1234/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"MODEL_ID","messages":[{"role":"user","content":"Hello"}],"max_tokens":32}'
```

The listener binds only to `127.0.0.1` and starts disabled on each app restart.
Responses, embeddings, image input, and tool calling are not implemented by
this chat endpoint.

### Running two models

In **Local server**, select another installed model and press **Load second
model**. Both stay available on the same port. Send the exact `model` ID from
`/v1/models` with each request. Omitting it works only when one model is ready.
Select a worker to see its settings and memory use. **Unload** cancels only
that model's work. **Stop server** releases both API workers and closes the port.

In web chat, start a reply, open **New conversation**, choose another model
and send a message. Both replies can stream at once. The stop button affects
the current conversation. Chat releases its temporary second worker when that
reply finishes. API workers stay separate from chat, so each loaded copy needs
memory for its weights and context.

LMengine switches to **Multi-model** automatically when two distinct models
are active and returns to single-model scheduling when one remains. The
[vLLM-inspired scheduler](https://github.com/vllm-project/vllm/tree/main/vllm/v1/core/sched)
uses the installed backends without requiring vLLM. It runs up to two workers
at a time across chat and the API. Requests wait in arrival order for their
worker while other models can make progress. Up to 16 requests can wait.
A full queue returns HTTP 429 and a five-minute queue timeout returns HTTP 503.

In multi-model mode, native GGUF API workers can continuously batch two
requests within one shared KV cache. Set positive `max_input_tokens` and
`max_tokens` in server settings or on each request. For example, two requests
limited to 1,536 input and 512 output tokens each fit a 4,096-token context.
Requests without both limits get the worker to themselves. Chat, InferSSD,
MLX, experimental GGUF, BasinKV and Python workers run one request per worker. Different models always
use separate weights and KV caches.

## LittleBit and native tools

Choose **LittleBit** beside the inference modes to create a separate GGUF in
the primary library's `LittleBit/` subdirectory. The action depends on the source.

- **Export LittleBit** preserves a supported checkpoint's existing trained factors.
- **LittleBit** on a single Llama, Qwen2 or Qwen3 GGUF or dense Hugging Face
  safetensors checkpoint initializes two scaled binary low-rank terms per
  supported projection. The second approximates the residual. The result is
  **untrained** and can lose substantial quality. This action does no fine-tuning.
- **LittleBit ✓** means the selected GGUF already contains packed factors.

The offline subprocess uses temporary storage and can be cancelled. A completed
copy is selected automatically if the original chat and model are still active.
Repeating the action reuses an intact copy with the same source fingerprint.
Keep space for staging and the output. Select the original in the model menu
to switch back. Loop, Coconut and Both work on supported packed GGUFs too.

For command-line export of an existing LittleBit checkpoint and tokenizer:

```sh
./bin/lmengine convert /path/to/checkpoint --outtype f16 -o models/my-model.gguf
./bin/lmengine run --backend metal -m models/my-model.gguf
./bin/lmengine mlx-generate --model /path/to/checkpoint \
  --prompt 'Hello' --max-tokens 32
```

The packed converter targets Llama, Qwen2/Qwen3, Gemma2/Gemma3, Phi3/Phi4,
and OPT families. Llama, Qwen3, and OPT have packed-path validation; other
families need checkpoint-specific validation. Dense export is available with
`--format dense` and increases disk and memory requirements.

The native launcher exposes the upstream CLI, server, benchmarking, tokenizing,
perplexity, GGUF splitting, quantizing, and other built tools:

```sh
./bin/lmengine serve --backend metal -m models/my-model.gguf --port 8081
./bin/lmengine bench --backend metal -m models/my-model.gguf
./bin/lmengine tool gguf-split --help
./bin/lmengine tool quantize --help
```

This does not imply every upstream operation works on packed LittleBit factors.
See [architecture support](docs/architecture-support.md) for backend limitations.

## Optional research and SSD backends

```sh
uv pip install --python .venv/bin/python -r requirements-reference.txt
./bin/lmengine reference-setup
./bin/lmengine architectures

# Optional supported MoE expert offload:
./bin/lmengine ssd-setup --backend metal
```

Reference setup fetches pinned source snapshots and Ouro code/configuration,
not pretrained weights. InferSSD is a separate engine for specific routed MoE
GGUF profiles; dense LittleBit and MLX models cannot enable its offload mode.
Larger-than-RAM MoE generation has not been validated here.

- [Architecture research and sources](docs/architectures.md)
- [Architecture support and validation](docs/architecture-support.md)
- [InferSSD setup and limits](docs/ssd-offload.md)

## Development and tests

```sh
uv pip install --python .venv/bin/python -r requirements-dev.txt
.venv/bin/python -m pytest tests -q
```

See [runtime validation](docs/runtime-validation.md) for exact test results,
Rust and compatibility commands, CPU and Metal numerical checks, and live
browser and API tests. Some tests require the corresponding source checkouts,
builds, optional dependencies and Apple GPU. No weights are bundled.

Chats and drafts are saved in this browser's local storage. By default, web chat
caps replies at 512 generated tokens unless adjusted in **Parameters** (`max_tokens`).
Switching models sends conversation text using the new model's tokenizer and
template. Sequential chat keeps one worker resident.
Memory readings describe runtime allocations and process RAM, not GGUF file size.

## License and credits

Copyright 2026 IN1407 and LMengine contributors. Original LMengine contributions
are licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) and
[third-party credits and license scope](THIRD_PARTY_NOTICES.md).

This project builds on SamsungLabs LittleBit, llama.cpp/GGML, Apple MLX/MLX-LM,
Hugging Face Transformers, WiCi AI InferSSD, and the research implementations
listed in the credits. Their code and adaptations retain applicable upstream
notices. **LittleBit's CC BY-NC 4.0 source conditions remain in effect; removing
weights does not relicense that source.** Downloaded checkpoints also retain
their own licenses and applicable base-model conditions.

LMengine is independent and is not endorsed by the upstream organizations.
