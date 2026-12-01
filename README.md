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
- A local server panel with start/stop, model load/unload, model IDs, and a copyable base URL.
- Native CPU/Metal execution and a CUDA build option; separate packed-weight MLX inference on supported Macs.
- Optional InferSSD offload for supported routed-expert MoE GGUFs.
- Additional research architecture adapters and experimental latent-vector feedback. See [support and validation limits](docs/architecture-support.md).

## Requirements

- macOS, Linux, or Windows 10/11, Git, Python 3.13, a C/C++ build toolchain, CMake, and Ninja.
- [uv](https://docs.astral.sh/uv/) for the installation commands below.
- Apple Silicon and Metal for MLX; NVIDIA hardware and a CUDA toolkit for CUDA builds.
- OpenSSL development headers/libraries for HTTPS support in the native tools.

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
empty. Open **Discover models** to download a compatible model, or copy your
own model files into `models/` and restart the web command. No checkpoint is
downloaded by the basic setup/build commands.

Setup fetches pinned LittleBit and llama.cpp source revisions and applies the
patches in `patches/`. Existing conflicting source changes produce an error.
Build output goes to `build/<backend>/bin`. Extra CMake options follow `--`:

```sh
./bin/lmengine build --backend cuda -- -DCMAKE_CUDA_ARCHITECTURES=89
```

Use `-DOPENSSL_ROOT_DIR=/path/to/openssl` after `--` if CMake cannot find your
OpenSSL installation. `bin/littlebit` remains an alias for existing scripts.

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

A local Gemma 4 checkpoint with `coconut_config.json` declaring one latent step,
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
| GET | `/v1/models` | Lists the explicitly loaded, ready model |
| POST | `/v1/chat/completions` | Text chat with ordinary JSON or streaming replies |

```sh
curl http://127.0.0.1:1234/v1/models
# Replace MODEL_ID with the ID shown in the panel or returned above.
curl http://127.0.0.1:1234/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"MODEL_ID","messages":[{"role":"user","content":"Hello"}],"max_tokens":32}'
```

The listener binds only to `127.0.0.1` and starts disabled on each app restart.
Unload releases model memory; Stop also closes the port. Both interrupt a
pending load or generation. API and chat have separate workers, so keeping
both loaded uses additional RAM. Responses, embeddings, image input, and tool
calling are not implemented by this chat endpoint.

## LittleBit and native tools

After obtaining a compatible local LittleBit checkpoint and its tokenizer:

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

The latest full local run passed **144 tests and 44 subtests**. Tests cover
checkpoint handling, native/MLX comparisons, research adapters, downloads,
chat serving, and local API lifecycle. Some tests require the corresponding
source checkouts, builds, optional dependencies, and Apple GPU. Model-specific
validation is described in the support documentation; no weights are bundled.

Chats and drafts are saved in this browser's local storage. By default, web chat
caps replies at 512 generated tokens unless adjusted in **Parameters** (`max_tokens`).
Switching models sends conversation text using
the destination tokenizer/template, and the chat keeps one worker resident.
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
