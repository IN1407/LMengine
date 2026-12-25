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
- Attach images and documents with the **+** button, drag files onto the message bar, or paste an image. Text, code, CSV, Markdown, PDF and DOCX files are included as text. Native image input uses MLX-VLM on supported local MLX vision checkpoints, including Qwen4. Turn Optimize off and select the original model for images.
- Basic Markdown for bold, italic, headings, lists, quotes, links and code, with copy buttons on fenced code blocks. Model thinking appears in separate expandable blocks.
- Sidebar token counts, generation speed, allocated model-weight memory, and inference-process RAM readings.
- Hugging Face search, quantization/file choices, grouped split shards, progress, cancel, and resumable downloads.
- Choose a model from a local folder and save any supported combination of **Loop**, **Coconut** and **LittleBit** in the top bar.
- Preview existing features, estimated storage and compatibility. Cancel weight conversion or reuse a completed variant.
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
| Linux | Double-click `setup.desktop` (requires Python 3) or run `./setup.sh` | `LMengine.desktop` and a companion `LMengine.sh` |

On Linux, keep **setup.desktop** in the project folder beside **setup.sh**.
Double-click **LMengine.desktop** after setup. Your desktop environment
may ask you to select **Allow Launching** or **Trust and Launch** for either
file. The launcher opens a terminal and then your default browser. It does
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
Python policies and disables GGUF Loop and Coconut. Select the original model
for this run. See [runtime validation](docs/runtime-validation.md).

## Use a local folder

Click **Folders** and choose **Open in Finder** on macOS or **Open in File Explorer**
on Windows to view the primary models folder. On Linux, choose **Open in File Manager**.

1. Click **Folders**, paste a full path such as `~/Models` or `/Volumes/SSD/Models`, then click **Add folder**.
2. Choose a model if several are found. You can also choose a single checkpoint directory.
3. In the top bar, select **Loop**, **Coconut**, **LittleBit** or any combination. You can choose the features before choosing the model.
4. For **LittleBit**, use the coverage slider on a supported source model. **Reset** restores the default for that model.
5. Review the proposed name and any compatibility warning. Click **Create model**. Send a message to run the selected result, or choose it later in Chat or **Local server**.

Additional folders are read-only sources. The primary model directory stores
the folder list in `.lmengine-folders.json`, settings, downloads and packed copies.
Removing a folder keeps its files and any already loaded API worker. A disconnected
drive can be removed while offline. Re-adding the same folder keeps its saved
model settings. Scans skip hidden directories and external symlinks. Checkpoints
that require custom Coconut code are disabled in added folders.

### Loading, ejecting and deleting models

Choose a model and click **Load** beside the selector to put it in memory
without sending a message. Sending a message also loads it on demand.
The bar tracks weight bytes on MLX and shows activity on other backends.
Use **Cancel** to stop a load or **Stop** to interrupt a reply.
**Eject** releases an idle Chat session. **Unload** releases a model in
**Local server**. When both share a model, its weights stay in memory until
both release it. Ejecting and unloading keep your model files on disk.

The **trash button** beside Load opens a preview with the files, their total
size and any dependent variants. **Delete permanently** removes the listed
files from the primary library. Deleting a variant keeps the original and
weights shared by other variants. Deleting an original also removes the
dependent variants shown in the preview. Release any affected models in
Chat and Local server first. Chats are kept. Added folders remain read-only.

### Convert a model

Select an original model, click **Convert**, pick the output format and
precision, then click **Convert copy**. The dialog estimates the output size
and free space needed, including temporary GGUF data. **Log** follows the
worker and **Cancel** discards unfinished output. Completed copies appear in
the model menu and in the primary library's `Converted/` folder. The source
is unchanged. For custom variants and retrained models, select the original
checkpoint first. Conversion does not merge overlays or training patches.

- **GGUF** supports Q4_0, Q8_0, FP16, BF16 and FP32. Use a single GGUF file.
  Cross-format conversion needs a compatible architecture and tokenizer.
- **MLX** supports 4-bit and 8-bit affine weights on Apple Silicon and dense
  FP16, BF16 or FP32 weights. Some layers stay at higher precision.
- **Safetensors** writes dense FP16, BF16 or FP32 checkpoints. Llama, Mistral,
  Qwen2 and Qwen3 share the supported Transformers and MLX layouts. MLX-only
  models such as Qwen4 MoE keep their native tensor layout and MLX loader.
  The bundled GGUF exporter has no mapping for this Qwen4 MoE checkpoint.

Expanding 4-bit weights to 16-bit dequantizes the values stored in the model.
It uses more storage and cannot recover detail lost during quantization.

### Inference modes

The model menu keeps the original. A check mark means the model already has that feature.
For example, choose `Orchid-loop`, then press **Loop** and **Coconut**. The preview
identifies Loop as present. **Create model** adds only Coconut and selects
`Orchid-loop-coconut` if that chat is still idle and selected. Add **LittleBit** for
`Orchid-loop-coconut-littlebit`. Order of selection makes no difference. Repeating
a combination at the same coverage reuses the result. Changing LittleBit coverage
on an MLX or Transformers overlay builds from the original weights and preserves
the previous variant. For a packed GGUF, select the original to change coverage.

| Feature | What runs | Default |
| --- | --- | --- |
| Loop | Run the same decoder at each token position with an independent cache per pass | Two passes |
| Coconut | Feed the last prompt hidden state into the next position before sampling | One continuous step |
| LittleBit | Replace selected linear projections with scaled binary factors | Two terms per converted projection |

With Loop and Coconut together, every latent step also runs through each pass.
The **Raw** view shows sampled token IDs. Latent positions consume context
but have no text token ID. Each pass needs extra memory for its own cache.
The selected variant determines which features run. Ouro retains its trained
depth. To switch back, select the original. The Parameters editor and presets
ignore legacy mode, pass and step overrides. A new variant inherits the source
model's saved system prompt, sampling and generation settings separately for
Chat and **Local server**. Hardware and optimization settings stay local to
each model. Reusing a variant keeps its existing settings.

**Answer quality is experimental.** Ordinary checkpoints received no feedback
training. Replies can be wrong, repetitive or empty. Check the
[runtime limits](docs/runtime-validation.md#runtime-boundaries) before relying on
the output. The preview explains unsupported selections. Loop and Coconut
require SSD offload and optimization profiles off. GGUF requires the Rust
worker, F16 KV cache and no context shifting. MLX uses full-precision KV state.

### Optimize a GGUF or MLX model

Choose the original model, turn off SSD offload and open **Optimize** in Chat.
Check any compatible options. Chat saves them per model and applies them on
the next request. In **Local server**, choose the options under **Server
optimization**, then click **Load model** or **Apply model settings**.
The server shows the active choices beside the button. If Chat is already
loading or running the model, Local server defaults to those optimizations
unless you saved a server preference. **Use Chat optimizations** copies the
choices without changing server sampling, prompts or tool definitions.
Match the other load settings to share one copy of the weights.
Selection order does not matter. **Clear all** restores the default, Off.

**N-gram drafting** and **Tuned prefill** can run together with either **Q8 KV
cache** or **BasinKV · Apple Q4**. Choosing one cache replaces the other.
The external **BasinKV · CUDA** server has a fixed configuration and runs
alone. Normal CUDA GGUF workers can combine drafting, prefill and Q8.

On Apple Silicon, supported MLX text models (including Qwen4) use the
[separate Rust and Metal worker](rust/apple/README.md). The first optimized
load builds it with Cargo. Loop, Coconut and MLX overlays are incompatible
with this worker. These are optional techniques adapted from the
[Betelgeuse documentation](https://github.com/Betelgeuse-AI/Betelgeuse).

| Choice | Behavior |
| --- | --- |
| N-gram drafting | Propose 2–8 tokens from matching eight-token sequences, then let the target model verify. Check accepted and drafted counts on the response. |
| Tuned prefill | Choose batch sizes using context length and installed RAM. Manual batch sizes cap MLX prefill steps. |
| Q8 KV cache | Store keys and values in 8 bits. GGUF also requests Flash Attention and caps prompt caching at 128 MiB. Quantization can change the answer. |
| BasinKV · Apple Q4 | Use 4-bit KV on MLX or Metal GGUF. Qwen4 MLX uses a packed Metal attention kernel on indexed layers. |
| BasinKV · CUDA | Specialized external CUDA server for one supported hardware and checkpoint configuration. Local tests cover the launch checks only. |

Drafting doubled decode speed on one repeated-text workload and slowed down
others. See [BasinKV prerequisites](docs/runtime-validation.md#optional-betelgeuse-server).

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

Loop, Coconut and LittleBit normally operate on hidden states or weights and
need no extra prompt text. If a template uses `enable_loop`, `loop_passes`,
`enable_coconut`, `latent_steps` or `enable_littlebit`, LMengine supplies the
active feature values during rendering. The source template stays unchanged.
Token counting and generation use the same template options.

Chat remembers each reply's formatting when you switch models. It hides known
turn markers, renders Markdown and puts model-provided reasoning in expandable
**Thinking** blocks. A block opens as reasoning arrives. You can collapse it
while generation continues. If you stop the reply or hit the token limit
during thinking, the partial text stays available. The thinking toggle
appears for templates that support it.

LittleBit shows live generation speed in the Runtime panel and beneath the
reply once two tokens have been sampled. The rate includes reasoning tokens
and excludes prompt processing. Stopping early keeps the latest measurement.

Each new assistant reply has a **Raw** button showing the complete token-decoded prompt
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
| GET | `/v1/models` | Lists all explicitly loaded, ready API models |
| GET | `/health` | Reports API readiness and scheduler activity |
| POST | `/v1/chat/completions` | Text and function tools with JSON or streaming replies |

```sh
curl http://127.0.0.1:1234/v1/models
# Replace MODEL_ID with the ID shown in the panel or returned above.
curl http://127.0.0.1:1234/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"MODEL_ID","messages":[{"role":"user","content":"Hello"}],"max_tokens":32}'
```

The listener binds only to `127.0.0.1` and starts disabled on each app restart.
Choose **OpenAI Chat Completions** in the client. The Responses API, embeddings
and image input are unavailable.

### Using an agent or coding assistant

Use `http://127.0.0.1:1234/v1` as the base URL and copy the **entire** model ID
from `/v1/models`, including any slashes. Enable function tools in the client.
For example, [OpenCode](https://opencode.ai/docs/providers/) accepts a custom
OpenAI-compatible provider with `settings.baseURL`. [Continue](https://docs.continue.dev/customize/model-providers/top-level/openai)
uses `provider: openai` and `apiBase`. Set `useResponsesApi: false` if the client
would otherwise use Responses.

1. The client sends `tools` with function names, descriptions and parameter schemas.
   LMengine includes them in the model's chat template and prompt token count.
2. Look for `choices[0].message.tool_calls` or indexed `delta.tool_calls` in a
   stream. Assemble streamed calls by index and parse the JSON string in
   `function.arguments`. The finish reason is `tool_calls`.
3. The client validates the arguments, obtains any permissions and executes
   approved tools. LMengine never executes them. Append the assistant message,
   including its calls and any `reasoning_content`, then one `role: "tool"`
   message per result with the matching `tool_call_id` and text `content`.
   Send this history to the same endpoint for the next step.

Tool support depends on the checkpoint and worker. The Qwen4 MLX worker
recognizes Qwen function tags and JSON calls wrapped in `<tool_call>` tags.
It emits each call once it is complete. Use `parallel_tool_calls: false` for a
single call or `tool_choice: "none"` for a text reply. A required or named call
raises an error if this worker cannot produce it. Ordinary GGUF and MLX models
use their native server's tool support. Recurrent GGUF and the custom Coconut
checkpoint worker do not support tools.

### Qwen4 reasoning

In **Chat → Parameters** or **Local server**, find **Prompt & Reasoning**.
LMengine defaults to **Low** for Qwen4. Choose **Off** for direct answers,
or **High** or **Extra high** for more reasoning. This setting is independent
for each model and panel. Low still allows lengthy reasoning.

Clients can send `reasoning_effort` as `off`, `low`, `high` or `xhigh`.
`none` maps to `off`, `minimal` and `medium` map to `low`, and `max` maps to
`xhigh`. The legacy `enable_thinking` switch and `chat_template_kwargs` also work.
If a client omits the effort field when you select Off, set **Off** in Local
server. Explicit request settings take precedence over saved settings.
Omitted sampling settings follow [Qwen4's recommendations](https://huggingface.co/Qwen/Qwen4-35B-A3B).
Both `max_completion_tokens` and `max_tokens` cover reasoning, calls and the answer.

### Sharing one model across chats and applications

Choose the same model ID in Chat and **Local server**. If Chat already has it
loaded, select **Use loaded model** to make it available over the API. If the
API loaded it first, send a message in Chat to use the resident weights.
Simultaneous loads also share one startup. Each request has its own messages,
generation state and KV context. API clients send their history with each turn.
Different conversations can use different sampling settings and token limits.

Use **Cancel** beside the Chat progress bar or in **Local server** to stop
loading for that session. Other sessions can finish loading the same weights.
**Cancel loading** in Parameters stops the reload and keeps the saved settings.

Use matching load settings, including hardware placement and optimization.
A fixed-size worker can serve a smaller context. For a larger one, release it
in the other panel before reloading. MLX grows KV memory on demand up to each
session's limit. Different model IDs, including feature variants, load separately.

LMengine admits up to two concurrent sessions on one MLX model. The Qwen4
worker interleaves decoding steps. Other MLX models use their backend's
batching support and may run sequentially. Native GGUF can batch two requests
when their combined input and output limits fit in the worker's context.
For example, two requests limited to 1,536 input and 512 output tokens each
fit a 4,096-token context. Set positive `max_input_tokens` and `max_tokens`
to enable this. Unbounded GGUF requests and backends with a single generation
slot run sequentially using the resident weights.

### Running two models

In **Local server**, select another installed model and press **Load second
model**. Both stay available on the same port. Send the exact `model` ID from
`/v1/models` with each request. Omitting it works only when one model is ready.
Select a worker to see its settings and memory use. **Unload** cancels that
model's API work. **Stop server** releases all API sessions and closes the port.

In web chat, start a reply, open **New conversation**, choose another model
and send a message. Both replies can stream at once. The stop button affects
the current conversation. Chat releases its temporary second session when that
reply finishes.

LMengine switches to **Multi-model** automatically when two distinct models
are active and returns to single-model scheduling when one remains. The
[vLLM-inspired scheduler](https://github.com/vllm-project/vllm/tree/main/vllm/v1/core/sched)
uses the installed backends without requiring vLLM. It runs up to two workers
at a time across chat and the API. Requests wait in arrival order for their
worker while other models can make progress. Up to 16 requests can wait.
A full queue returns HTTP 429 and a five-minute queue timeout returns HTTP 503.

### Request log

Scroll to the bottom of **Local server** for live Chat and API requests and
the last 100 completions. Each entry shows the selected and actual model,
status, local receipt time, first output and end time. Streaming starts with
the first content, reasoning or tool delta. For JSON replies, the terminal
labels estimates and shows response receipt when first-token timing is unavailable.

**Raw** lets you inspect request JSON and response JSON or streamed events.
Raw data stays in memory for active requests and the last 24 completions,
up to 256 KiB per request and per response. It expires on restart.
The workspace appends UTC timing and model metadata to `log.txt` in the
project root, or in the selected models directory when using a custom root.
It omits message bodies and trims the oldest entries at 5 MiB.

## LittleBit and native tools

**LittleBit** detects existing factors and skips repeated conversion. On ordinary
weights, the offline worker initializes two low-rank binary terms per selected
projection. The second fits the residual. No fine-tuning occurs.

The slider sets the share of eligible weights to process, counted in whole
projection banks, projections or layers. RAM savings depend on their shapes
and original precision. The preview estimates the change in weight memory for
overlays and shows the additional disk space for a new file. Higher coverage
can take considerably longer and reduce answer quality.

- On MLX Qwen4, **0%** keeps the existing shared-expert-only default. Increasing
  coverage adds routed expert banks, starting near the middle of the decoder.
  **100%** includes all supported routed banks. Attention, routers and embeddings
  keep their original weights. A 25% variant is named `Orchid-littlebit-25pct`.
- Other supported MLX and Transformers overlays default to all eligible
  projections. Lower the slider to pack fewer projections.
- A compatible single GGUF or dense Llama, Qwen2 or Qwen3 safetensors checkpoint
  produces a separate GGUF under `LittleBit/`. **Auto** packs the middle eighth
  of feed-forward up projections on models with eight or more layers and all
  supported projections on smaller models. A custom percentage packs supported
  attention and feed-forward projections in that share of the middle layers.
- The primary library stores recipes and packed overlays in `.lmengine-variants/`.
  Loop and Coconut share weights. The app checks source identity on each scan
  and hides dependent recipes if their source disappears or changes.

The worker shows conversion progress. Keep room for staging and the output.
**Cancel** stops an unfinished conversion. The app leaves source files intact.

### Retrain a variant

Select an existing LittleBit, Loop or Coconut variant and choose **Retrain**.
Set **Epochs** from 1 to 100. Each epoch runs all [30 local examples](data/qwen4_qat/README.md)
once, with one update per conversation. Start with one epoch. A set this
small can overfit quickly. The progress bar shows the current epoch, the
latest conversation’s loss and the number of completed steps.

Click **Log** beside the progress bar for live worker output, including step
loss, mean loss and elapsed time per epoch. Turn off **Auto-scroll** to read
earlier lines or choose **Copy** to copy the displayed log. Closing the log
leaves training running. The latest 4,096 lines stay in memory until another
model job starts or LMengine restarts.

Training runs offline. Starting a job ejects idle Chat models to free memory.
Finish any active requests and unload pinned Local server models first.
**Cancel** discards the unfinished run. A completed run appears in the model
menu as a separate variant. Select it and choose **Retrain** again to continue
from its learned weights. The name shows the cumulative epoch count.

The worker uses the selected decoder, including its exact LittleBit overlay,
Loop passes and Coconut feedback. It fine-tunes output rows for assistant
tokens and keeps the decoder blocks frozen. Models with tied input and output
weights also use those rows for token lookup. Affine MLX output layers learn
group scales and offsets with fixed packed codes. Updated rows are stored
separately under `.lmengine-variants/` and applied at the original precision.
Qwen4 uses the dataset’s verified tokens and assistant masks. Other supported
models tokenize the conversations locally.

Supported paths include MLX text variants with dense or affine heads,
Transformers variants with standard linear output layers and Ouro.
GGUF and custom Coconut Gemma workers do not support Retrain.

### Command-line export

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

The Python test suite and validation scripts are local to development
checkouts. The following commands require a local `tests/` directory.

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

### Feature inspiration and additional acknowledgments

The following projects informed specific features or supply their implementation.
These credits complement the source and license details in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

| Project or research | Contribution to LMengine |
| --- | --- |
| [LM Studio](https://lmstudio.ai/) | Feature inspiration for browsing local models and exposing a local inference server. |
| [vLLM](https://github.com/vllm-project/vllm/tree/main/vllm/v1/core/sched) | Scheduling design reference for LMengine's request queue and shared model residency. LMengine implements its own scheduler. |
| [Betelgeuse](https://github.com/Betelgeuse-AI/Betelgeuse) | Optimization references for verified n-gram drafting and the optional CUDA BasinKV serving recipe. The separate Apple Rust and Metal implementation adapts these ideas to unified memory. Its behavior and performance depend on the backend and workload. |
| [Coconut](https://arxiv.org/abs/2412.06769) | Research reference for continuous hidden-state feedback. LMengine's Coconut option applies an inference-time adaptation to supported checkpoints. It does not imply that an ordinary checkpoint was trained with Coconut. |
| [MLX-VLM](https://github.com/Neywa-Labs/mlx-vlm) | Native vision model implementations, image processing and the serving stack used for supported MLX image conversations, including Qwen4. |
| [Hugging Face Hub](https://github.com/huggingface/huggingface_hub) | Model discovery, repository metadata and checkpoint downloads. Transformers and model tokenizers provide model-specific chat formatting. |
| [pypdf](https://github.com/py-pdf/pypdf) | Text extraction from PDF attachments. Image attachments are passed to a compatible vision model without OCR. |
| [PyO3](https://github.com/PyO3/pyo3) and [Serde](https://github.com/serde-rs/serde) | Python bindings and structured data handling for the Rust runtime and separate Apple worker. |

Loop also draws on recurrent-depth model designs, including the
[Ouro reference checkpoint](https://huggingface.co/ByteDance/Ouro-1.4B).
The ordinary-model Loop option repeats a supported decoder with separate
per-pass caches. It does not confer the training of a recurrent checkpoint.
The research adapters and their authors are credited individually in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
