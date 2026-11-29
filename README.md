# LMengine

A local inference runtime built from a modified llama.cpp checkout, with a second packed-weight inference path through MLX on Apple Silicon.

The dark blue web app limits replies to 512 generated tokens and provides streaming chat, saved conversations, rename/delete controls, per-conversation model selection, and sidebar token, generation-speed, weight-buffer and process-RAM readings. Switching models sends the conversation text to the destination model using its tokenizer and template. Conversations and drafts are saved in this browser's local storage.

Twelve additional research architectures have CPU/CUDA PyTorch reference implementations. Coconut-style hidden-vector feedback runs through native GGML or MLX. See [architecture support and validation limits](docs/architecture-support.md). These reference paths are separate from native GGUF model ports.

The sidebar also has an [InferSSD offload mode](docs/ssd-offload.md) for supported routed-expert MoE GGUFs, with an optional RAM budget. Dense LittleBit and MLX models use their original runtimes and cannot enable that mode.

## Run the app here

The dependencies, CPU/Metal binaries and example model files are already present in this workspace.

```sh
./bin/lmengine web --port 8080
```

Open [the local chat app](http://127.0.0.1:8080). The server binds to loopback. It discovers GGUF models beneath `models/`, LittleBit and ordinary MLX checkpoints on supported Macs, and the supported research checkpoints. Downloads made in the app refresh the model selector automatically. For files copied into `models/` manually, restart the web command to refresh discovery. The selected model loads when its next reply starts. The app keeps one inference worker resident and unloads it when switching models.

The sidebar reports the selected model's most recent prompt and generated-token counts. Native streaming replies also update these counts while decoding. Generation speed comes from the native server's decode timings, or from MLX's reported output-token count divided by elapsed generation time. Model weights are the runtime's allocated weight buffers. Process memory is the inference worker's resident RAM and includes additional runtime allocations. GPU VRAM on NVIDIA systems is accounted for in the weight buffers and can differ from process RAM. Values with no measurement appear as a dash.

The UI supports text conversations. The full native server and its original UI remain accessible through `serve` for the other server capabilities.

## Local server for other apps

The sidebar also has a **Local server** panel for connecting other apps to LMengine. Choose a port (default `1234`), press **Start server**, select an installed model, and press **Load model**. Copy the base URL, normally `http://127.0.0.1:1234/v1`, into an OpenAI-compatible chat client. **No API key is required.** If a client insists on a key field, any placeholder such as `local` works; LMengine does not validate it or contact OpenAI.

The listener supports `GET /v1/models` and text `POST /v1/chat/completions`, with streaming and ordinary JSON replies. Use the loaded model ID shown in the panel or returned by `/v1/models`. Until a model is ready, the list is empty and chat requests return 503. A request cannot silently load a different model. This interface does not implement Responses, embeddings, image input, or tool calling.

**Unload model** releases the API model's memory without stopping the listener; **Stop server** unloads the model and closes its port. Stop/unload also interrupt a pending load or generation. The API has a separate inference worker from the chat UI, so chat model switching does not evict the API model, and keeping both loaded uses additional RAM. The panel reports the API worker's weight and resident memory, and supports InferSSD settings for eligible models. The server binds only to `127.0.0.1`, remains active when the panel closes, and starts disabled each time LMengine restarts. A port conflict is shown in the panel so another local app can keep its listener.

```sh
curl http://127.0.0.1:1234/v1/models
curl http://127.0.0.1:1234/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"gguf/SmolLM2-135M-Instruct.gguf","messages":[{"role":"user","content":"Hello"}],"max_tokens":32}'
```

## Find and download models

Choose **Discover models** in the sidebar. Search Hugging Face by model name, organization, `owner/repository`, or a repository URL. GGUF and MLX filters narrow the search; All formats also includes safetensors checkpoints.

Open a repository to see its quantizations, filenames, and download sizes. Download one variant directly, or check several and choose **Download selected**. Split GGUF files download as one complete shard set. Safetensors variants include their configuration and tokenizer files without mixing alternative weight files. Incomplete shard sets are disabled.

The Downloads panel shows progress, transfer speed, Cancel, and Retry. Downloads continue when the dialog closes. Retry reuses validated partial files from the pinned repository revision, including after a server restart. Job history lasts for the current server session. Files are installed under `models/hf/`; unfinished downloads stay hidden in `models/.hf-downloads/` and never enter the model selector. Completed variants are marked Installed, and compatible GGUF, MLX, LittleBit, and supported reference checkpoints become selectable automatically. Downloading another architecture's safetensors does not add runtime support for it.

Gated or private models use an existing local Hugging Face login (`.venv/bin/hf auth login`); access must already have been granted on Hugging Face. The downloader pins revisions, checks available disk space and file checksums, and downloads data files without running repository Python code.

## Reproduce the build

The bootstrap fetches the exact source revisions and applies the three local patches. Existing source changes are preserved. A different checked-out revision or a conflicting patch produces an error that identifies the mismatch.

```sh
uv venv --python 3.13 .venv
./bin/lmengine setup
uv pip install --python .venv/bin/python -r requirements.txt cmake ninja

# Apple GPU through ggml Metal
./bin/lmengine build --backend metal

# NVIDIA GPU, on a machine with the CUDA toolkit and a supported compiler
./bin/lmengine build --backend cuda

# CPU
./bin/lmengine build --backend cpu

# MLX on Apple Silicon
uv pip install --python .venv/bin/python -r requirements-mlx.txt
```

The shell launcher targets macOS and Linux. CMake writes the full upstream tool suite and shared libraries into `build/<backend>/bin`. Extra CMake arguments follow `--`.

`bin/lmengine` is the branded launcher. `bin/littlebit` remains available for existing scripts. Model formats, internal module names and the browser chat-history storage key remain unchanged.

```sh
./bin/lmengine build --backend cuda -- -DCMAKE_CUDA_ARCHITECTURES=89
```

HTTPS model downloads in the native tools require OpenSSL development headers and libraries at build time. This workspace's CPU and Metal builds link the locally installed OpenSSL 3.5.9 static libraries. To reproduce with that existing local dependency, pass its location.

```sh
./bin/lmengine build --backend metal -- \
  -DOPENSSL_ROOT_DIR="$PWD/build/deps/openssl@3/3.5.9" \
  -DOPENSSL_USE_STATIC_LIBS=TRUE
```

## Convert and run LittleBit

Export a local LittleBit or LittleBit-2 checkpoint to GGUF. The default retains packed binary factors. Ordinary matrices, such as embeddings and the output head, use the requested precision.

To fetch the tested community checkpoint into a fresh workspace, download its model and tokenizer files from the pinned revision. This download is about 3 GB.

```sh
.venv/bin/hf download LittleBitLLM/littlebit-qwen3-8b-0.55bpw \
  model.safetensors config.json littlebit_config.json generation_config.json \
  tokenizer.json tokenizer_config.json merges.txt vocab.json added_tokens.json \
  special_tokens_map.json README.md \
  --revision 6b2c47aa9707e624e2e737d16d64a66be8090ae9 \
  --local-dir models/qwen3-littlebit
```

```sh
./bin/lmengine convert models/qwen3-littlebit \
  --outtype f16 -o models/qwen3-littlebit.gguf

./bin/lmengine completion --backend metal \
  -m models/qwen3-littlebit.gguf \
  --no-conversation -p 'The capital of France is' -n 32 --temp 0

./bin/lmengine run --backend metal -m models/qwen3-littlebit.gguf

./bin/lmengine serve --backend metal \
  -m models/qwen3-littlebit.gguf --host 127.0.0.1 --port 8081

./bin/lmengine mlx-generate --model models/qwen3-littlebit \
  --prompt 'The capital of France is' --max-tokens 32 --temp 0 --ignore-chat-template

./bin/lmengine mlx-server --model models/qwen3-littlebit \
  --host 127.0.0.1 --port 8082
```

On NVIDIA hardware use `--backend cuda` with the same GGUF and native arguments. Generation requires a trained checkpoint. The clone includes Samsung's training implementation for preparing additional checkpoints.

Checkpoint reading supports single and indexed safetensors, Hugging Face PyTorch weight files, the upstream `model_state.pt` fallback, main and residual branches, BF16 scales, and legacy floating latent weights. Shapes are inferred and checked against stored scales and metadata.

A dense GGUF export reconstructs each projection for compatibility with ordinary llama.cpp weight transformations and quantizers. Dense export increases memory and disk requirements. Use `--use-temp-file` to spool converted tensor data to disk.

```sh
./bin/lmengine convert /path/to/checkpoint --format dense \
  --outtype f16 --use-temp-file -o /path/to/model-dense.gguf
```

## Native tools and coverage

This project compiles the cloned llama.cpp code and reuses its CLI, C API, OpenAI-compatible server, web UI, sampling, grammars/JSON constraints, chat templates, KV caches, prompt caches, batching, benchmarking, tokenization, perplexity, GGUF splitting, LoRA application and other built tools. Ordinary supported GGUF files continue through the normal graph path.

```sh
./bin/lmengine bench --backend metal -m models/qwen3-littlebit.gguf -p 32 -n 32 -r 3
./bin/lmengine tokenize --help
./bin/lmengine perplexity --help
./bin/lmengine tool gguf-split --help
./bin/lmengine tool quantize --help
./bin/lmengine tool speculative --help
./bin/lmengine tool llama --help
```

The new packed converter targets dense Llama, Qwen2, Qwen3, Gemma2, Gemma3, Phi3/Phi4 and OPT decoder families. It supports the main attention and MLP projections, including separate Phi Q/K/V and fused gate/up projections. Native OPT support includes learned positions, pre/post layer normalization, tied embeddings and optional embedding projections. OPT is also implemented for MLX. Other MLX families reuse MLX-LM's model registry with packed linear replacements.

The native factor path preserves Q1_0 sign matrices and FP32 scales in GGUF. Its graph evaluates `((((x * v2) @ V.T) * (v1 * u2)) @ U.T) * u1`, with an optional second branch. Llama Q/K output rows receive the original converter's RoPE permutation. Activation padding handles ranks and input sizes that do not fill a ggml block. The original dense weight is represented by metadata and consumes no dense weight buffer.

The verified packed paths are Llama, Qwen3 and OPT. Gemma, Phi and Qwen2 conversion paths share the implementation and need model-specific checkpoint validation. CUDA uses ggml's existing Q1_0 CUDA operations and the same factor graph. CUDA compilation and execution require validation on NVIDIA hardware. The current machine has an Apple M3 Pro.

Packed exports support layer and row GPU splitting. Experimental tensor splitting is rejected by the loader. MLX packed projections currently reject MLX-LM LoRA and activation quantization. Native LoRA application to a packed projection is covered by tests. Training, importance-matrix generation, adapter merging and requantization of packed factors need their own compatibility checks. Use a dense export for operations that transform original weight matrices. Full feature parity across every upstream feature, architecture and accelerator has further validation work remaining.

## Verification

```sh
.venv/bin/python -m unittest discover -s tests
uv pip install --python .venv/bin/python -r requirements-dev.txt
.venv/bin/python -m pytest tests -q
LITTLEBIT_TEST_GPU_LAYERS=99 .venv/bin/python -m unittest discover -s tests -p test_native.py
LITTLEBIT_TEST_BUILD=build/cpu .venv/bin/python -m unittest discover -s tests -p test_native.py
```

The native tests compare full logits against Transformers after multi-token prefill and cached decode. They exercise grouped Q/K attention, Llama RoPE layout, Qwen3 head norms, OPT normalization orders and embedding projections, padded main/residual ranks and native LoRA. MLX tests compare packed projections, cached decode and OPT against dense references. CPU Q1_0 dot products quantize activations internally, so packed comparisons allow a small numerical tolerance.

The real [community Qwen3-8B LittleBit-2 checkpoint](https://huggingface.co/LittleBitLLM/littlebit-qwen3-8b-0.55bpw) produced the same six raw greedy tokens on native CPU, native Metal and MLX. The packed GGUF is about 3.07 GB. A short Metal benchmark of 32 generated tokens over three runs averaged about 40.5 tokens/s. These measurements describe this checkpoint and machine. The checkpoint card documents its limited training, and longer chat replies can repeat.

The examples also include [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) as an ordinary GGUF model for testing cross-model conversation switching.

The official [Ouro-1.4B](https://huggingface.co/ByteDance/Ouro-1.4B) checkpoint is installed for recurrent-depth reference inference. Its real CPU greedy generation and cache/replay parity have been checked. It appears as a separate CPU model in the UI; the PyTorch adapter reads its weights directly without executing checkpoint code.

## Analysis and sources

LittleBit supplies quantization-aware training and checkpoint serialization. LittleBit-2 changes factor initialization and preserves the inference representation. llama.cpp supplies the execution graph, devices, memory management, tokenization and serving stack. MLX supplies a separate Apple-GPU array runtime with a custom packed-sign matrix kernel. [LittleBit source](https://github.com/SamsungLabs/LittleBit) · [llama.cpp source](https://github.com/ggml-org/llama.cpp)

The source pins are LittleBit `42d658b0c79f76450b34b6a3547462c7cdc3e1a0` and llama.cpp `184862801a8747ca9fc0a84501419581aa9d37aa`. Changes are preserved in `patches/llama-littlebit.patch`, `patches/server-memory.patch` and `patches/latent.patch`. Reference sources and InferSSD have their own pins. Root ignore rules omit cloned repositories, downloads and build artifacts.

[The architecture research report](docs/architectures.md) examines twelve additional families against upstream registries. Their [reference implementations](docs/architecture-support.md) now have small-model validation. OPT is the additional native GGUF architecture; the twelve research paths and Ouro run through separate PyTorch backends. Coconut vector feedback also runs in native GGML and MLX.

Samsung's LittleBit source is licensed under CC BY-NC 4.0, llama.cpp under MIT, and each checkpoint retains its own license. Their license files remain in the cloned repositories. The downloaded Qwen3 community release declares CC BY-NC 4.0 and SmolLM2 declares Apache 2.0. [LittleBit license](https://github.com/SamsungLabs/LittleBit/blob/main/LICENSE) · [llama.cpp license](https://github.com/ggml-org/llama.cpp/blob/master/LICENSE)
