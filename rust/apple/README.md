# Apple Silicon inference worker

Run `bin/lmengine-apple` from the LMengine repository. The launcher builds a separate Rust extension under `build/apple-rust`. It needs the project's Python virtual environment, the Rust toolchain on PATH or the bundled toolchain under `build/rust-tools`, and Apple Silicon. For MLX, install the versions pinned by `requirements-mlx.txt` and the project's Qwen4 dependencies. For GGUF, build LMengine's Metal backend first.

## Desktop

Select a supported original MLX model in **Chat → Optimize** or **Local server → Server optimization**. For GGUF on Metal, **BasinKV · Apple Q4** uses this launcher and the other choices use the existing GGUF worker. Off keeps the default worker. Turn off SSD offload and clear manual KV settings first.

Use matching profiles and load options in both panels to share the weights. Two MLX requests have separate KV, recurrent, sampling and drafting state. The app logs requests and reports the active profile. For Q4 and Q8 the Rust planner fits the automatic MLX window to the estimated KV budget. An explicit oversized window returns the supported limit. The model's native context and the amount of memory available to all active sessions still apply.

## Standalone use

**Release the same model in the desktop app before launching a separate server** if you want only one copy in memory. Requests sent directly to this server bypass the desktop request log.

Set `MODEL` to a local MLX checkpoint directory containing `config.json`, or the first GGUF file of a complete model. Use the exact path to the checkpoint.

```sh
MODEL=/path/to/local/checkpoint
bin/lmengine-apple --model "$MODEL" --profile basinkv --ctx-size 8192 --print-plan
bin/lmengine-apple --model "$MODEL" --profile basinkv --ctx-size 8192 --alias local
```

Connect a Chat Completions client to `http://127.0.0.1:8083/v1` with model ID `local`. Use `--port` to choose another port. Stop the worker with Ctrl+C.

```sh
curl http://127.0.0.1:8083/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"local","messages":[{"role":"user","content":"What is 6 + 3?"}],"max_tokens":64,"temperature":0,"reasoning_effort":"none"}'
```

| Profile | MLX | GGUF on Metal |
| --- | --- | --- |
| `basinkv` (default) | Q4 affine KV, chunked prefill and packed Metal attention on Qwen4 QSA layers | Memory-mapped weights, Q4_0 KV, Flash Attention, one context, prompt reuse disabled |
| `memory` | Q8 affine KV with the same Qwen4 kernel | Q8_0 KV and Flash Attention |
| `prefill` | RAM and context dependent chunk sizes | Existing Rust batch and microbatch tuning |
| `repeat` | Rust eight-token suffix lookup and two to eight target-verified guesses | Native ngram-mod drafting |
| `off` | Ordinary text decoder and full precision KV | Normal Metal launch options |

## Memory and limits

The [Betelgeuse release recipe](https://github.com/Betelgeuse-AI/Betelgeuse/blob/main/docs/betelgeuse-512k.md) uses separate GPU and host memory on CUDA. This implementation uses Apple's unified memory. Model weights keep their original quantization. KV quantization can change the generated text.

* On Qwen4 MLX, the model's learned indexer chooses complete blocks. A custom Metal kernel reads those rows and the incomplete causal tail directly from packed history. It computes the softmax in float32 with bounded working storage. The history and index still grow with sequence length. Linear attention, PLE and convolution state use the checkpoint's own implementations.
* Other supported MLX decoders use MLX's ordinary quantized attention when their cache supports conversion. The GGUF launcher delegates attention to LMengine's existing Metal llama.cpp binary. The custom QSA kernel applies to MLX only. Neither Apple path launches the external CUDA server or uses NVIDIA NVFP4 transfers.
* `--kv-mib` rejects an estimated packed cache larger than the specified MiB per context. The default is one quarter of detected memory. Estimates assume 16-bit MLX scales and biases. Actual memory also includes weights, active sessions, fixed state, allocation rounding and transient buffers. GGUF hybrid models may have fewer KV layers than their metadata indicates. Start with a small context.
* For an indexed affine Qwen4 MLX MoE checkpoint, add `--expert-mib 1024` with `basinkv` or `memory` to page routed experts. Rust splits this budget across layers, pins the active routes and evicts older experts. The worker loads their packed projections from the original safetensors. Every layer must fit at least one token's experts. A small pool may slow prefill considerably. The budget covers persistent routed projection buffers. File cache, PLE, shared experts, scratch buffers and other weights are additional. Omit the option to keep all routed experts resident.
* The worker serves text with one unpadded sequence per session. Use checkpoints supported by LMengine's MLX text decoder. The launcher does not process desktop variant manifests. The standalone worker has no authentication and binds to loopback.

## Verify

`bin/lmengine-apple test` runs Rust unit tests and GPU comparisons without a model download. The checks cover sparse and causal attention, incomplete blocks, grouped heads, KV pitches, Q4/Q8 precision, expert eviction, draft rejection and prefill chunking. The CUDA profile check exercises launch policy only. This worker has no measured 512K serving guarantee.
