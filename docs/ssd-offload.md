# InferSSD offload

This project integrates the actual [wici-ai/inferssd](https://github.com/wici-ai/inferssd) source at revision `846ceacd021aef790cdd363727b8c7673007e7b4`, cloned under `InferSSD/`. Its Metal server and profiling probes are built under `build/inferssd/`. This is a separate llama.cpp-derived engine selected by the gateway when SSD offload is enabled. The modified LittleBit engine remains the default.

InferSSD streams routed MoE expert weights from SSD. The pinned profiles cover `deepseek41`, `muse-spark`, `qwen4exp`, and `qwen35moe` GGUF architectures. Dense models, packed LittleBit GGUFs and MLX checkpoints cannot use this mode. The metadata check also requires a valid routed-expert count; a profile name alone is insufficient. The engine performs further full-model, shard and memory checks when loading.

## Use the toggle

Restart the web command after adding a compatible GGUF. Select that model, enable **SSD offload** in the sidebar, optionally enter a **RAM budget** in GiB, and send a message. Settings persist with the conversation. The model reloads on the next reply when its mode/budget changes. With offload disabled it uses the normal native engine.

The toggle is disabled for incompatible models or when the matching InferSSD build is unavailable. Dense models such as SmolLM2 and LittleBit-Qwen3 are ineligible; no models are provided with this repository. Adding the toggle does not make dense weights sparse MoE experts. SSD offload makes larger supported MoE models possible, with lower throughput when expert reads miss the cache. Dense/shared weights, KV state and runtime buffers still need memory. A budget that cannot fit the required resident state is rejected by InferSSD.

The sidebar measures resident RAM across the launcher's descendant processes, including the native inference process. Unknown allocated-weight memory remains a dash; total GGUF file size is not reported as occupied RAM. SSD replies have an SSD label in their message header.

## Build and direct serving

```sh
./bin/lmengine ssd-setup --backend metal
./bin/lmengine ssd-serve /path/to/first-model-shard.gguf \
  --backend metal --budget-gb 20 --context 4096 --port 8084
```

The integration uses the official `inferssd serve --resources ...` launcher and the real macOS/Windows `host.budget_mib` setting. Linux's explicit budgets require InferSSD's cgroup/runtime policy; the adapter rejects a GiB override there instead of silently ignoring it. CUDA builds require an NVIDIA/CUDA environment and are untested here.

## Verification scope

The pinned Metal server/probes build, its model-facts command parses a local GGUF, and synthetic GGUF eligibility, descriptor validation and launcher settings have automated tests. The UI and gateway validate mode/budget changes and reject ineligible models before loading. **A larger-than-RAM MoE model has not been downloaded or generated from here**, so no RAM savings or throughput numbers are claimed for this machine. See the upstream documentation for supported model files and resource requirements.

InferSSD is Apache-2.0; its source and dependencies retain their licenses.
