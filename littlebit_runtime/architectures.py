"""Machine-readable coverage of the added architecture implementations."""
import argparse
import json

CATALOG = [
    {"id": kind, "name": name, "runtime": "pytorch-reference", "cpu": True,
     "cuda_implemented": True, "cuda_tested": False, "gguf": False, "mlx": False,
     "validation": "tiny-model-parity", "released_checkpoint_tested": False,
     "checkpoint_format": checkpoint, "limits": limits}
    for kind, name, checkpoint, limits in [
        ("recurrent_gemma", "RecurrentGemma / Griffin", "HF dense or LittleBit", "Transformers implementation"),
        ("zamba2", "Zamba2", "HF dense or LittleBit", "Transformers implementation"),
        ("based", "Based", "local Based GPT config and strict dense state dict", "BaseConv + quadratic Taylor attention + sliding attention, base SwiGLU, pre-norm"),
        ("xlstm", "xLSTM Large", "HF dense or LittleBit", "Transformers implementation"),
        ("retnet", "RetNet", "TorchScale config and dense decoder state dict", "chunkwise_recurrent=false, inference steps retention recurrently"),
        ("hgrn2", "HGRN2", "FLA HF dense or LittleBit", "standard HGRN2, no hybrid attention or AttnRes"),
        ("yoco", "YOCO", "author params.json/checkpoint.pth or local config/state dict", "single device, retention or sliding self decoder"),
        ("stripedhyena", "StripedHyena", "standalone author config and dense state dict", "FFT prefill bridge; Hessian remote checkpoint mapping unverified"),
        ("transformer-xl", "Transformer-XL", "author model.pt serialized model", "explicit --trust-pickle; adaptive head returns log probabilities; tokenizer supplied separately"),
        ("megalodon", "Megalodon", "author ModelConf JSON and consolidated dense state dict", "single device, grouped timestep norm, no distributed shards"),
        ("ttt", "TTT-Linear", "HF-format author TTT checkpoint", "per-token cache updates; no training"),
        ("blt", "Byte Latent Transformer", "HF dense or LittleBit", "exact byte-prefix replay; slower than a patch-cache implementation"),
    ]
]

CATALOG.append({"id": "ouro", "name": "Ouro recurrent-depth transformer", "runtime": "pytorch-reference",
                "cpu": True, "cuda_implemented": True, "cuda_tested": False, "gguf": False, "mlx": False,
                "validation": "author-layer-parity-and-released-1.4B-greedy-cache-parity", "released_checkpoint_tested": True,
                "checkpoint_format": "Ouro HF safetensors or dense state dict",
                "limits": "default RoPE; per-iteration KV caches; all latent iterations computed"})


def main(argv):
    parser = argparse.ArgumentParser(prog="LMengine architectures", description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if args.json:
        print(json.dumps(CATALOG, indent=2))
    else:
        for item in CATALOG:
            print(f"{item['id']:18} CPU reference; CUDA code untested; no GGUF/MLX port")
        print("Coconut: bin/lmengine latent (native CPU/CUDA/Metal) or mlx-latent; trained weights required.")
        print("See docs/architecture-support.md for checkpoint layouts, validation and limits.")
