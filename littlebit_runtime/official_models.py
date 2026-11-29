"""Adapters for locally installed author reference implementations.

These are dense research references, not LittleBit or GGUF model ports.  TTT
uses a local Hugging Face checkpoint directory; Transformer-XL uses the
authors' serialized ``model.pt`` object, which must come from a trusted source
because loading it executes pickle.  Returned Transformer-XL scores are
normalized log probabilities (the adaptive head has no single logit vector).
State objects belong to one sequence and must not be shared between chats.
"""
from __future__ import annotations

import importlib
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

_RESEARCH = Path(__file__).resolve().parent.parent / "research"

# CPU/GPU refers to the reference code actually exercised by these adapters,
# not to hypothetical ports of the underlying operators.
supported_model_types = {
    "ttt": {"native_gpu_required": False, "adapter": True},
    "transformer-xl": {"native_gpu_required": False, "adapter": True, "trusted_pickle_required": True},
    "based": {"native_gpu_required": False, "adapter": True},
    "retnet": {"native_gpu_required": False, "adapter": True},
    "hgrn2": {"native_gpu_required": False, "adapter": True},
    "yoco": {"native_gpu_required": False, "adapter": True},
    "stripedhyena": {"native_gpu_required": False, "adapter": True, "cpu_reference_bridge": True},
    "megalodon": {"native_gpu_required": False, "adapter": True},
}


def _ttt_module():
    source = _RESEARCH / "ttt-lm-pytorch"
    if not (source / "ttt.py").is_file():
        raise RuntimeError(f"TTT reference missing: {source}; clone test-time-training/ttt-lm-pytorch")
    sys.path.insert(0, str(source))
    try:
        module = importlib.import_module("ttt")
    finally:
        sys.path.remove(str(source))
    # Transformers 5 expects a mapping; the 2024 reference declares a list.
    # This is the tied embedding relation declared by the reference model.
    if isinstance(module.TTTForCausalLM._tied_weights_keys, list):
        import transformers
        if int(transformers.__version__.split(".")[0]) >= 5:
            module.TTTForCausalLM._tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    return module


def _retnet_classes():
    source = _RESEARCH / "torchscale"
    if not (source / "torchscale" / "architecture" / "retnet.py").is_file():
        raise RuntimeError(f"TorchScale reference missing: {source}; clone microsoft/torchscale")
    sys.path.insert(0, str(source))
    try:
        try:
            module = importlib.import_module("torchscale.architecture.retnet")
            config = importlib.import_module("torchscale.architecture.config")
        except ImportError as exc:
            raise RuntimeError("RetNet requires TorchScale dependencies: fairscale==0.4.0, "
                               "timm==0.6.13, einops, and a torchvision matching PyTorch") from exc
        return module.RetNetDecoder, config.RetNetConfig
    finally:
        sys.path.remove(str(source))


def _transformer_xl_module():
    source = _RESEARCH / "transformer-xl" / "pytorch"
    if not (source / "mem_transformer.py").is_file():
        raise RuntimeError(f"Transformer-XL reference missing: {source}; clone kimiyoung/transformer-xl")
    # Upstream computes unused CUDA version constants on import even on CPU.
    # Import its actual code with a temporary version sentinel on CPU-only builds.
    cuda_version = torch.version.cuda
    sys.path[:0] = [str(source), str(source / "utils")]
    try:
        if cuda_version is None:
            torch.version.cuda = "0.0"
        return importlib.import_module("mem_transformer")
    finally:
        torch.version.cuda = cuda_version
        del sys.path[:2]


def load_model(path, device="cpu", *, architecture=None, trust_pickle=False):
    """Load a local TTT directory or trusted Transformer-XL model.pt.

    Returns ``(model, config)``. No network requests or checkpoint downloads
    are performed. Unsupported families are rejected rather than guessed.
    """
    path = Path(path).expanduser().resolve()
    if architecture in {"based", "hgrn2", "yoco", "megalodon"}:
        module = importlib.import_module("littlebit_runtime." + architecture + "_backend")
        return module.load_model(path, device=device)
    if architecture is not None and architecture not in supported_model_types:
        raise ValueError(f"Unknown official architecture: {architecture}")
    if architecture and not supported_model_types[architecture]["adapter"]:
        raise NotImplementedError(f"Official {architecture} checkpoint adapter is not implemented")
    if path.is_dir() and (path / "config.json").is_file():
        config_data = json.loads((path / "config.json").read_text())
        if config_data.get("model_type") == "stripedhyena" and architecture in (None, "stripedhyena"):
            from .stripedhyena_backend import load_model as load_stripedhyena
            return load_stripedhyena(path, device=device)
        if config_data.get("model_type") == "retnet" and architecture in (None, "retnet"):
            decoder_cls, config_cls = _retnet_classes()
            options = dict(config_data)
            options.pop("model_type")
            config = config_cls(**options)
            if config.vocab_size <= 0 or config.chunkwise_recurrent:
                raise ValueError("RetNet requires vocab_size > 0 and chunkwise_recurrent=false")
            embedding = torch.nn.Embedding(config.vocab_size, config.decoder_embed_dim)
            model = decoder_cls(config, embed_tokens=embedding)
            weights = torch.load(path / "pytorch_model.bin", map_location="cpu", weights_only=True)
            if isinstance(weights, dict) and "model" in weights:
                weights = weights["model"]
            if any(k.startswith("decoder.") for k in weights):
                weights = {k[len("decoder."):]: v for k, v in weights.items() if k.startswith("decoder.")}
            model.load_state_dict(weights, strict=True)
            model.to(device).eval()
            return model, config
        if architecture not in (None, "ttt") or config_data.get("model_type") != "ttt":
            raise ValueError(f"Unsupported official model_type: {config_data.get('model_type')!r}")
        module = _ttt_module()
        model = module.TTTForCausalLM.from_pretrained(str(path), local_files_only=True)
        model.to(device).eval()
        return model, model.config
    if path.is_file() and path.name.endswith((".pt", ".pth")):
        if architecture != "transformer-xl" or not trust_pickle:
            raise ValueError("Transformer-XL pickle loading requires architecture='transformer-xl' and trust_pickle=True")
        module = _transformer_xl_module()
        model = torch.load(path, map_location=device, weights_only=False)
        if not isinstance(model, module.MemTransformerLM):
            raise ValueError("Expected the official Transformer-XL serialized MemTransformerLM object")
        model.backward_compatible()
        if not model.mem_len or model.mem_len < 1 or model.ext_len != 0:
            raise ValueError("Transformer-XL requires mem_len > 0 and ext_len = 0 for incremental decoding")
        # Older reference versions use byte masks; modern PyTorch requires bool.
        for layer in model.layers:
            layer.register_forward_pre_hook(_bool_attention_mask, with_kwargs=True)
        model.to(device).eval()
        return model, {"model_type": "transformer-xl", "vocab_size": model.n_token,
                       "mem_len": model.mem_len}
    raise ValueError("Expected a local TTT checkpoint directory or trusted Transformer-XL model.pt")


def _bool_attention_mask(_module, args, kwargs):
    mask = kwargs.get("dec_attn_mask")
    if mask is not None:
        kwargs["dec_attn_mask"] = mask.bool()
    return args, kwargs


def _adaptive_log_probs(crit, hidden):
    """Expand the reference adaptive-softmax hierarchy into full log-probs."""
    shape = hidden.shape[:-1]
    hidden = hidden.reshape(-1, hidden.shape[-1])
    if not crit.n_clusters:
        return F.log_softmax(crit._compute_logit(hidden, crit.out_layers[0].weight,
            crit.out_layers[0].bias, crit.out_projs[0]), dim=-1).reshape(*shape, -1)
    weights, biases = [], []
    for i in range(len(crit.cutoffs)):
        if crit.div_val == 1:
            lo, hi = crit.cutoff_ends[i:i + 2]
            weight, bias = crit.out_layers[0].weight[lo:hi], crit.out_layers[0].bias[lo:hi]
        else:
            weight, bias = crit.out_layers[i].weight, crit.out_layers[i].bias
        if i == 0:
            weight = torch.cat((weight, crit.cluster_weight), dim=0)
            bias = torch.cat((bias, crit.cluster_bias), dim=0)
        weights.append(weight)
        biases.append(bias)
    head = F.log_softmax(crit._compute_logit(hidden, weights[0], biases[0], crit.out_projs[0]), dim=-1)
    parts = [head[:, :crit.shortlist_size]]
    for i in range(1, len(crit.cutoffs)):
        tail = F.log_softmax(crit._compute_logit(hidden, weights[i], biases[i], crit.out_projs[i]), dim=-1)
        parts.append(head[:, -i:-i + 1 if i > 1 else None] + tail)
    return torch.cat(parts, dim=-1).reshape(*shape, -1)


def based_taylor_attention(q, k, v, state=None, eps=1e-12):
    """Pure PyTorch Based operator, not a complete Based model adapter.

    Inputs are [batch, heads, sequence, channels]. State is a pair of the
    accumulated feature/value outer products and key features. Equations match
    TaylorExp and the quadratic attention in the pinned Based reference.
    """
    if q.ndim != 4 or q.shape != k.shape or v.ndim != 4 or v.shape[:3] != q.shape[:3] or not q.shape[2]:
        raise ValueError("Expected q, k, v with compatible [batch, heads, nonempty sequence, channels] shapes")
    d = q.shape[-1]
    def features(x):
        return torch.cat((torch.ones_like(x[..., :1]), x / math.sqrt(math.sqrt(d)),
                          (x.unsqueeze(-1) * x.unsqueeze(-2)).flatten(-2) / math.sqrt(2 * d)), dim=-1)
    q, k = features(q), features(k)
    if state is None:
        kv = q.new_zeros((*q.shape[:2], q.shape[-1], v.shape[-1]))
        keys = q.new_zeros((*q.shape[:2], q.shape[-1]))
    else:
        kv, keys = state
    outputs = []
    for i in range(q.shape[2]):
        kt, qt, vt = k[:, :, i], q[:, :, i], v[:, :, i]
        kv = kv + kt.unsqueeze(-1) * vt.unsqueeze(-2)
        keys = keys + kt
        outputs.append((torch.einsum('bhf,bhfv->bhv', qt, kv) /
                       (torch.einsum('bhf,bhf->bh', qt, keys) + eps).unsqueeze(-1)))
    return torch.stack(outputs, dim=2), (kv, keys)


def forward_tokens(model, input_ids, state=None):
    """Return scores ``[batch, sequence, vocabulary]`` and per-sequence state.

    TTT's cache mutates in place. Tokens are stepped individually to preserve
    mini-batch boundaries and the reference's convolution-cache behavior.
    """
    if input_ids.ndim != 2 or input_ids.shape[1] == 0:
        raise ValueError("input_ids must have shape [batch, nonempty sequence]")
    device = next(model.parameters()).device
    input_ids = input_ids.to(device=device, dtype=torch.long)
    with torch.no_grad():
        if model.__class__.__name__ == "StripedHyena":
            from .stripedhyena_backend import forward_tokens as forward_stripedhyena
            return forward_stripedhyena(model, input_ids, state)
        if model.__class__.__name__ == "TTTForCausalLM":
            outputs = []
            for token in input_ids.split(1, dim=1):
                result = model(input_ids=token, cache_params=state, use_cache=True, return_dict=True)
                state = result.cache_params
                outputs.append(result.logits)
            return torch.cat(outputs, dim=1), state
        if model.__class__.__name__ == "RetNetDecoder":
            if state is None:
                state = {"offset": 0, "incremental": {}}
            outputs = []
            for token in input_ids.split(1, dim=1):
                # TorchScale uses input length as the absolute rotary position,
                # while incremental embedding consumes only the final token.
                prefix = token.new_zeros((token.size(0), state["offset"] + 1))
                prefix[:, -1:] = token
                logits, _ = model(prefix, incremental_state=state["incremental"])
                state["offset"] += 1
                outputs.append(logits)
            return torch.cat(outputs, dim=1), state
        if model.__class__.__name__ == "MemTransformerLM":
            mems = model.init_mems() if state is None else state
            hidden, new_mems = model._forward(input_ids.transpose(0, 1), mems=mems)
            return _adaptive_log_probs(model.crit, hidden).transpose(0, 1), new_mems
    raise TypeError(f"Unsupported model class: {type(model).__name__}")
