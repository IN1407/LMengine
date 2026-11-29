"""PyTorch reference inference for LittleBit checkpoints of research LMs.

This backend uses the actual Transformers model graph for each architecture.
LittleBit projections retain packed signs and expand only during a matmul. It is
intended for correctness experiments, not production throughput.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path


SUPPORTED_MODEL_TYPES = frozenset({"recurrent_gemma", "zamba2", "xlstm", "blt"})


def _torch():
    try:
        import torch
    except ImportError as error:
        raise ImportError("Research model inference requires PyTorch") from error
    return torch


def _model_class(model_type):
    if model_type not in SUPPORTED_MODEL_TYPES:
        raise ValueError(
            f"No PyTorch reference backend for {model_type!r}. "
            f"Supported model types: {', '.join(sorted(SUPPORTED_MODEL_TYPES))}"
        )
    try:
        from transformers import CONFIG_MAPPING, MODEL_FOR_CAUSAL_LM_MAPPING

        config_class = CONFIG_MAPPING[model_type]
        return config_class, MODEL_FOR_CAUSAL_LM_MAPPING[config_class]
    except (ImportError, KeyError) as error:
        raise RuntimeError(
            f"Installed Transformers has no native CausalLM implementation for {model_type!r}"
        ) from error


class PackedLinear(_torch().nn.Module):
    """Exact LittleBit projection using packed sign buffers and scale vectors."""

    def __init__(self, factors, expected_shape, *, bias=None, device="cpu"):
        torch = _torch()
        super().__init__()
        if not factors:
            raise ValueError("LittleBit projection has no factors")
        self.in_features = expected_shape[1]
        self.out_features = expected_shape[0]
        self.term_count = len(factors)
        for index, factor in enumerate(factors):
            shape = (factor.u1.size, factor.v2.size)
            if shape != tuple(expected_shape):
                raise ValueError(f"Projection shape {shape} differs from model shape {tuple(expected_shape)}")
            for label, array in (("u", factor.u), ("v", factor.v)):
                # Keep binary matrices packed in the persistent module state.
                self.register_buffer(f"{label}_{index}", torch.tensor(array.astype("int32"), device=device))
            for label, array in (("u1", factor.u1), ("u2", factor.u2),
                                 ("v1", factor.v1), ("v2", factor.v2)):
                self.register_buffer(f"{label}_{index}", torch.tensor(array, device=device))
        if bias is None:
            self.register_parameter("bias", None)
        else:
            self.bias = torch.nn.Parameter(bias.detach().to(device), requires_grad=False)

    @staticmethod
    def _signs(words, columns, dtype):
        torch = _torch()
        bit_index = torch.arange(columns, device=words.device)
        bits = (words[:, bit_index // 32] >> (bit_index % 32)) & 1
        return (1 - 2 * bits).to(dtype)

    def forward(self, x):
        import torch.nn.functional as functional

        total = None
        for index in range(self.term_count):
            u = self._signs(getattr(self, f"u_{index}"), getattr(self, f"u2_{index}").numel(), x.dtype)
            v = self._signs(getattr(self, f"v_{index}"), self.in_features, x.dtype)
            v2 = getattr(self, f"v2_{index}").to(x.dtype)
            rank = (getattr(self, f"u2_{index}") * getattr(self, f"v1_{index}")).to(x.dtype)
            u1 = getattr(self, f"u1_{index}").to(x.dtype)
            term = functional.linear(functional.linear(x * v2, v) * rank, u) * u1
            total = term if total is None else total + term
        return total if self.bias is None else total + self.bias


def load_model(path, *, device="cpu"):
    """Load a local LittleBit HF checkpoint; return ``(model, config)``.

    Every checkpoint tensor must match a real model parameter or buffer. This
    rejects silent architecture aliases and partial/random model loading.
    """
    import torch
    from .checkpoint import Checkpoint

    path = Path(path).expanduser()
    with (path / "config.json").open(encoding="utf-8") as stream:
        raw_config = json.load(stream)
    model_type = raw_config.get("model_type")
    config_class, model_class = _model_class(model_type)
    config = config_class.from_dict(raw_config)
    try:
        checkpoint = Checkpoint(path)
    except ValueError as error:
        if not str(error).startswith("No LittleBit factors in "):
            raise
        # Released checkpoints are usually ordinary dense Hugging Face models.
        model, info = model_class.from_pretrained(
            path, local_files_only=True, dtype=torch.float32,
            output_loading_info=True,
        )
        missing = set(info.get("missing_keys", ()))
        unexpected = set(info.get("unexpected_keys", ()))
        if missing or unexpected:
            raise ValueError(
                f"Dense checkpoint tensor mismatch: missing={sorted(missing)}, "
                f"extra={sorted(unexpected)}"
            )
        model.to(device).eval()
        return model, model.config
    # Meta construction avoids temporarily allocating large dense projections.
    with torch.device("meta"):
        model = model_class(config)
    if model_type == "recurrent_gemma":
        # These derived, non-persistent buffers are absent from checkpoints.
        model.model.normalizer = torch.nn.Buffer(
            torch.tensor(config.hidden_size**0.5, dtype=torch.bfloat16, device=device),
            persistent=False,
        )
    for module in model.modules():
        if type(module).__name__ in {"RecurrentGemmaRotaryEmbedding", "BltRotaryEmbedding", "Zamba2RotaryEmbedding"}:
            if module.rope_type == "default":
                inv_freq, _ = module.compute_default_rope_parameters(module.config)
            else:
                from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
                inv_freq, _ = ROPE_INIT_FUNCTIONS[module.rope_type](module.config)
            module.inv_freq = torch.nn.Buffer(inv_freq.to(device), persistent=False)
            module.original_inv_freq = torch.nn.Buffer(inv_freq.clone().to(device), persistent=False)
    modules = dict(model.named_modules())
    for name in checkpoint.projections:
        layer = modules.get(name)
        if not isinstance(layer, torch.nn.Linear):
            raise ValueError(f"{model_type!r} has no matching linear layer for {name!r}")
        parent_name, _, child_name = name.rpartition(".")
        parent = modules[parent_name] if parent_name else model
        bias = None
        if layer.bias is not None:
            bias_name = name + ".bias"
            if bias_name not in checkpoint.tensor_names:
                raise ValueError(f"Missing bias {bias_name!r}")
            bias = torch.as_tensor(checkpoint.tensor(bias_name).copy())
        setattr(parent, child_name, PackedLinear(
            checkpoint.factors(name), tuple(layer.weight.shape), bias=bias, device=device
        ))

    expected = set(model.state_dict())
    packed_keys = {name for name in expected if any(
        name.startswith(prefix + ".") for prefix in checkpoint.projections
    )}
    dense_expected = expected - packed_keys
    supplied = set(checkpoint.tensor_names) - {
        name + ".bias" for name in checkpoint.projections
    }
    missing = dense_expected - supplied
    extra = supplied - dense_expected
    # HF sometimes omits a separate copy of the tied LM head.
    tied_head = "lm_head.weight" if getattr(config, "tie_word_embeddings", False) else None
    if tied_head in missing:
        missing.remove(tied_head)
    if missing or extra:
        raise ValueError(f"Checkpoint tensor mismatch: missing={sorted(missing)}, extra={sorted(extra)}")

    model_state = model.state_dict()
    dense = {}
    for name in supplied:
        expected_tensor = model_state[name]
        value = torch.as_tensor(checkpoint.tensor(name).copy())
        if tuple(value.shape) != tuple(expected_tensor.shape):
            raise ValueError(f"{name}: checkpoint shape {tuple(value.shape)} differs from model {tuple(expected_tensor.shape)}")
        dense[name] = value.to(device=device, dtype=expected_tensor.dtype)
    model.load_state_dict(dense, strict=False, assign=True)
    if tied_head:
        model.tie_weights()
    unresolved = [name for name, tensor in model.state_dict().items() if tensor.device.type == "meta"]
    unresolved.extend(name for name, tensor in model.named_buffers() if tensor.device.type == "meta")
    if unresolved:
        raise ValueError(f"Model parameters remain uninitialized: {unresolved}")
    model.eval()
    return model, config


@dataclass
class ReferenceState:
    """One sequence's cache, or the full byte history for BLT replay."""

    model_type: str
    cache: object = None
    input_ids: object = None


def forward_tokens(model, input_ids, *, state=None):
    """Run tokenized prefill/decode and return ``(new_logits, new_state)``.

    The state belongs to one sequence. BLT replays the byte prefix because its
    patch boundaries can change when a patch is still open.
    """
    import torch
    from transformers.cache_utils import DynamicCache

    if input_ids.ndim != 2 or input_ids.shape[1] == 0:
        raise ValueError("input_ids must have shape [batch, nonempty sequence]")
    input_ids = input_ids.to(next(model.parameters()).device)
    model_type = model.config.model_type
    _model_class(model_type)
    if state is not None and state.model_type != model_type:
        raise ValueError("State belongs to a different architecture")
    if model_type == "blt":
        history = input_ids if state is None else torch.cat((state.input_ids, input_ids), dim=1)
        with torch.inference_mode():
            output = model(input_ids=history, use_cache=False, logits_to_keep=0)
        return output.logits[:, -input_ids.shape[1]:], ReferenceState(model_type, input_ids=history)

    arguments = {"input_ids": input_ids, "use_cache": True}
    if model_type == "recurrent_gemma":
        arguments["past_key_values"] = state.cache if state else DynamicCache(config=model.config)
    elif model_type == "zamba2":
        if state is not None:
            arguments["past_key_values"] = state.cache
        arguments["logits_to_keep"] = 0
    elif model_type == "xlstm" and state is not None:
        arguments["cache_params"] = state.cache
    with torch.inference_mode():
        output = model(**arguments)
    cache = arguments["past_key_values"] if model_type == "recurrent_gemma" else (
        output.cache_params if model_type == "xlstm" else output.past_key_values
    )
    return output.logits, ReferenceState(model_type, cache=cache)


def generate_tokens(model, input_ids, max_new_tokens, *, state=None):
    """Greedy continuation from token IDs, returning generated IDs and cache."""
    import torch

    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be nonnegative")
    if max_new_tokens == 0:
        return input_ids.new_empty((input_ids.shape[0], 0)), state
    logits, state = forward_tokens(model, input_ids, state=state)
    generated = []
    for step in range(max_new_tokens):
        token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
        generated.append(token)
        logits, state = forward_tokens(model, token, state=state)
    return torch.cat(generated, dim=1), state
