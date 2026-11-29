"""CPU/CUDA HGRN2 reference inference for local FLA-format checkpoints.

Equations and checkpoint names follow the MIT-licensed FLA HGRN2 implementation
(`fla/layers/hgrn2.py`, `fla/models/hgrn2/modeling_hgrn2.py`, and
`fla/ops/gla/naive.py`). The per-token reference avoids Triton dependencies.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open


@dataclass(frozen=True)
class HGRN2Config:
    model_type: str
    vocab_size: int
    hidden_size: int
    num_hidden_layers: int
    num_heads: int
    expand_ratio: int
    intermediate_size: int
    use_short_conv: bool
    conv_size: int
    use_lower_bound: bool
    elementwise_affine: bool
    norm_eps: float
    tie_word_embeddings: bool
    hidden_act: str

    @classmethod
    def from_dict(cls, data):
        if data.get("model_type") != "hgrn2":
            raise ValueError("Expected a real HGRN2 checkpoint (model_type='hgrn2')")
        if data.get("attn") is not None or data.get("attnres_block_size") is not None:
            raise ValueError("HGRN2 hybrid attention and AttnRes checkpoints require a different graph")
        hidden = int(data.get("hidden_size", 2048))
        ratio = data.get("expand_ratio", 128)
        heads = data.get("num_heads")
        if ratio is None:
            if heads is None:
                raise ValueError("HGRN2 requires expand_ratio or num_heads")
            if int(heads) <= 0:
                raise ValueError("HGRN2 num_heads must be positive")
            ratio = hidden // int(heads)
        ratio = int(ratio)
        if ratio <= 0:
            raise ValueError("HGRN2 expand_ratio must be positive")
        heads = hidden // ratio
        if not heads or hidden != heads * ratio:
            raise ValueError("HGRN2 hidden_size must be divisible by expand_ratio")
        if int(data.get("num_hidden_layers", 24)) <= 0:
            raise ValueError("HGRN2 num_hidden_layers must be positive")
        hidden_ratio = data.get("hidden_ratio") or 4
        intermediate = data.get("intermediate_size")
        if intermediate is None:
            intermediate = 256 * ((int(hidden * hidden_ratio * 2 / 3) + 255) // 256)
        activation = data.get("hidden_act", "swish")
        if activation != "swish":
            raise ValueError(f"Unsupported HGRN2 hidden_act {activation!r}")
        conv_size = int(data.get("conv_size", 4))
        if conv_size < 1:
            raise ValueError("HGRN2 conv_size must be positive")
        return cls(
            model_type="hgrn2", vocab_size=int(data.get("vocab_size", 32000)),
            hidden_size=hidden, num_hidden_layers=int(data.get("num_hidden_layers", 24)),
            num_heads=heads, expand_ratio=ratio, intermediate_size=int(intermediate),
            use_short_conv=bool(data.get("use_short_conv", False)), conv_size=conv_size,
            use_lower_bound=bool(data.get("use_lower_bound", True)),
            elementwise_affine=bool(data.get("elementwise_affine", True)),
            norm_eps=float(data.get("norm_eps", 1e-6)),
            tie_word_embeddings=bool(data.get("tie_word_embeddings", False)),
            hidden_act=activation,
        )


@dataclass(frozen=True)
class LayerState:
    matrix: torch.Tensor
    convolution: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None


@dataclass(frozen=True)
class HGRN2State:
    layers: tuple[LayerState, ...]
    tokens_seen: int


class _Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.hidden_size
        self.num_heads = config.num_heads
        self.key_dim = config.expand_ratio
        self.value_dim = width // config.num_heads
        self.norm_eps = config.norm_eps
        self.use_short_conv = config.use_short_conv
        self.q_proj = nn.Linear(width, width, bias=False)
        self.f_proj = nn.Linear(width, width, bias=False)
        self.i_proj = nn.Linear(width, width, bias=False)
        if config.use_short_conv:
            self.q_conv1d = nn.Conv1d(width, width, config.conv_size, groups=width, bias=False)
            self.f_conv1d = nn.Conv1d(width, width, config.conv_size, groups=width, bias=False)
            self.i_conv1d = nn.Conv1d(width, width, config.conv_size, groups=width, bias=False)
        # FLA's rms_norm_linear call uses its default eps=1e-5 here.
        self.g_norm = nn.RMSNorm(width, eps=1e-5,
                                 elementwise_affine=config.elementwise_affine)
        self.o_proj = nn.Linear(width, width, bias=False)

    @staticmethod
    def _convolve(value, layer, state):
        width = layer.kernel_size[0]
        if state is None:
            state = value.new_zeros(value.shape[0], value.shape[-1], width)
        state = torch.cat((state[:, :, 1:], value.unsqueeze(-1)), dim=-1)
        output = (state * layer.weight[:, 0, :].unsqueeze(0)).sum(-1)
        if layer.bias is not None:
            output = output + layer.bias
        return output, state

    def step(self, x, state, lower_bound):
        batch = x.shape[0]
        q, f, i = self.q_proj(x), self.f_proj(x), self.i_proj(x)
        conv_state = None
        if self.use_short_conv:
            old = state.convolution if state is not None else (None, None, None)
            q, cq = self._convolve(q, self.q_conv1d, old[0])
            f, cf = self._convolve(f, self.f_conv1d, old[1])
            i, ci = self._convolve(i, self.i_conv1d, old[2])
            conv_state = (cq, cf, ci)
        q = F.silu(q).reshape(batch, self.num_heads, self.key_dim)
        forget = torch.sigmoid(f)
        if lower_bound is not None:
            forget = lower_bound + (1 - lower_bound) * forget
        forget = forget.reshape(batch, self.num_heads, self.key_dim)
        key = 1 - forget
        value = i.reshape(batch, self.num_heads, self.value_dim)
        matrix = (state.matrix if state is not None else
                  x.new_zeros(batch, self.num_heads, self.key_dim, self.value_dim))
        # FLA naive_recurrent_gla: H_t = diag(forget_t) H_(t-1) + k_t v_t^T.
        matrix = matrix.float() * forget.float().unsqueeze(-1)
        matrix = matrix + key.float().unsqueeze(-1) * value.float().unsqueeze(-2)
        output = torch.einsum("bhk,bhkv->bhv", q.float() * self.key_dim**-0.5, matrix)
        output = output.to(x.dtype).reshape(batch, -1)
        output = self.o_proj(self.g_norm(output))
        return output, LayerState(matrix, conv_state)


class _MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attn_norm = nn.RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.attn = _Attention(config)
        self.mlp_norm = nn.RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.mlp = _MLP(config)

    def step(self, x, state, lower_bound):
        attention, new_state = self.attn.step(self.attn_norm(x), state, lower_bound)
        x = x + attention
        return x + self.mlp(self.mlp_norm(x)), new_state


class _Backbone(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embeddings = nn.Embedding(config.vocab_size, config.hidden_size)
        if config.use_lower_bound:
            self.lower_bounds = nn.Parameter(torch.zeros(config.num_hidden_layers, config.hidden_size))
        self.layers = nn.ModuleList([_Block(config) for _ in range(config.num_hidden_layers)])
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.norm_eps)


class HGRN2ForCausalLM(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.model = _Backbone(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embeddings.weight

    def forward(self, input_ids, state=None):
        if input_ids.ndim != 2 or input_ids.shape[1] == 0:
            raise ValueError("input_ids must have shape [batch, nonempty sequence]")
        if state is not None and (len(state.layers) != len(self.model.layers) or
                                  state.layers[0].matrix.shape[0] != input_ids.shape[0]):
            raise ValueError("HGRN2 state does not match model depth or batch size")
        lower_bounds = None
        if self.config.use_lower_bound:
            lower_bounds = self.model.lower_bounds.softmax(0, dtype=torch.float32)
            lower_bounds = lower_bounds.cumsum(0) - lower_bounds[0]
        all_logits = []
        prior = state.layers if state is not None else (None,) * len(self.model.layers)
        for position in range(input_ids.shape[1]):
            hidden = self.model.embeddings(input_ids[:, position])
            updated = []
            for index, block in enumerate(self.model.layers):
                bound = lower_bounds[index] if index > 0 and lower_bounds is not None else None
                hidden, layer_state = block.step(hidden, prior[index], bound)
                updated.append(layer_state)
            prior = tuple(updated)
            all_logits.append(self.lm_head(self.model.norm(hidden)))
        logits = torch.stack(all_logits, dim=1)
        return logits, HGRN2State(prior, (state.tokens_seen if state else 0) + input_ids.shape[1])


def _load_dense_tensors(path):
    index = path / "model.safetensors.index.json"
    if index.is_file():
        with index.open(encoding="utf-8") as stream:
            mapping = json.load(stream)["weight_map"]
        if not mapping or any(Path(name).is_absolute() or ".." in Path(name).parts for name in mapping.values()):
            raise ValueError("Invalid HGRN2 checkpoint shard index")
        files = sorted(set(mapping.values()))
    elif (path / "model.safetensors").is_file():
        mapping = None
        files = ["model.safetensors"]
    elif (path / "pytorch_model.bin").is_file():
        weights = torch.load(path / "pytorch_model.bin", map_location="cpu", weights_only=True)
        if not isinstance(weights, dict):
            raise ValueError("Expected a flat HGRN2 state dict")
        return weights
    else:
        raise FileNotFoundError("No HGRN2 model.safetensors or pytorch_model.bin")
    weights = {}
    for filename in files:
        with safe_open(path / filename, framework="pt", device="cpu") as shard:
            for name in shard.keys():
                if mapping is not None and mapping.get(name) != filename:
                    continue
                if name in weights:
                    raise ValueError(f"Duplicate tensor {name}")
                weights[name] = shard.get_tensor(name)
    if mapping is not None and set(weights) != set(mapping):
        raise ValueError("HGRN2 shard index disagrees with shard contents")
    return weights


def load_model(path, *, device="cpu"):
    """Load an FLA-name HGRN2 dense or LittleBit local checkpoint strictly."""
    from .checkpoint import Checkpoint
    from .research_models import PackedLinear

    path = Path(path).expanduser()
    with (path / "config.json").open(encoding="utf-8") as stream:
        config = HGRN2Config.from_dict(json.load(stream))
    model = HGRN2ForCausalLM(config)
    try:
        checkpoint = Checkpoint(path)
    except ValueError as error:
        if not str(error).startswith("No LittleBit factors in "):
            raise
        checkpoint = None
    if checkpoint is None:
        supplied = _load_dense_tensors(path)
    else:
        supplied = {name: torch.as_tensor(checkpoint.tensor(name).copy())
                    for name in checkpoint.tensor_names}
        modules = dict(model.named_modules())
        for name in checkpoint.projections:
            layer = modules.get(name)
            if not isinstance(layer, nn.Linear):
                raise ValueError(f"HGRN2 has no matching linear projection {name!r}")
            if layer.bias is not None:
                raise ValueError("HGRN2 LittleBit biased projections are unsupported")
            parent_name, _, child = name.rpartition(".")
            setattr(modules[parent_name], child,
                    PackedLinear(checkpoint.factors(name), tuple(layer.weight.shape), device=device))
    expected = set(model.state_dict())
    packed = set()
    if checkpoint is not None:
        packed = {name for name in expected if any(name.startswith(prefix + ".")
                                                   for prefix in checkpoint.projections)}
    allowed_missing = {"lm_head.weight"} if config.tie_word_embeddings else set()
    missing = expected - packed - set(supplied) - allowed_missing
    extra = set(supplied) - expected
    if missing or extra:
        raise ValueError(f"HGRN2 tensor mismatch: missing={sorted(missing)}, extra={sorted(extra)}")
    target = model.state_dict()
    for name, value in supplied.items():
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != tuple(target[name].shape):
            raise ValueError(f"HGRN2 tensor {name!r} has wrong shape")
    model.load_state_dict(supplied, strict=False)
    if config.tie_word_embeddings:
        model.lm_head.weight = model.model.embeddings.weight
    model.to(device).eval()
    return model, config


def forward_tokens(model, input_ids, *, state=None):
    """Return logits for new token IDs and an independent recurrent state."""
    input_ids = input_ids.to(next(model.parameters()).device)
    with torch.inference_mode():
        return model(input_ids, state)
