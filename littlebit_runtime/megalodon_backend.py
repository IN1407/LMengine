"""Single-device Megalodon inference with portable PyTorch state updates.

Adapted from XuezheMax/megalodon (MIT), Copyright (c) 2024 Max Ma.
See docs/reference-sources.json for the source pin and research/megalodon/LICENSE.
The complex EMA and grouped timestep normalization match the author's CPU
equations; model parallel checkpoint shards must first be consolidated.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F


class TimestepNorm(nn.Module):
    def __init__(self, width, groups, eps=1e-5, prior_count=0):
        super().__init__()
        if not groups or width % groups or (groups == width and prior_count <= 1):
            raise ValueError("Invalid Megalodon timestep normalization groups/prior_count")
        self.groups, self.eps = groups, eps
        self.register_buffer("prior_count", torch.tensor(prior_count, dtype=torch.int64))
        if prior_count > 0:
            self.prior_mean = nn.Parameter(torch.zeros(groups))
            self.prior_logv = nn.Parameter(torch.zeros(groups))
        else:
            self.register_buffer("prior_mean", torch.zeros(groups))
            self.register_buffer("prior_logv", torch.zeros(groups))
        self.weight, self.bias = nn.Parameter(torch.zeros(width)), nn.Parameter(torch.zeros(width))

    def step(self, x, state=None):
        grouped = x.float().reshape(x.shape[0], self.groups, -1)
        local_var, local_mean = torch.var_mean(grouped, -1, correction=0)
        if state is None:
            count = self.prior_count.expand(x.shape[0])
            mean = self.prior_mean.expand(x.shape[0], -1)
            var = self.prior_logv.exp().expand(x.shape[0], -1)
        else:
            count, mean, var = state
        updated_count = count + 1
        ratio = updated_count.float().reciprocal()[:, None]
        delta = local_mean - mean
        updated_mean = mean + ratio * delta
        updated_var = (1 - ratio) * var + ratio * local_var + ratio * (1 - ratio) * delta.square()
        value = ((grouped - updated_mean[..., None]) * torch.rsqrt(updated_var[..., None] + self.eps)).reshape_as(x)
        return value.to(x.dtype) * (self.weight + 1) + self.bias, (updated_count, updated_mean, updated_var)


class RMSNorm(nn.Module):
    def __init__(self, width, eps, affine=True):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(width)) if affine else None

    def forward(self, x):
        value = (x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.eps)).to(x.dtype)
        return value if self.weight is None else value * (self.weight + 1)


class LayerNorm(nn.Module):
    def __init__(self, width, eps, affine):
        super().__init__()
        self.width, self.eps = width, eps
        self.weight = nn.Parameter(torch.zeros(width)) if affine else None
        self.bias = nn.Parameter(torch.zeros(width)) if affine else None

    def forward(self, x):
        return F.layer_norm(x, (self.width,), None if self.weight is None else self.weight + 1, self.bias, self.eps)


class ComplexEMA(nn.Module):
    def __init__(self, width, ndim):
        super().__init__()
        self.ndim = ndim
        self.alpha = nn.Parameter(torch.randn(width, ndim, 1) * .2)
        self.delta = nn.Parameter(torch.randn(width, ndim, 1) * .2)
        self.theta = nn.Parameter(torch.randn(width, 1, 1))
        self.gamma = nn.Parameter(torch.randn(width, ndim, 2))
        self.omega = nn.Parameter(torch.randn(width, 1) * .25)

    def coefficients(self):
        theta = self.theta.float().sigmoid() * (2 * math.pi / self.ndim)
        theta = theta * torch.arange(1, self.ndim + 1, device=theta.device)[None, :, None]
        alpha, delta = self.alpha.float().sigmoid(), self.delta.float().sigmoid()
        return alpha[..., 0], torch.polar(1 - alpha * delta, theta)[..., 0], torch.view_as_complex(self.gamma.float()) / math.sqrt(self.ndim)

    def step(self, x, state=None):
        p, q, gamma = self.coefficients()
        if state is None:
            state = torch.zeros((x.shape[0], *q.shape), dtype=q.dtype, device=x.device)
        updated = state * q + x.float()[..., None] * p
        value = (updated * gamma).real.sum(-1) + x.float() * self.omega[:, 0]
        return value.to(x.dtype), updated


class MovingAverageGatedAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        width, zdim, value = cfg.model_dim, cfg.z_dim, cfg.value_dim
        self.heads, self.chunk = cfg.num_heads, cfg.chunk_size
        self.head_dim, self.value_dim = zdim // self.heads, value // self.heads
        self.timenorm = TimestepNorm(width, cfg.norm_num_groups, cfg.norm_eps)
        self.cema = ComplexEMA(width, cfg.cema_ndim)
        self.rmsnorm = RMSNorm(width, cfg.norm_eps, cfg.norm_affine)
        self.znorm = RMSNorm(self.head_dim, cfg.norm_eps, False)
        self.wv, self.wz = nn.Linear(width, value), nn.Linear(width, zdim)
        self.wr, self.wh1 = nn.Linear(width, value), nn.Linear(width, width)
        self.wh2 = nn.Linear(value, width, bias=False)
        self.gamma, self.beta = nn.Parameter(torch.zeros(2, zdim)), nn.Parameter(torch.zeros(2, zdim))

    def step(self, x, freqs, state=None):
        offset, keys, values, norm_state, ema_state = (0, None, None, None, None) if state is None else state
        normalized, norm_state = self.timenorm.step(x, norm_state)
        moving, ema_state = self.cema.step(normalized, ema_state)
        mx = self.rmsnorm(moving)
        z = self.znorm(self.wz(mx).reshape(x.shape[0], self.heads, self.head_dim)).flatten(1)
        q, k = (z[:, None, :] * ((self.gamma + 1) / math.sqrt(self.head_dim)) + self.beta).unbind(1)
        def rotate(tensor):
            value = torch.view_as_complex(tensor.float().reshape(x.shape[0], self.heads, -1, 2))
            return torch.view_as_real(value * torch.polar(torch.ones_like(freqs), offset * freqs)).flatten(-2).to(tensor.dtype)
        q, k = rotate(q), rotate(k)
        v = F.silu(self.wv(normalized)).reshape(x.shape[0], self.heads, self.value_dim)
        keys = k[:, :, None, :] if keys is None else torch.cat((keys, k[:, :, None, :]), 2)
        values = v[:, :, None, :] if values is None else torch.cat((values, v[:, :, None, :]), 2)
        # Both q and k already carry 1/sqrt(head_dim) from learned normalization.
        probs = (q[:, :, None, :] @ keys.transpose(-1, -2)).float().softmax(-1).to(x.dtype)
        attention = (probs @ values).flatten(1)
        out = self.wh1(mx) + self.wh2(attention * F.silu(self.wr(mx))) + x
        offset += 1
        if offset == self.chunk:
            offset, keys, values = 0, None, None
        return out, (offset, keys, values, norm_state, ema_state)


class FeedForward(nn.Module):
    def __init__(self, cfg, index):
        super().__init__()
        self.norm = LayerNorm(cfg.model_dim, cfg.norm_eps, cfg.norm_affine)
        self.fc1 = nn.Linear(cfg.model_dim, cfg.ffn_hidden_dim, bias=False)
        self.fc2 = nn.Linear(cfg.ffn_hidden_dim, cfg.model_dim, bias=False)
        self.fc3 = nn.Linear(cfg.model_dim, cfg.ffn_hidden_dim, bias=False) if cfg.swiglu else None
        self.alpha = nn.Parameter(torch.full((cfg.model_dim,), .1 * .5 ** index)) if cfg.rescale_nffn else None

    def forward(self, x, residual):
        x = self.norm(x)
        value = F.silu(self.fc1(x))
        if self.fc3 is not None:
            value = value * self.fc3(x)
        value = self.fc2(value)
        return residual + (value if self.alpha is None else value * self.alpha)


class Model(nn.Module):
    def __init__(self, options):
        super().__init__()
        defaults = dict(model_type="megalodon", num_layers=8, model_dim=1024, z_dim=256,
                        value_dim=2048, num_heads=1, ffn_hidden_dim=2048, cema_ndim=16,
                        chunk_size=2048, norm_num_groups=32, norm_affine=True, norm_eps=1e-5,
                        rope_base=10000., output_size=-1, swiglu=False, rescale_nffn=False,
                        scale_emb=False, share_emb=False)
        self.config = cfg = SimpleNamespace(**{**defaults, **options})
        if cfg.z_dim % cfg.num_heads or cfg.value_dim % cfg.num_heads or (cfg.z_dim // cfg.num_heads) % 2 or cfg.chunk_size < 1:
            raise ValueError("Invalid Megalodon attention or chunk dimensions")
        self.embed = nn.Embedding(cfg.vocab_size, cfg.model_dim)
        self.rope = nn.Module()
        head = cfg.z_dim // cfg.num_heads
        self.rope.register_buffer("freqs", 1 / ((cfg.rope_base or 10000.) ** (torch.arange(0, head, 2).float() / head)))
        layers = []
        for index in range(cfg.num_layers):
            layer = nn.Module()
            layer.mega, layer.nffn = MovingAverageGatedAttention(cfg), FeedForward(cfg, index)
            layers.append(layer)
        self.layers = nn.ModuleList(layers)
        self.output = nn.Module()
        self.output.final_norm = TimestepNorm(cfg.model_dim, cfg.norm_num_groups, cfg.norm_eps)
        self.output.output = nn.Linear(cfg.model_dim, cfg.vocab_size if cfg.output_size == -1 else cfg.output_size, bias=False)
        if cfg.share_emb:
            self.output.output.weight = self.embed.weight


def load_model(path, device="cpu"):
    path = Path(path)
    config = json.loads((path / "config.json").read_text())
    if config.get("model_type") != "megalodon":
        raise ValueError("Expected model_type=megalodon")
    model = Model(config)
    if (path / "model.safetensors").is_file():
        from safetensors.torch import load_file
        weights = load_file(path / "model.safetensors")
    else:
        weights = torch.load(path / "pytorch_model.bin", map_location="cpu", weights_only=True)
    model.load_state_dict(weights, strict=True)
    return model.to(device).eval(), model.config


def forward_tokens(model, input_ids, state=None):
    if input_ids.ndim != 2 or not input_ids.shape[1]:
        raise ValueError("Expected [batch, nonempty sequence] token IDs")
    layers, output = ([None] * len(model.layers), None) if state is None else state
    input_ids = input_ids.to(model.embed.weight.device)
    values = []
    with torch.inference_mode():
        for ids in input_ids.unbind(1):
            x = model.embed(ids)
            if model.config.scale_emb:
                x *= math.sqrt(model.config.model_dim)
            next_layers = []
            for layer, previous in zip(model.layers, layers):
                moving, previous = layer.mega.step(x, model.rope.freqs, previous)
                x = layer.nffn(moving, x)
                next_layers.append(previous)
            layers = next_layers
            x, output = model.output.final_norm.step(x, output)
            values.append(model.output.output(x).float())
        return torch.stack(values, 1), (layers, output)
