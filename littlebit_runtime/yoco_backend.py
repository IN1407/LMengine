"""Single-device PyTorch implementation of Microsoft's YOCO decoder.

Derived from research/unilm/YOCO/yoco/models/decoder (MIT license, Microsoft).
It preserves module names and uses the author's recurrent retention equation.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F


@dataclass
class YOCOArgs:
    dim: int
    n_layers: int
    hidden_dim: int
    n_self_heads: int
    n_attn_heads: int
    n_attn_kv_heads: int
    vocab_size: int
    max_batch_size: int = 1
    max_seq_len: int = 2048
    model_parallel_size: int = 1
    load_checkpoint: bool = False
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    sliding_window: int | None = None

    def __post_init__(self):
        if self.model_parallel_size != 1 or self.n_layers < 2 or self.n_layers % 2:
            raise ValueError('YOCO requires model_parallel_size=1 and an even n_layers >= 2')
        if self.dim % self.n_self_heads or self.dim % self.n_attn_heads or self.n_attn_heads % self.n_attn_kv_heads:
            raise ValueError('YOCO head dimensions must divide evenly')
        if (self.dim // self.n_self_heads) % 2 or (self.dim // self.n_attn_heads) % 2:
            raise ValueError('YOCO rotary head dimensions must be even')
        if self.max_seq_len <= 0 or (self.sliding_window is not None and self.sliding_window <= 0):
            raise ValueError('YOCO max_seq_len and sliding_window must be positive')


class RMSNorm(nn.Module):
    def __init__(self, dim, eps, affine=True):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim)) if affine else None

    def forward(self, x):
        y = (x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.eps)).to(x.dtype)
        return y if self.weight is None else y * self.weight


def rotary(x, start, theta):
    dim = x.shape[-1]
    angle = theta ** (-torch.linspace(0, 1, dim // 2, dtype=torch.float32, device=x.device))
    phase = torch.arange(start, start + x.shape[1], dtype=torch.float32, device=x.device)[:, None] * angle
    cos = phase.cos().to(x.dtype)[None, :, None, :]
    sin = phase.sin().to(x.dtype)[None, :, None, :]
    even, odd = x[..., ::2], x[..., 1::2]
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)


def attention(q, k, v, start, key_start=0, window=None):
    if q.shape[2] % k.shape[2]:
        raise ValueError('Invalid grouped attention head count')
    k = k.repeat_interleave(q.shape[2] // k.shape[2], dim=2)
    v = v.repeat_interleave(q.shape[2] // v.shape[2], dim=2)
    query_pos = torch.arange(start, start + q.shape[1], device=q.device)[:, None]
    key_pos = torch.arange(key_start, key_start + k.shape[1], device=q.device)[None, :]
    mask = key_pos <= query_pos
    if window is not None:
        mask = mask & (key_pos > query_pos - window)
    result = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                            v.transpose(1, 2), attn_mask=mask)
    return result.transpose(1, 2).reshape(q.shape[0], q.shape[1], -1)


class FeedForwardNetwork(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.fc1 = nn.Linear(args.dim, args.hidden_dim, bias=False)
        self.gate = nn.Linear(args.dim, args.hidden_dim, bias=False)
        self.fc2 = nn.Linear(args.hidden_dim, args.dim, bias=False)

    def forward(self, x):
        return self.fc2(F.silu(self.fc1(x)) * self.gate(x))


class GateRetention(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.head_dim = args.dim // args.n_self_heads
        for name in ('q_proj', 'k_proj', 'v_proj', 'g_proj', 'out_proj'):
            setattr(self, name, nn.Linear(args.dim, args.dim, bias=False))
        self.gt_proj = nn.Linear(args.dim, args.n_self_heads, bias=False)
        self.subln = RMSNorm(self.head_dim, args.norm_eps, affine=False)

    def forward(self, x, start, state):
        b, length, _ = x.shape
        heads, d = self.args.n_self_heads, self.head_dim
        q = rotary(self.q_proj(x).view(b, length, heads, d), start, self.args.rope_theta)
        k = rotary(self.k_proj(x).view(b, length, heads, d), start, self.args.rope_theta)
        v = self.v_proj(x).view(b, length, heads, d)
        g = F.logsigmoid(self.gt_proj(x).float()) / 16
        memory = state.get('last_hidden_state')
        outputs = []
        for i in range(length):
            kv = k[:, i].unsqueeze(-1) * v[:, i].unsqueeze(-2) * (d ** -.5)
            if memory is not None:
                kv = kv + memory * g[:, i].exp().to(kv.dtype).unsqueeze(-1).unsqueeze(-1)
            memory = kv
            outputs.append(torch.einsum('bhd,bhde->bhe', q[:, i], memory))
        state['last_hidden_state'] = memory
        out = self.subln(torch.stack(outputs, dim=1)).reshape(b, length, self.args.dim)
        return self.out_proj(F.silu(self.g_proj(x)) * out)


class SlidingWindowAttention(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        for name in ('q_proj', 'k_proj', 'v_proj', 'out_proj'):
            setattr(self, name, nn.Linear(args.dim, args.dim, bias=False))

    def forward(self, x, start, state):
        b, length, dim = x.shape
        heads, d = self.args.n_self_heads, dim // self.args.n_self_heads
        q = rotary(self.q_proj(x).view(b, length, heads, d), start, self.args.rope_theta)
        k = rotary(self.k_proj(x).view(b, length, heads, d), start, self.args.rope_theta)
        v = self.v_proj(x).view(b, length, heads, d)
        prior_k, prior_v = state.get('prev_key'), state.get('prev_value')
        old_length = 0 if prior_k is None else prior_k.shape[1]
        if prior_k is not None:
            k, v = torch.cat((prior_k, k), 1), torch.cat((prior_v, v), 1)
        out = attention(q, k, v, start, start - old_length, self.args.sliding_window)
        state['prev_key'], state['prev_value'] = k[:, -self.args.sliding_window:], v[:, -self.args.sliding_window:]
        return self.out_proj(out)


class CrossAttention(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.q_proj = nn.Linear(args.dim, args.dim, bias=False)
        self.out_proj = nn.Linear(args.dim, args.dim, bias=False)

    def forward(self, x, start, key, value):
        b, length, dim = x.shape
        q = self.q_proj(x).view(b, length, self.args.n_attn_heads, dim // self.args.n_attn_heads)
        q = rotary(q, start, self.args.rope_theta)
        return self.out_proj(attention(q, key, value, start))


class DecoderLayer(nn.Module):
    def __init__(self, args, cross):
        super().__init__()
        self.is_cross_layer = cross
        self.mixer = CrossAttention(args) if cross else (SlidingWindowAttention(args) if args.sliding_window else GateRetention(args))
        self.mixer_layer_norm = RMSNorm(args.dim, args.norm_eps)
        self.ffn = FeedForwardNetwork(args)
        self.final_layer_norm = RMSNorm(args.dim, args.norm_eps)

    def forward(self, x, start, state=None, key=None, value=None):
        norm = self.mixer_layer_norm(x)
        x = x + (self.mixer(norm, start, key, value) if self.is_cross_layer else self.mixer(norm, start, state))
        return x + self.ffn(self.final_layer_norm(x))


class SelfDecoder(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.layers = nn.ModuleList(DecoderLayer(args, False) for _ in range(args.n_layers // 2))

    def forward(self, x, start, state):
        for i, layer in enumerate(self.layers):
            x = layer(x, start, state.setdefault(i, {}))
        return x


class CrossDecoder(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        kv_dim = (args.dim // args.n_attn_heads) * args.n_attn_kv_heads
        self.k_proj = nn.Linear(args.dim, kv_dim, bias=False)
        self.v_proj = nn.Linear(args.dim, kv_dim, bias=False)
        self.kv_layer_norm = RMSNorm(args.dim, args.norm_eps)
        self.layers = nn.ModuleList(DecoderLayer(args, True) for _ in range(args.n_layers // 2))

    def forward(self, x, start, state):
        b, length, _ = x.shape
        shape = (b, length, self.args.n_attn_kv_heads, self.args.dim // self.args.n_attn_heads)
        normalized = self.kv_layer_norm(x)
        key = rotary(self.k_proj(normalized).view(shape), start, self.args.rope_theta)
        value = self.v_proj(normalized).view(shape)
        if 'prev_key' in state:
            key = torch.cat((state['prev_key'], key), dim=1)
            value = torch.cat((state['prev_value'], value), dim=1)
        state['prev_key'], state['prev_value'] = key, value
        for layer in self.layers:
            x = layer(x, start, key=key, value=value)
        return x


class YOCO(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.embed_scale = math.sqrt(args.dim)
        self.embed_tokens = nn.Embedding(args.vocab_size, args.dim)
        self.output_projection = nn.Linear(args.dim, args.vocab_size, bias=False)
        self.self_decoder = SelfDecoder(args)
        self.cross_decoder = CrossDecoder(args)
        self.layer_norm = RMSNorm(args.dim, args.norm_eps)

    def forward(self, tokens, state=None):
        if state is None:
            state = {'offset': 0, 'self': {}, 'cross': {}}
        start = state['offset']
        if start + tokens.shape[1] > self.args.max_seq_len:
            raise ValueError('YOCO max_seq_len exceeded')
        x = self.embed_tokens(tokens) * self.embed_scale
        x = self.self_decoder(x, start, state['self'])
        x = self.cross_decoder(x, start, state['cross'])
        state['offset'] += tokens.shape[1]
        return self.output_projection(self.layer_norm(x)).float(), state


def load_model(path, device='cpu'):
    path = Path(path)
    config_path = path / 'config.json'
    if not config_path.is_file():
        config_path = path / 'params.json'
    config = json.loads(config_path.read_text())
    if config.get('model_type', 'yoco' if config_path.name == 'params.json' else None) != 'yoco':
        raise ValueError('Expected model_type=yoco')
    args = YOCOArgs(**{k: v for k, v in config.items() if k != 'model_type'})
    model = YOCO(args)
    weights_path = path / 'pytorch_model.bin'
    if not weights_path.is_file():
        weights_path = path / 'checkpoint.pth'
    weights = torch.load(weights_path, map_location='cpu', weights_only=True)
    model.load_state_dict(weights, strict=True)
    return model.to(device).eval(), config


def forward_tokens(model, input_ids, state=None):
    if input_ids.ndim != 2 or not input_ids.shape[1]:
        raise ValueError('input_ids must have shape [batch, nonempty sequence]')
    with torch.no_grad():
        return model(input_ids.to(device=next(model.parameters()).device, dtype=torch.long), state)
