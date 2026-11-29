"""OPT decoder with Hugging Face weight names and the MLX-LM cache protocol."""

from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.base import BaseModelArgs, create_attention_mask, scaled_dot_product_attention


@dataclass
class ModelArgs(BaseModelArgs):
    hidden_size: int
    ffn_dim: int
    vocab_size: int
    num_hidden_layers: int
    num_attention_heads: int
    max_position_embeddings: int = 2048
    word_embed_proj_dim: int | None = None
    do_layer_norm_before: bool = True
    layer_norm_elementwise_affine: bool = True
    enable_bias: bool = True
    activation_function: str = "relu"
    tie_word_embeddings: bool = True
    _remove_final_layer_norm: bool = False


class Attention(nn.Module):
    def __init__(self, args):
        super().__init__()
        width = args.hidden_size
        self.num_heads = args.num_attention_heads
        self.scale = (width // self.num_heads) ** -0.5
        self.q_proj = nn.Linear(width, width, bias=args.enable_bias)
        self.k_proj = nn.Linear(width, width, bias=args.enable_bias)
        self.v_proj = nn.Linear(width, width, bias=args.enable_bias)
        self.out_proj = nn.Linear(width, width, bias=args.enable_bias)

    def __call__(self, x, mask, cache):
        batch, length, width = x.shape

        def heads(tensor):
            return tensor.reshape(batch, length, self.num_heads, -1).transpose(0, 2, 1, 3)

        q = heads(self.q_proj(x) * self.scale)
        k, v = heads(self.k_proj(x)), heads(self.v_proj(x))
        if cache is not None:
            k, v = cache.update_and_fetch(k, v)
        out = scaled_dot_product_attention(q, k, v, cache=cache, mask=mask, scale=1.0)
        return self.out_proj(out.transpose(0, 2, 1, 3).reshape(batch, length, width))


class DecoderLayer(nn.Module):
    def __init__(self, args):
        super().__init__()
        d = args.hidden_size
        self.self_attn = Attention(args)
        self.self_attn_layer_norm = nn.LayerNorm(d, affine=args.layer_norm_elementwise_affine)
        self.final_layer_norm = nn.LayerNorm(d, affine=args.layer_norm_elementwise_affine)
        self.fc1 = nn.Linear(d, args.ffn_dim, bias=args.enable_bias)
        self.fc2 = nn.Linear(args.ffn_dim, d, bias=args.enable_bias)
        self.pre_norm = args.do_layer_norm_before
        self.activation = {"relu": nn.relu, "gelu": nn.gelu, "gelu_new": nn.gelu_approx,
                           "silu": nn.silu}[args.activation_function]

    def __call__(self, x, mask, cache):
        attn_input = self.self_attn_layer_norm(x) if self.pre_norm else x
        x = x + self.self_attn(attn_input, mask, cache)
        if not self.pre_norm:
            x = self.self_attn_layer_norm(x)
        mlp_input = self.final_layer_norm(x) if self.pre_norm else x
        x = x + self.fc2(self.activation(self.fc1(mlp_input)))
        return x if self.pre_norm else self.final_layer_norm(x)


class Decoder(nn.Module):
    def __init__(self, args):
        super().__init__()
        d = args.hidden_size
        emb = args.word_embed_proj_dim or d
        self.max_position_embeddings = args.max_position_embeddings
        self.embed_tokens = nn.Embedding(args.vocab_size, emb)
        self.embed_positions = nn.Embedding(args.max_position_embeddings + 2, d)
        self.project_in = nn.Linear(emb, d, bias=False) if emb != d else None
        self.project_out = nn.Linear(d, emb, bias=False) if emb != d else None
        self.final_layer_norm = (
            nn.LayerNorm(d, affine=args.layer_norm_elementwise_affine)
            if args.do_layer_norm_before and not args._remove_final_layer_norm else None
        )
        self.layers = [DecoderLayer(args) for _ in range(args.num_hidden_layers)]

    def __call__(self, ids, cache):
        x = self.embed_tokens(ids)
        if self.project_in is not None:
            x = self.project_in(x)
        if cache is None:
            cache = [None] * len(self.layers)
        offset = cache[0].offset if cache[0] is not None else 0
        # MLX-LM uses a vector of per-sequence offsets for batched caches.
        max_offset = int(offset.max().item()) if isinstance(offset, mx.array) else offset
        if ids.shape[1] + max_offset > self.max_position_embeddings:
            raise ValueError(f"OPT learned position table supports {self.max_position_embeddings} tokens")
        positions = mx.array(offset).reshape(-1, 1) + mx.arange(ids.shape[1])
        x = x + self.embed_positions(mx.maximum(positions, -1) + 2)
        mask = create_attention_mask(x, cache[0])
        for layer, layer_cache in zip(self.layers, cache):
            x = layer(x, mask, layer_cache)
        if self.final_layer_norm is not None:
            x = self.final_layer_norm(x)
        return self.project_out(x) if self.project_out is not None else x


class Model(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.model_type = "opt"
        self.model = nn.Module()
        self.model.decoder = Decoder(args)
        if not args.tie_word_embeddings:
            self.lm_head = nn.Linear(args.word_embed_proj_dim or args.hidden_size, args.vocab_size, bias=False)

    @property
    def layers(self):
        return self.model.decoder.layers

    def __call__(self, inputs, cache=None):
        hidden = self.model.decoder(inputs, cache)
        if self.args.tie_word_embeddings:
            return self.model.decoder.embed_tokens.as_linear(hidden)
        return self.lm_head(hidden)

    def sanitize(self, weights):
        if self.args.tie_word_embeddings:
            weights.pop("lm_head.weight", None)
        return weights
