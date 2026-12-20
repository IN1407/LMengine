"""Real Metal dispatch against an independently masked, dequantized reference."""

from types import SimpleNamespace
import math

import mlx.core as mx


def compare(kernel, bits, width, length, steps, dtype, picks=3):
    ratio = 4
    n_heads, n_kv = 4, 2
    cap = length + 9  # Physical stride intentionally differs from the logical end.
    shape = (1, n_kv, cap, width)
    q = mx.random.normal((1, steps, n_heads, width)).astype(dtype).transpose(0, 2, 1, 3)

    def pack():
        return mx.quantize(mx.random.normal(shape).astype(dtype), group_size=64, bits=bits)

    k, v = pack(), pack()
    cache = SimpleNamespace(bits=bits, group_size=64, offset=length, keys=k, values=v)
    blocks, allowed = [], []
    for end in range(length - steps + 1, length + 1):
        full = end // ratio
        selected = list(range(full))[::2] + list(range(full))[1::2]
        selected = selected[:picks]
        blocks.append(selected + [-1] * (picks - len(selected)))
        allowed.append([i < end and (i // ratio in selected or i // ratio == full) for i in range(length)])
    selected = mx.array([blocks], dtype=mx.int32) if length // ratio > picks else None
    scale = 1 / math.sqrt(width)
    actual = kernel.attend(q, cache, selected, ratio, scale)

    def expand(packed):
        a = mx.dequantize(*packed, group_size=64, bits=bits)[..., :length, :]
        return mx.repeat(a.astype(mx.float32), n_heads // n_kv, axis=1)

    scores = (q.astype(mx.float32) @ expand(k).swapaxes(-1, -2)) * scale
    expected = mx.softmax(mx.where(mx.array(allowed), scores, -mx.inf), axis=-1) @ expand(v)
    error = mx.max(mx.abs(actual.astype(mx.float32) - expected)).item()
    tol = {mx.float16: 0.005, mx.bfloat16: 0.04, mx.float32: 0.0001}[dtype]
    if not error < tol:
        raise AssertionError((bits, width, length, dtype, error))
    print(f"Metal Q{bits} width={width} length={length} queries={steps} max error={error:.6g}")
    cache.offset = cap + 1
    try:
        kernel.attend(q, cache, selected, ratio, scale)
    except ValueError:
        return
    raise AssertionError("Accepted a length beyond the packed buffer")


def check_decoder(ext):
    from adapter import Session
    from mlx_lm.models.qwen2 import Model, ModelArgs

    model = Model(
        ModelArgs(
            model_type="qwen2",
            hidden_size=128,
            num_hidden_layers=2,
            intermediate_size=128,
            num_attention_heads=2,
            rms_norm_eps=1e-6,
            vocab_size=16,
            num_key_value_heads=1,
            tie_word_embeddings=False,
        )
    )
    model.eval()
    # Every possible next token after the suffix has a candidate continuation.
    prefix = list(range(7))
    ids = sum((prefix + [i, 12, 11, 10] for i in range(16)), []) + prefix
    options = dict(
        seed=43,
        temperature=0.0,
        top_k=0,
        min_p=0.0,
        top_p=1.0,
        presence_penalty=0.0,
        frequency_penalty=0.0,
        repeat_penalty=1.0,
        repeat_last_n=64,
    )

    def decode(repeat, bits, step):
        session = Session(model, {"kv_bits": bits, "context": 512}, ids, options)
        decoder = ext.Decoder(ids, 512, 13, step, repeat, [])
        tokens = []
        while batch := decoder.step(session):
            tokens.extend(batch)
        assert len(tokens) == 13
        assert all(layer.offset == len(ids) + 12 for layer in session.cache)
        return tokens, decoder

    regular, _ = decode(False, 0, 64)
    drafted, decoder = decode(True, 0, 64)
    assert decoder.drafted > decoder.accepted and drafted == regular
    for bits in (4, 8):
        regular, _ = decode(False, bits, 64)
        drafted, decoder = decode(True, bits, 256)
        assert decoder.drafted > decoder.accepted and drafted == regular
    print("MLX draft rollback, token limits and chunked Q4/Q8 prefill passed")


def check_experts(ext):
    import numpy as np
    from mlx_vlm.models.switch_layers import SwitchGLU
    from paging import PagedExperts

    block = SwitchGLU(64, 64, 6)
    planes = {}
    for name in ("gate_proj", "up_proj", "down_proj"):
        projection = getattr(block, name).to_quantized()
        setattr(block, name, projection)
        for field in ("weight", "scales", "biases"):
            value = getattr(projection, field)
            if field != "weight":
                value = value.astype(mx.float16)
                setattr(projection, field, value)
            planes[name + "." + field] = ("U32" if field == "weight" else "F16", np.array(value))
    block.eval()
    x = mx.random.normal((1, 5, 64)).astype(mx.float16)
    indices = mx.array([[[0, 1], [2, 0], [5, 4], [4, 3], [0, 1]]], dtype=mx.uint32)
    expected = block(x, indices)
    mx.eval(expected)
    budget = sum(data.nbytes for _, data in planes.values()) // 2
    paged = PagedExperts(ext, block, 2, budget, planes.__getitem__)
    assert paged.pool.capacity == 3 and paged.bytes <= budget
    for _ in range(2):
        result = paged(x, indices)
        assert mx.allclose(result, expected, atol=0.001, rtol=0.001).item()
    assert paged.pool.reads > 6
    print("Paged expert results match the resident expert bank after evictions")


def run(ext):
    mx.random.seed(19)
    kernel = ext.PackedAttention()
    for bits in (4, 8):
        for dims in [
            (64, 1, 1, mx.float32),
            (128, 14, 7, mx.float16),
            (192, 32, 32, mx.float16),
            (256, 37, 16, mx.bfloat16),
            (256, 2061, 1, mx.float16, 512),
        ]:
            compare(kernel, bits, *dims)
    assert kernel.sparse_rows and kernel.dense_rows
    print("Packed attention checks passed")
    check_decoder(ext)
    check_experts(ext)
