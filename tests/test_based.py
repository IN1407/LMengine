"""Check Based's portable mixers against actual author reference bodies."""
import ast
import json
import math
from pathlib import Path
import tempfile
import unittest

import torch
from torch import nn

from littlebit_runtime.based_backend import BaseConv, LinearAttention, Model, forward_tokens, load_model

ROOT = Path(__file__).resolve().parents[1]


class BasedTest(unittest.TestCase):
    def test_mixers_against_author_unfused_implementation(self):
        from einops import rearrange
        namespace = dict(torch=torch, nn=nn, F=torch.nn.functional, math=math, rearrange=rearrange,
                         InferenceParams=object, causal_conv1d_fn=None, causal_conv1d_update=None)
        for file, classes in [("linear_attention.py", {"FeatureMap", "TaylorExp", "LinearAttention"}),
                              ("convolution.py", {"ShortConvolution", "BaseConv"})]:
            source = ROOT / "research/based/based/models/mixers" / file
            if not source.is_file():
                self.skipTest("Run reference-setup for author comparison")
            tree = ast.parse(source.read_text())
            # Import only these original class bodies; optional CUDA imports are unnecessary.
            selected = ast.Module(body=[node for node in tree.body if isinstance(node, ast.ClassDef) and node.name in classes], type_ignores=[])
            exec(compile(selected, str(source), "exec"), namespace)
        torch.manual_seed(91)
        x = torch.randn(2, 7, 16)
        refs = [namespace["BaseConv"](16, 32, expand_proj=4),
                namespace["LinearAttention"](16, feature_map=namespace["TaylorExp"](4), num_heads=2,
                                              feature_dim=4, parallel_implementation="quadratic")]
        ports = [BaseConv(16, {"expand_proj": 4}), LinearAttention(16, {"num_heads": 2, "feature_dim": 4})]
        for original, port in zip(refs, ports):
            port.load_state_dict(original.state_dict(), strict=True)
            expected = original(x)
            actual, _ = port(x, None, 0)
            torch.testing.assert_close(actual, expected, atol=1e-6, rtol=2e-5)

    def test_full_checkpoint_and_window_boundary(self):
        cfg = dict(model_type="based", vocab_size=32, n_embd=16, n_layer=3, n_head=4,
                   n_head_kv=2, n_positions=0, n_inner=32, rms_norm=True,
                   activation_function="swiglu", mlp_fc1_bias=False, mlp_fc2_bias=False,
                   rotary_emb_fraction=1., qkv_proj_bias=False, out_proj_bias=False,
                   mixer={"_target_": "based.models.mixers.convolution.BaseConv", "expand_proj": 4},
                   alt_mixer_layers=[1], alt_mixer={"_target_": "based.models.mixers.linear_attention.LinearAttention", "num_heads": 2, "feature_dim": 4},
                   alt_mixer_2_layers=[2], alt_mixer_2={"_target_": "based.models.mixers.slide_attention.SlidingAttention", "num_heads": 4, "window_size": 4})
        torch.manual_seed(331)
        original = Model(cfg).eval()
        ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7], [8, 9, 10, 11, 12, 13, 14]])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "config.json").write_text(json.dumps(cfg))
            torch.save(original.state_dict(), path / "pytorch_model.bin")
            model, _ = load_model(path)
            expected, _ = forward_tokens(original, ids)
            a, state = forward_tokens(model, ids[:, :3])
            b, state = forward_tokens(model, ids[:, 3:6], state)
            c, state = forward_tokens(model, ids[:, 6:], state)
            torch.testing.assert_close(torch.cat((a, b, c), 1), expected, rtol=1e-5, atol=2e-6)
            self.assertEqual(state[0], 7)
            self.assertLessEqual(state[1][2][0].shape[2], 3)
            # Fresh sequences must not inherit a previous conversation's accumulators.
            repeated, _ = forward_tokens(model, ids)
            torch.testing.assert_close(repeated, expected)
