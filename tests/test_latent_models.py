"""Ouro weights/loop/cache parity against the released decoder layer bodies."""
import ast
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import typing
import unittest

import torch
from torch import nn

from littlebit_runtime.latent_models import Ouro, forward_tokens, load_model

ROOT = Path(__file__).resolve().parents[1]
CONFIG = dict(model_type="ouro", vocab_size=32, hidden_size=32, head_dim=8,
              intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
              num_key_value_heads=2, total_ut_steps=3, rope_theta=10000.,
              rms_norm_eps=1e-6, early_exit_threshold=1., max_position_embeddings=64)


class OuroTest(unittest.TestCase):
    def test_author_layer_equations_and_shared_loop(self):
        source = ROOT / "research/Ouro-1.4B/modeling_ouro.py"
        if not source.is_file():
            self.skipTest("Fetch pinned Ouro source for author comparison")
        from transformers.cache_utils import Cache
        from transformers.modeling_flash_attention_utils import FlashAttentionKwargs
        from transformers.utils import TransformersKwargs
        classes = {"OuroMLP", "OuroAttention", "OuroRMSNorm", "OuroDecoderLayer"}
        functions = {"rotate_half", "apply_rotary_pos_emb", "repeat_kv", "eager_attention_forward"}
        tree = ast.parse(source.read_text())
        nodes = [node for node in tree.body if (isinstance(node, ast.ClassDef) and node.name in classes) or
                 (isinstance(node, ast.FunctionDef) and node.name in functions)]
        for node in nodes:
            node.decorator_list = []
        namespace = {**vars(typing), "torch": torch, "nn": nn, "ACT2FN": {"silu": torch.nn.functional.silu},
                     "OuroConfig": SimpleNamespace, "Cache": Cache, "GradientCheckpointingLayer": nn.Module,
                     "FlashAttentionKwargs": FlashAttentionKwargs, "TransformersKwargs": TransformersKwargs}
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), namespace)
        torch.manual_seed(581)
        model = Ouro(CONFIG).eval()
        cfg = SimpleNamespace(**{**vars(model.config), "attention_dropout": 0., "_attn_implementation": "eager"})
        layers = nn.ModuleList(namespace["OuroDecoderLayer"](cfg, index) for index in range(cfg.num_hidden_layers)).eval()
        layers.load_state_dict(model.model.layers.state_dict(), strict=True)
        norm = namespace["OuroRMSNorm"](cfg.hidden_size, eps=cfg.rms_norm_eps)
        norm.load_state_dict(model.model.norm.state_dict())
        ids = torch.tensor([[1, 2, 3, 4, 5]])
        with torch.inference_mode():
            x = model.model.embed_tokens(ids)
            inv = cfg.rope_theta ** (-torch.arange(0, cfg.head_dim, 2).float() / cfg.head_dim)
            phase = torch.outer(torch.arange(ids.shape[1]), inv)
            phase = torch.cat((phase, phase), -1)[None]
            mask = torch.zeros(1, 1, 5, 5).masked_fill(~torch.ones(5, 5, dtype=torch.bool).tril(), -torch.inf)
            for step in range(cfg.total_ut_steps):
                for layer in layers:
                    x = layer(x, attention_mask=mask, position_embeddings=(phase.cos(), phase.sin()), current_ut=step)
                x = norm(x)
            expected = model.lm_head(x)
            actual, state = forward_tokens(model, ids)
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
        self.assertEqual(len(state[1]), cfg.total_ut_steps * cfg.num_hidden_layers)

    def test_checkpoint_decode_and_exit_selection(self):
        torch.manual_seed(531)
        original = Ouro(CONFIG).eval()
        ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "config.json").write_text(json.dumps(CONFIG))
            torch.save(original.state_dict(), path / "pytorch_model.bin")
            model, _ = load_model(path)
            for threshold in (1., .5, None):
                model.config.early_exit_threshold = threshold
                full, _ = forward_tokens(model, ids)
                a, state = forward_tokens(model, ids[:, :3])
                b, state = forward_tokens(model, ids[:, 3:], state)
                torch.testing.assert_close(torch.cat((a, b), 1), full, atol=1e-6, rtol=1e-5)
                self.assertEqual(state[0], 6)
                self.assertTrue(all(value[0].shape[2] == 6 for value in state[1].values()))


@torch.inference_mode()
def test_trained_ouro_feedback_preserves_depth_and_cache(tmp_path):
    from safetensors.torch import save_file
    from littlebit_runtime import latent_models, modes, reference
    from littlebit_runtime.web import Engine

    torch.manual_seed(532)
    model = Ouro(CONFIG).eval()
    root = tmp_path.resolve()
    path = root / "ouro"
    path.mkdir()
    (path / "config.json").write_text(json.dumps(CONFIG))
    save_file(model.state_dict(), path / "model.safetensors")
    engine = Engine(root, "cpu", 64)
    try:
        job = engine.packing.start("reference/ouro", ["loop", "coconut"])
        assert job["already"] == ["loop"] and job["added"] == ["coconut"]
        variant = engine.library[job["output"]]
        assert variant.name == "ouro-loop-coconut"
        plan = modes.validate_load(variant, {}, False)
        assert plan.passes == 3 and plan.latent_steps == 1
        worker = reference.ReferenceEngine(model, latent_models, None, variant.id, plan=plan)
        scores, state = worker.backend.forward_tokens(model, torch.tensor([[1, 2, 3]]))
        assert state[0] == 4 and len(state[1]) == 6
        assert torch.isfinite(scores).all()
        _, state = worker.backend.forward_tokens(model, torch.tensor([[4]]), state=state)
        assert state[0] == 5 and len(state[1]) == 6
    finally:
        engine.shutdown()
