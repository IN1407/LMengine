"""Integration contract for the persistent one-click builder."""

import itertools
import os
import time

import pytest
from test_packing import tiny_gguf

from littlebit_runtime import modes
from littlebit_runtime.cli import native_binary
from littlebit_runtime.ssd import metadata
from littlebit_runtime.web import Engine, Model


@pytest.fixture
def library(tmp_path):
    root = tmp_path.resolve()
    tiny_gguf(root / "tiny.gguf")
    engine = Engine(root, "cpu", 128)
    try:
        yield engine
    finally:
        engine.shutdown()


def finish(engine):
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        job = engine.packing.status()
        if job["status"] != "running":
            return job
        time.sleep(0.03)
    pytest.fail("Timed out waiting for conversion")


def build(engine, source, *features):
    engine.packing.start(source, list(features))
    job = finish(engine)
    assert job["status"] == "done", job
    return engine.library[job["output"]], job


native = pytest.mark.skipif(
    os.getenv("LMENGINE_DISABLE_RUST") == "1" or not native_binary("cpu", "lmengine-gguf").is_file(),
    reason="needs GGUF worker",
)


@native
def test_build_restart_and_reuse(library):
    src = library.library["gguf/tiny.gguf"]
    original = src.path.read_bytes()
    expected = {}
    for count in range(1, 4):
        for selection in itertools.combinations(("loop", "coconut", "littlebit"), count):
            name = "tiny-" + "-".join(selection)
            model, job = build(library, src.id, *reversed(selection))
            assert model.name == name
            assert model.describe()["features"] == list(selection)
            assert job["added"] == list(selection)
            assert model.littlebit == ("littlebit" in selection)
            if model.littlebit:
                assert metadata(model.path)["littlebit"]
            else:
                assert model.path == src.path
            plan = modes.validate_load(model, {}, False)
            assert (plan.passes, plan.latent_steps) == (
                2 if "loop" in selection else 1,
                int("coconut" in selection),
            )
            repeated, status = build(library, model.id, *selection)
            assert repeated.id == model.id and status["already"] == list(selection) and not status["added"]
            expected[name] = model.id
    assert len(library.library) == 8
    assert len({m.path for m in library.library.values()}) == 2
    assert original == src.path.read_bytes()
    restored = Engine(library.directory, "cpu", 128)
    try:
        assert {m.name: m.id for m in restored.library.values() if m.id != src.id} == expected
        model, job = build(restored, expected["tiny-coconut-littlebit"], "littlebit", "loop", "coconut")
        assert model.id == expected["tiny-loop-coconut-littlebit"] and job["reused"]
        assert model.path == restored.library[expected["tiny-littlebit"]].path
        assert len(restored.library) == 8
    finally:
        restored.shutdown()


@native
def test_partial_and_collision(library):
    source = "gguf/tiny.gguf"
    library.settings.set_model_params(
        "chat",
        source,
        {
            "system_prompt": "Keep this",
            "enable_thinking": False,
            "optimization": "memory",
            "temperature": 0.3,
        },
    )
    library.settings.set_model_params("server", source, {"system_prompt": "Server only"})
    first, _ = build(library, source, "loop")
    assert library.settings.get_model_params("chat", first.id) == {
        "system_prompt": "Keep this",
        "enable_thinking": False,
        "temperature": 0.3,
    }
    assert library.settings.get_model_params("server", first.id) == {"system_prompt": "Server only"}
    library.settings.set_model_params("chat", first.id, {"system_prompt": "Custom"})
    merged, job = build(library, first.id, "loop", "coconut")
    assert library.settings.get_model_params("chat", merged.id)["system_prompt"] == "Custom"
    build(library, source, "loop")
    assert library.settings.get_model_params("chat", first.id)["system_prompt"] == "Custom"
    assert job["added"] == ["coconut"] and job["already"] == ["loop"]
    assert merged.name == "tiny-loop-coconut"
    assert modes.validate_load(merged, {"loop_passes": 4, "latent_steps": 3}, False).passes == 4
    with pytest.raises(ValueError):
        modes.validate_load(merged, {"inference_mode": "off"}, False)
    other = library.directory / "other"
    other.mkdir()
    tiny_gguf(other / "tiny.gguf")
    tiny_gguf(other / "tiny-loop.gguf")
    library.refresh_library()
    twin, _ = build(library, "gguf/other/tiny.gguf", "loop")
    assert twin.id != first.id and twin.path.parent == other
    assert library.library["gguf/other/tiny-loop.gguf"].describe()["features"] == []
    first.path.touch()
    library.refresh_library()
    assert first.id not in library.library and twin.id in library.library


def test_validation_and_cancellation(library):
    for bad in ([], ["unknown"], "loop", [None], [["loop"]]):
        with pytest.raises(ValueError):
            library.packing.start("gguf/tiny.gguf", bad)
    with pytest.raises(ValueError):
        library.packing.start("../other", ["loop"])
    library.packing.start("gguf/tiny.gguf", ["littlebit"])
    library.packing.cancel()
    assert finish(library)["status"] == "cancelled"
    library.refresh_library()
    assert list(library.library) == ["gguf/tiny.gguf"]


def test_trained_features(library):
    for arch, backend, feature in (("gemma4", "coconut-mps", "coconut"), ("ouro", "torch-cpu", "loop")):
        src = Model("trained/" + arch, arch, backend, library.directory, architecture=arch)
        library.library[src.id] = src
        item, status = build(library, src.id, feature)
        assert item.id == src.id and status["already"] == [feature]


def test_torch_packed_variant_preserves_bias_and_uses_real_factors(tmp_path):
    import torch
    from transformers import OPTConfig, OPTForCausalLM

    from littlebit_runtime import overlays
    from littlebit_runtime.modes import RecurrentTransformer

    path = tmp_path.resolve() / "opt"
    torch.manual_seed(4)
    source = OPTForCausalLM(
        OPTConfig(
            vocab_size=32,
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            ffn_dim=64,
            max_position_embeddings=64,
        )
    ).eval()
    source.save_pretrained(path)
    engine = Engine(path.parent, "cpu", 64)
    try:
        model, _ = build(engine, "transformers/opt", "loop", "coconut", "littlebit")
        assert model.name == "opt-loop-coconut-littlebit"
        original = source.model.decoder.layers[0].fc1
        overlays.install_torch(source, model.overlay)
        packed = source.model.decoder.layers[0].fc1
        assert packed is not original and not hasattr(packed, "weight")
        torch.testing.assert_close(packed.bias, original.bias)
        with torch.inference_mode():
            logits, cache = RecurrentTransformer(modes.validate_load(model, {}, False)).forward_tokens(
                source, torch.tensor([[2, 3, 4]])
            )
            assert torch.isfinite(logits).all() and len(cache) == 2
        model.overlay.write_bytes(b"broken")
        engine.refresh_library()
        assert model.id not in engine.library
    finally:
        engine.shutdown()


@pytest.mark.parametrize("indexed", [False, True])
def test_unlabelled_factor_detection(tmp_path, indexed):
    import json

    import numpy as np
    from safetensors.numpy import save_file

    from littlebit_runtime import variants
    from littlebit_runtime.web import discover

    folder = tmp_path.resolve() / "unlabelled"
    folder.mkdir()
    (folder / "config.json").write_text('{"model_type":"llama"}')
    prefix = "model.layers.0.self_attn.q_proj."
    data = {prefix + key: np.ones(8, np.float32) for key in ("u1", "u2", "v1", "v2")}
    if indexed:
        for key in ("U", "V"):
            data[prefix + key + "_packed"] = np.ones((8, 1), np.uint32)
            data[prefix + key + "_shape"] = np.array([8, 8], np.int32)
        weights = "model-00001-of-00001.safetensors"
        (folder / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": dict.fromkeys(data, weights)})
        )
    else:
        weights = "model.safetensors"
        save_file(data, folder / weights)
        assert not variants.has_factors(folder)
        for key in ("U", "V"):
            data[prefix + key] = np.ones((8, 8), np.float32)
    save_file(data, folder / weights)
    (model,) = discover(folder.parent, "cpu").values()
    assert variants.features(model) == ["littlebit"]


def test_reject_bad_safetensors_and_incompatible_decoder(tmp_path):
    from littlebit_runtime import overlays, variants

    (tmp_path / "config.json").write_text('{"model_type":"opt"}')
    (tmp_path / "model.safetensors").write_bytes(b"broken header")
    with pytest.raises(ValueError, match="safetensors header"):
        overlays.estimate(tmp_path)
    unsupported = Model("gguf/sample", "sample", "cpu", tmp_path, architecture="unsupported")
    with pytest.raises(ValueError, match="unsupported"):
        variants.select(unsupported, ["coconut", "littlebit"])


def test_packing_scope_and_estimates(tmp_path):
    import gguf
    import numpy as np

    from littlebit_runtime import packing

    path = tmp_path / "source.gguf"
    writer = gguf.GGUFWriter(path, "llama")
    for i in range(30):
        for part in ("ffn_up", "ffn_down", "attn_q"):
            writer.add_tensor(f"blk.{i}.{part}.weight", np.ones((64, 64), np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    assert packing.gguf_targets(gguf.GGUFReader(path)) == {f"blk.{i}.ffn_up.weight" for i in range(13, 17)}
    estimate, _ = packing.estimate_gguf(Model("gguf/source.gguf", "source", "cpu", path))
    assert 0.9 * path.stat().st_size < estimate < path.stat().st_size
