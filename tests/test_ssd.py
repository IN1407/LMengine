"""InferSSD is selected only for its actual supported GGUF routed MoE profiles."""

import json
from pathlib import Path
import sys

import numpy as np
import pytest
from gguf import GGUFWriter

from littlebit_runtime import ssd


def tiny_gguf(path, architecture="qwen35moe", count=8, used=2, littlebit=False):
    writer = GGUFWriter(path, architecture)
    if architecture == "deepseek41":
        writer.add_uint32("deepseek41.n_routed_experts", count)
        writer.add_uint32("deepseek41.num_experts_per_tok", used)
    else:
        writer.add_expert_count(count)
        writer.add_expert_used_count(used)
    tensor = "blk.0.ffn_up.lb_u" if littlebit else "blk.0.ffn_up_exps.weight"
    writer.add_tensor(tensor, np.ones((2, 2), dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def descriptor(path, platform="darwin", backends=("Metal",)):
    data = {
        "schema": "inferssd-engine 1", "revision": ssd.PINNED_REVISION,
        "binary": sys.executable,
        "capabilities": {"platform": platform, "gpu_backends": list(backends)},
    }
    path.write_text(json.dumps(data))
    return path


@pytest.mark.parametrize("architecture,profile", [
    ("deepseek41", "dsv"), ("muse-spark", "muse"),
    ("qwen4exp", "qwen4exp"), ("qwen35moe", "qwen35moe"),
])
def test_supported_moe_header_profiles(tmp_path, architecture, profile):
    path = tiny_gguf(tmp_path / "model.gguf", architecture)
    facts = ssd.metadata(path)
    assert facts["eligibleMoE"]
    assert facts["architecture"] == architecture
    assert facts["profile"] == profile
    assert facts["expert_count"] == 8
    assert facts["expert_used_count"] == 2


def test_dense_or_littlebit_does_not_claim_ssd_support(tmp_path):
    dense = tiny_gguf(tmp_path / "dense.gguf", count=0, used=0)
    assert not ssd.metadata(dense)["eligibleMoE"]
    packed = tiny_gguf(tmp_path / "packed.gguf", littlebit=True)
    assert not ssd.metadata(packed)["eligibleMoE"]
    assert ssd.metadata(packed)["littlebit"]
    with pytest.raises(ValueError, match="LittleBit"):
        ssd.command_for_model(packed)


def test_actual_source_launcher_arguments_and_budget(tmp_path):
    model = tiny_gguf(tmp_path / "moe.gguf")
    resource = descriptor(tmp_path / "engine-resources.json",
                          platform={"darwin": "darwin", "win32": "windows"}.get(sys.platform, "linux"))
    budget = 2.5 if sys.platform in {"darwin", "win32"} else None
    command = ssd.command_for_model(model, "127.0.0.1", 8123, budget, 8192,
                                    "metal", resources=resource)
    assert Path(command[0]).name == "inferssd"
    assert command[1:5] == ["serve", "--resources", str(resource), "-m"]
    assert command[5] == str(model)
    assert command[-2:] == (["--set", "host.budget_mib=2560"] if budget else
                            ["--context", "8192"])
    assert command[command.index("--host") + 1] == "127.0.0.1"
    assert command[command.index("--port") + 1] == "8123"
    assert command[command.index("--context") + 1] == "8192"
    assert ssd.available("metal", resources=resource)
    assert not ssd.available("cpu", resources=resource)


def test_bad_descriptor_or_arguments_fail_before_launch(tmp_path):
    model = tiny_gguf(tmp_path / "moe.gguf")
    resource = descriptor(tmp_path / "engine-resources.json")
    with pytest.raises(ValueError, match="cpu backend"):
        ssd.command_for_model(model, backend="cpu", resources=resource)
    with pytest.raises(ValueError, match="IPv4"):
        ssd.command_for_model(model, host="localhost", resources=resource)
    with pytest.raises(ValueError, match="127.0.0.1"):
        ssd.command_for_model(model, host="0.0.0.0", resources=resource)
    with pytest.raises(ValueError, match="port"):
        ssd.command_for_model(model, port=0, resources=resource)
    with pytest.raises(ValueError, match="port"):
        ssd.command_for_model(model, port=True, resources=resource)
    with pytest.raises(ValueError, match="context"):
        ssd.command_for_model(model, ctx=True, resources=resource)
    if sys.platform in {"darwin", "win32"}:
        with pytest.raises(ValueError, match="budget_gb"):
            ssd.command_for_model(model, budget_gb=True, resources=resource)
    value = json.loads(resource.read_text())
    value["revision"] = "different"
    resource.write_text(json.dumps(value))
    assert not ssd.available(resources=resource)
    with pytest.raises(ValueError, match="pinned"):
        ssd.command_for_model(model, resources=resource)


def test_malformed_gguf_rejected(tmp_path):
    path = tmp_path / "broken.gguf"
    path.write_bytes(b"not a GGUF")
    with pytest.raises(ValueError, match="Cannot read GGUF"):
        ssd.metadata(path)


def test_setup_commands_use_real_source_and_backend_specific_descriptor():
    configure, compile_, describe = ssd.setup_commands("cpu")
    assert str(ssd.SOURCE) in configure
    assert "-DGGML_METAL=OFF" in configure
    assert "-DGGML_CUDA=OFF" in configure
    assert "inferssd-server" in compile_
    assert str(ssd.SOURCE / "engine-resources-cpu.json") in describe
    if sys.platform == "darwin":
        with pytest.raises(ValueError, match="unavailable"):
            ssd.setup_commands("cuda")


def test_inference_pid_traverses_detached_guardian(monkeypatch):
    class Result:
        stdout = ("100 1 /bin/inferssd\n"
                  "101 100 /usr/bin/python\n"
                  "102 101 /usr/bin/python\n"
                  "103 102 /build/bin/inferssd-server\n")

    monkeypatch.setattr(ssd.subprocess, "run", lambda *args, **kwargs: Result())
    assert ssd.inference_pid(100) == 103
    assert ssd.inference_pid(999) is None
