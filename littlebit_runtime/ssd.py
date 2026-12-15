"""Launch the pinned InferSSD engine for supported GGUF routed-expert models.

InferSSD is a separate llama.cpp-derived engine. Its SSD mode streams MoE
experts; it cannot execute LittleBit factor tensors or MLX models. The official
framework chooses model profiles and memory placement from the GGUF and machine.
"""

from __future__ import annotations

import ipaddress
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "InferSSD"
PINNED_REVISION = "846ceacd021aef790cdd363727b8c7673007e7b4"
RESOURCES = SOURCE / "engine-resources.json"
_PROFILES = {
    "deepseek41": "dsv",
    "muse-spark": "muse",
    "qwen4exp": "qwen4exp",
    "qwen35moe": "qwen35moe",
}


def _field(reader, key):
    if isinstance(reader, dict):
        return reader.get(key)
    field = reader.get_field(key)
    return None if field is None else field.contents()


def metadata(modelpath):
    """Read GGUF header eligibility, without loading weights or starting InferSSD.

    ``eligibleMoE`` means the header names a routed-expert architecture for
    which this pinned InferSSD release has a profile. The engine still verifies
    all model shards, tensors and resources when it launches.
    """
    from . import runtime_core

    path = Path(modelpath).expanduser().resolve(strict=True)
    if not path.is_file() or path.suffix.lower() != ".gguf":
        raise ValueError("InferSSD requires a local GGUF model file")
    try:
        if runtime_core.native:
            reader = json.loads(runtime_core.native.gguf_header(path))
        else:
            from gguf import GGUFReader
            reader = GGUFReader(path)
    except (OSError, ValueError, IndexError, KeyError, OverflowError, RecursionError, struct.error) as error:
        raise ValueError(f"Cannot read GGUF metadata from {path}: {error}") from error
    architecture = _field(reader, "general.architecture")
    if not isinstance(architecture, str) or not architecture:
        raise ValueError("GGUF has no general.architecture")
    profile = _PROFILES.get(architecture)
    if architecture == "deepseek41":
        count = _field(reader, "deepseek41.n_routed_experts")
        used = _field(reader, "deepseek41.num_experts_per_tok")
        if count is None:
            count = _field(reader, "deepseek41.expert_count")
        if used is None:
            used = _field(reader, "deepseek41.expert_used_count")
    else:
        count = _field(reader, f"{architecture}.expert_count")
        used = _field(reader, f"{architecture}.expert_used_count")
    count = count if isinstance(count, int) and count >= 0 else 0
    used = used if isinstance(used, int) and used >= 0 else 0
    littlebit = reader["packed"] if isinstance(reader, dict) else any(".lb_" in tensor.name for tensor in reader.tensors)
    def integer(name):
        value = _field(reader, f"{architecture}.{name}")
        return value if type(value) is int and 0 < value < 100_000_000 else None

    heads = integer("attention.head_count")
    width = integer("embedding_length")
    head_dim = width // heads if width and heads else None
    eligible = bool(profile and count > 1 and 0 < used <= count and not littlebit)
    if littlebit:
        reason = "LittleBit GGUF factors need the native LittleBit engine"
    elif not profile:
        reason = f"InferSSD has no routed-expert profile for {architecture}"
    elif count <= 1 or used == 0:
        reason = "GGUF has no routed MoE experts to stream"
    elif used > count:
        reason = "GGUF expert_used_count exceeds expert_count"
    else:
        reason = "Supported MoE header; full model validation occurs at launch"
    return {
        "format": "gguf", "path": str(path), "architecture": architecture,
        "context": integer("context_length"), "blocks": integer("block_count"),
        "kv_heads": integer("attention.head_count_kv") or heads,
        "key_dim": integer("attention.key_length") or head_dim,
        "value_dim": integer("attention.value_length") or head_dim,
        "experimental": bool(_field(reader, "littlebit.experimental")),
        "profile": profile, "expert_count": count, "expert_used_count": used,
        "eligibleMoE": eligible, "littlebit": littlebit, "reason": reason,
    }


def _resources(path, backend):
    path = Path(path).expanduser().resolve(strict=True)
    with path.open(encoding="utf-8") as file:
        descriptor = json.load(file)
    if descriptor.get("schema") != "inferssd-engine 1":
        raise ValueError("InferSSD engine descriptor has the wrong schema")
    if descriptor.get("revision") != PINNED_REVISION:
        raise ValueError("InferSSD engine descriptor does not match the pinned source revision")
    binary = Path(descriptor.get("binary", ""))
    if not binary.is_absolute():
        binary = path.parent / binary
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise ValueError("InferSSD engine server is missing or not executable")
    capabilities = descriptor.get("capabilities", {})
    compiled = {name.lower() for name in capabilities.get("gpu_backends", [])}
    if backend != "auto" and backend not in ({"cpu"} if not compiled else compiled):
        raise ValueError(
            f"Requested {backend} backend is unavailable in this InferSSD build "
            f"({', '.join(sorted(compiled)) or 'CPU only'})"
        )
    if backend == "cpu" and compiled:
        raise ValueError("CPU mode needs a separate CPU-only InferSSD build")
    return path, capabilities


def _default_resources(backend):
    if backend == "metal":
        specific = SOURCE / "engine-resources-metal.json"
        return specific if specific.is_file() else RESOURCES
    if backend in {"cpu", "cuda"}:
        return SOURCE / f"engine-resources-{backend}.json"
    if backend == "auto":
        candidates = (RESOURCES, SOURCE / "engine-resources-metal.json",
                      SOURCE / "engine-resources-cuda.json",
                      SOURCE / "engine-resources-cpu.json")
        return next((path for path in candidates if path.is_file()), RESOURCES)
    return SOURCE / f"engine-resources-{backend}.json"


def available(backend="auto", *, resources=None):
    """Whether a pinned engine descriptor, server and framework entry point exist."""
    if backend not in {"auto", "cpu", "metal", "cuda", "vulkan", "rocm"}:
        return False
    try:
        _, capabilities = _resources(resources or _default_resources(backend), backend)
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return False
    platform = {"darwin": "darwin", "win32": "windows"}.get(sys.platform, "linux")
    if capabilities.get("platform") not in {None, platform}:
        return False
    return (ROOT / ".venv" / "bin" / "inferssd").is_file() or shutil.which("inferssd") is not None


def inference_pid(launcher_pid):
    """Find the owned server below an InferSSD launcher on POSIX, if running.

    The framework spawns a detached guardian, then a worker and server. A
    process-group-only lookup misses them; parent traversal still finds them.
    """
    if sys.platform == "win32" or isinstance(launcher_pid, bool) or not isinstance(launcher_pid, int) or launcher_pid < 1:
        return None
    try:
        result = subprocess.run(["ps", "-axo", "pid=,ppid=,comm="],
                                check=True, capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    children = {}
    names = {}
    for line in result.stdout.splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) != 3:
            continue
        try:
            pid, parent = int(parts[0]), int(parts[1])
        except ValueError:
            continue
        children.setdefault(parent, []).append(pid)
        names[pid] = Path(parts[2]).name
    pending = [launcher_pid]
    seen = set()
    while pending:
        parent = pending.pop()
        if parent in seen:
            continue
        seen.add(parent)
        for child in children.get(parent, ()):
            if names.get(child) in {"inferssd-server", "inferssd-server.exe"}:
                return child
            pending.append(child)
    return None


def command_for_model(modelpath, host="127.0.0.1", port=8080, budget_gb=None,
                      ctx=None, backend="auto", *, resources=None):
    """Return argv for the official `inferssd serve` entry point.

    On macOS/Windows, ``budget_gb`` sets the real `host.budget_mib` setting.
    Linux needs its cgroup/runtime policy and cannot accept that setting.
    The backend is a build property, verified against the engine descriptor.
    """
    facts = metadata(modelpath)
    if not facts["eligibleMoE"]:
        raise ValueError(facts["reason"])
    try:
        address = ipaddress.IPv4Address(host)
    except ipaddress.AddressValueError as error:
        raise ValueError("InferSSD host must be an IPv4 address") from error
    if address != ipaddress.IPv4Address("127.0.0.1"):
        raise ValueError("This InferSSD integration listens only on 127.0.0.1")
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
        raise ValueError("InferSSD port must be in 1..65535")
    if ctx is not None and (isinstance(ctx, bool) or not isinstance(ctx, int) or ctx < 1):
        raise ValueError("InferSSD context must be positive")
    if backend not in {"auto", "cpu", "metal", "cuda", "vulkan", "rocm"}:
        raise ValueError(f"Unknown InferSSD backend {backend!r}")
    resource_path, capabilities = _resources(resources or _default_resources(backend), backend)
    if capabilities.get("platform") not in {None, {"darwin": "darwin", "win32": "windows"}.get(sys.platform, "linux")}:
        raise ValueError("InferSSD engine descriptor targets a different platform")
    executable = ROOT / ".venv" / "bin" / "inferssd"
    if not executable.is_file():
        found = shutil.which("inferssd")
        if not found:
            raise ValueError("InferSSD framework is not installed; run setup first")
        executable = Path(found)
    argv = [str(executable), "serve", "--resources", str(resource_path),
            "-m", facts["path"], "--host", host, "--port", str(port)]
    if ctx is not None:
        argv += ["--context", str(ctx)]
    if budget_gb is not None:
        if sys.platform not in {"darwin", "win32"}:
            raise ValueError("On Linux, an InferSSD memory budget requires a runtime policy/cgroup")
        if (isinstance(budget_gb, bool) or not isinstance(budget_gb, (int, float))
                or not math.isfinite(budget_gb) or budget_gb <= 0):
            raise ValueError("InferSSD budget_gb must be a positive finite number")
        mib = int(budget_gb * 1024)
        if mib < 1:
            raise ValueError("InferSSD budget_gb is too small")
        argv += ["--set", f"host.budget_mib={mib}"]
    return argv


def setup_commands(backend="metal"):
    """Return the official source-build commands for this checkout."""
    if backend not in {"metal", "cpu", "cuda"}:
        raise ValueError("InferSSD setup supports Metal, CPU or CUDA builds")
    if backend == "metal" and sys.platform != "darwin":
        raise ValueError("Metal builds require macOS")
    if backend == "cuda" and sys.platform == "darwin":
        raise ValueError("CUDA builds are unavailable on macOS")
    build = ROOT / "build" / ("inferssd" if backend == "metal" else f"inferssd-{backend}")
    flags = {
        "metal": ["-DGGML_CPU=ON", "-DGGML_METAL=ON", "-DGGML_METAL_EMBED_LIBRARY=ON",
                  "-DGGML_BLAS=ON", "-DGGML_BLAS_VENDOR=Apple", "-DGGML_OPENMP=OFF",
                  "-DGGML_CUDA=OFF"],
        "cpu": ["-DGGML_CPU=ON", "-DGGML_METAL=OFF", "-DGGML_CUDA=OFF"],
        "cuda": ["-DGGML_CPU=ON", "-DGGML_METAL=OFF", "-DGGML_CUDA=ON"],
    }[backend]
    configure = ["cmake", "-S", str(SOURCE), "-B", str(build), "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", *flags]
    compile_ = ["cmake", "--build", str(build), "--target", "inferssd-server", "inferssd-cpuprobe", "inferssd-ssdprobe", "--parallel", "4"]
    describe = [sys.executable, str(SOURCE / "scripts" / "engine-resources.py"),
                "--build", str(build), "--output", str(
                    RESOURCES if backend == "metal" else SOURCE / f"engine-resources-{backend}.json")]
    return configure, compile_, describe


def setup_main(argv=None):
    """Clone the exact source revision, install its CLI and build a local engine."""
    import argparse

    parser = argparse.ArgumentParser(prog="LMengine ssd-setup", description="Build pinned InferSSD from source")
    parser.add_argument("--backend", choices=("metal", "cpu", "cuda"),
                        default="metal" if sys.platform == "darwin" else "cuda")
    args = parser.parse_args(argv)
    if not SOURCE.exists():
        subprocess.run(["git", "clone", "--depth", "1", "--branch", "main",
                        "https://github.com/wici-ai/inferssd.git", str(SOURCE)], check=True)
    if not (SOURCE / ".git").is_dir():
        raise ValueError(f"Existing InferSSD path is not a Git checkout: {SOURCE}")
    revision = subprocess.check_output(["git", "-C", str(SOURCE), "rev-parse", "HEAD"],
                                       text=True).strip()
    if revision != PINNED_REVISION:
        status = subprocess.check_output(["git", "-C", str(SOURCE), "status", "--porcelain"],
                                         text=True).strip()
        if status:
            raise ValueError("InferSSD checkout changed and has local edits; preserve them before updating")
        subprocess.run(["git", "-C", str(SOURCE), "fetch", "--depth", "1", "origin",
                        PINNED_REVISION], check=True)
        subprocess.run(["git", "-C", str(SOURCE), "checkout", "--detach",
                        PINNED_REVISION], check=True)
    uv = shutil.which("uv")
    if uv:
        subprocess.run([uv, "pip", "install", "--python", sys.executable, "--no-deps",
                        "-e", str(SOURCE / "framework")], check=True)
    else:
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps",
                        "-e", str(SOURCE / "framework")], check=True)
    configure, compile_, describe = setup_commands(args.backend)
    tools_dir = Path(sys.executable).parent
    environment = {**os.environ, "PATH": str(tools_dir) + os.pathsep + os.environ.get("PATH", "")}
    for command in (configure, compile_, describe):
        subprocess.run(command, env=environment, check=True)
    print(f"InferSSD {args.backend} engine ready at {_default_resources(args.backend)}")
    return 0


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(prog="LMengine ssd-serve", description="Run supported GGUF MoE models with InferSSD")
    parser.add_argument("model", help="local first GGUF shard")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--budget-gb", type=float)
    parser.add_argument("--context", type=int)
    parser.add_argument("--backend", default="auto")
    args = parser.parse_args(argv)
    command = command_for_model(args.model, args.host, args.port, args.budget_gb,
                                args.context, args.backend)
    return subprocess.call(command)


if __name__ == "__main__":
    raise SystemExit(main())
