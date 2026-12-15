"""Optional Betelgeuse BasinKV integration for the documented CUDA profile.

Never search model folders for executables. The server must be explicitly
configured by the operator. No executable probe runs as part of discovery.
"""

from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys

from . import runtime_core

SERVER_ENV = "LMENGINE_BETELGEUSE_SERVER"
REQUIRED_FLAGS = (
    "--ple",
    "--kv-host-mib",
    "--kv-hot-mib",
    "--lazy-mode",
    "--moe-cache-mib",
    "--moe-cache-cpu-share",
    "--prefill-min-tokens",
    "--n-cpu-moe",
    "--kv-unified",
)
# The external profile owns cache geometry, placement and graph sizes.
CONFLICTS = (
    "batch_size",
    "ubatch_size",
    "gpu_layers",
    "load_mode",
    "cache_type_k",
    "cache_type_v",
    "kv_bits",
    "kv_offload",
    "flash_attn",
    "ctx_shift",
    "rope_freq_base",
    "rope_freq_scale",
)


def companion(path):
    return path.with_name(path.name.replace("-00001-of-00002.gguf", "-00002-of-00002.gguf"))


def unavailable(model):
    if (
        not model.available
        or model.architecture != "qwen4exp"
        or not model.id.startswith("gguf/")
        or model.littlebit
        or model.backend != "cuda"
    ):
        return "BasinKV requires the Qwen4-35B-A3B UD-IQ4_XS GGUF pair on CUDA."
    if sys.platform != "linux" or platform.machine().lower() not in ("amd64", "x86_64"):
        return "The specialized BasinKV profile targets Linux x86-64 with CUDA SM86."
    if not re.fullmatch(r"Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002\.gguf", model.path.name, re.I):
        return "BasinKV needs the first shard of the supported Qwen4-35B-A3B UD-IQ4_XS pair."
    ple = companion(model.path)
    if ple == model.path or not ple.is_file() or ple.is_symlink() or model.path.is_symlink():
        return "The matching local PLE shard is missing or linked."
    server = Path(os.getenv(SERVER_ENV, ""))
    if not server.is_absolute() or not server.is_file() or not os.access(server, os.X_OK):
        return f"Set {SERVER_ENV} to the absolute path of a trusted bel-server binary."
    if runtime_core.memory_mib() < 15 * 1024:
        return "BasinKV needs a 16 GB system with at least 15 GiB usable RAM."
    return None


def _query(command):
    try:
        proc = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            check=True,
            timeout=12,
            stdin=subprocess.DEVNULL,
        )
        return proc.stdout
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError(f"Could not verify {Path(command[0]).name} capabilities. {exc}") from exc


@lru_cache(maxsize=4)
def _probe(binary, modified, visible):
    smi = shutil.which("nvidia-smi")
    if not smi:
        raise ValueError("BasinKV requires nvidia-smi to verify the CUDA device.")
    # Restrict the recipe to one unambiguous visible adapter. Multiple adapters
    # may use a different CUDA order, so require explicit selection for them.
    lines = (
        _query(
            [
                smi,
                "--query-gpu=index,uuid,compute_cap,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ]
        )
        .strip()
        .splitlines()
    )
    cards = [[part.strip() for part in line.split(",")] for line in lines]
    if visible is not None:
        cards = [c for c in cards if visible in c[:2]]
    if len(cards) != 1 or len(cards[0]) != 5:
        raise ValueError("Select one verified SM86 adapter with CUDA_VISIBLE_DEVICES.")
    _, _, capability, mem, driver = cards[0]
    try:
        supported = capability == "8.6" and int(mem) >= 12000 and int(driver.split(".")[0]) >= 580
    except ValueError:
        supported = False
    if not supported:
        raise ValueError("This profile needs an SM86 NVIDIA GPU with 12 GB VRAM and driver 580 or newer.")
    help_text = _query([binary, "--help"])
    missing = [flag for flag in REQUIRED_FLAGS if flag not in help_text]
    if missing or "nvfp4" not in help_text.lower():
        raise ValueError("The selected binary lacks the required Betelgeuse NVFP4, host KV or MoE controls.")
    if not re.search(r"^\s*CUDA0:", _query([binary, "--list-devices"]), re.M):
        raise ValueError("The selected Betelgeuse build does not expose CUDA0.")


def verify(model, options):
    reason = unavailable(model)
    if reason:
        raise ValueError(reason)
    if any(options.get(key) is not None for key in CONFLICTS):
        raise ValueError("Clear manual cache, placement, RoPE and batch overrides before selecting BasinKV.")
    if options.get("context_length") is not None:
        runtime_core.profile("basinkv", options["context_length"], runtime_core.memory_mib())
    binary = Path(os.environ[SERVER_ENV]).resolve(strict=True)
    _probe(str(binary), binary.stat().st_mtime_ns, os.getenv("CUDA_VISIBLE_DEVICES"))
    return binary
