"""Desktop bridge to the separate Apple Rust worker. Never import MLX in the gateway."""

from functools import lru_cache
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

from . import runtime_core

ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "bin/lmengine-apple"
PROFILES = ("memory", "prefill", "repeat", "basinkv")


def supported(model):
    from .modes import MLX_ARCHES

    if (sys.platform != "darwin" or platform.machine() != "arm64"
            or os.getenv("LMENGINE_DISABLE_RUST") == "1" or not model.available
            or model.variant_mode not in (None, "off") or model.overlay or getattr(model, "retrained", None)
            or not LAUNCHER.is_file()):
        return False
    if model.backend == "mlx":
        return model.architecture in MLX_ARCHES and (model.path / "config.json").is_file()
    return (model.backend == "metal" and model.id.startswith("gguf/")
            and model.path.is_file() and model.path.suffix.lower() == ".gguf")


def handles(model, profile):
    # Keep the existing portable GGUF profiles and all CUDA paths intact.
    if not profile or profile == "off":
        return False
    return (model.backend == "mlx" or
            (model.backend == "metal" and "basinkv" in profile.split("+"))) and supported(model)


def validate(model, options):
    if model.backend == "mlx":
        if options.get("kv_bits") is not None:
            raise ValueError("Clear manual MLX KV cache bits before selecting Optimize.")
    else:
        from .parameters import LOAD_KEYS

        manual = options.keys() - {"optimization", "context_length", "inference_mode",
                                   "loop_passes", "latent_steps", "use_ssd", "ram_budget_gb"}
        conflicts = sorted(manual & LOAD_KEYS)
        if conflicts:
            raise ValueError("Clear manual Metal overrides before using BasinKV: " + ", ".join(conflicts))
    if not 128 <= options.get("context_length", 4096) <= 1048576:
        raise ValueError("Apple optimization needs a context between 128 and 1,048,576 tokens.")


def command(model, profile, ctx, port, options):
    args = ["/bin/sh", str(LAUNCHER), "--managed", "--model", str(model.path),
            "--profile", profile, "--alias", model.id, "--ctx-size", str(ctx), "--port", str(port)]
    steps = [options[k] for k in ("batch_size", "ubatch_size") if k in options]
    if steps and model.backend == "mlx":
        args += ["--prefill-limit", str(min(steps))]
    return args


@lru_cache(maxsize=64)
def _capacity(path, profile, native, config_mtime):
    # Run the Rust planner before taking a residency lock, without loading weights.
    args = ["/bin/sh", str(LAUNCHER), "--managed", "--print-plan", "--model", str(path),
            "--profile", profile, "--ctx-size", str(native)]
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=180, check=True)
        return json.loads(result.stdout)["context"]
    except subprocess.CalledProcessError as exc:
        raise ValueError("Apple KV planning failed. " + exc.stderr.strip()[-800:]) from exc
    except subprocess.TimeoutExpired as exc:
        raise ValueError("Timed out building the Apple worker. Run bin/lmengine-apple test.") from exc


def capacity(model, options):
    native = model.native_context
    profile = runtime_core.optimization_name((options or {}).get("optimization", "off"))
    if not native or model.backend != "mlx" or not handles(model, profile):
        return native
    native = min(1048576, native)
    for cache in ("basinkv", "memory"):
        if cache in profile.split("+"):
            return _capacity(model.path, cache, native, (model.path / "config.json").stat().st_mtime_ns)
    return native
