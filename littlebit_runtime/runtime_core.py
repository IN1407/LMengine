"""Native runtime policies with deterministic fallbacks for Python-only installations."""

from __future__ import annotations

from functools import lru_cache
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import warnings

ROOT = Path(__file__).resolve().parents[1]
EXTENSION = ROOT / "build/rust" / ("lmengine_core.pyd" if sys.platform == "win32" else "lmengine_core.so")


def _load():
    if os.getenv("LMENGINE_DISABLE_RUST") == "1" or not EXTENSION.is_file():
        return None
    try:
        spec = importlib.util.spec_from_file_location("lmengine_core", EXTENSION)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        if getattr(module, "API_VERSION", None) != 5:
            raise ImportError("extension version mismatch")
        return module
    except (ImportError, OSError) as exc:
        warnings.warn(
            f"Using the Python runtime. Run bin/lmengine build-rust to refresh Rust support ({exc})."
        )
        return None


native = _load()


def scan_python(root, link_files=False):
    groups = ([], [], [])
    for path, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        parent = Path(path)
        for name in files:
            if name.startswith("."):
                continue
            index = (
                0
                if name.endswith(".gguf")
                else 1
                if name == "config.json"
                else 2
                if name == "model.safetensors"
                else None
            )
            if index is None:
                continue
            file = parent / name
            if (link_files or not file.is_symlink()) and file.is_file():
                groups[index].append(file.relative_to(root).as_posix())
    for group in groups:
        group.sort()
    return groups


def scan(root, link_files=False):
    return native.scan(root, link_files) if native else scan_python(root, link_files)


def gguf_sets_python(paths):
    """Use only the shard indices present on disk, even for incomplete sets."""
    groups, result = {}, []
    for path in sorted(set(paths)):
        name = path.rsplit("/", 1)[-1].lower()
        if "mmproj" in name or name.startswith("mtp-"):
            continue
        part = re.search(r"-([0-9]{5})-of-([0-9]{5})\.gguf\Z", path)
        if not part:
            result.append((path, True))
            continue
        index, total = int(part[1]), int(part[2])
        key = (path[: part.start()], total)
        if key not in groups:
            groups[key] = len(result), 0, True
            result.append((path, False))
        pos, count, valid = groups[key]
        valid = valid and 1 <= index <= total
        groups[key] = pos, count + 1, valid
        result[pos] = result[pos][0], valid and count + 1 == total
    return result


def gguf_sets(paths):
    return native.gguf_sets(paths) if native else gguf_sets_python(paths)


def choose_python(queue, slots, max_active):
    room = sum(bool(model) for model, _ in slots) < max_active
    blocked = set()
    for index, (model, target, tokens) in enumerate(queue):
        if target == -1:
            if room and not any(name == model for name, _ in slots[:2]):
                for j, (name, _) in enumerate(slots[:2]):
                    if not name:
                        return index, j
        elif 2 <= target < len(slots) and target not in blocked:
            active, space = slots[target]
            if (not active and room) or (active == model and 0 < tokens <= space):
                return index, target
            blocked.add(target)
    return None


choose = native.choose if native else choose_python


@lru_cache(maxsize=1)
def memory_mib():
    try:
        if sys.platform == "darwin":
            return (
                int(
                    subprocess.check_output(
                        ["/usr/sbin/sysctl", "-n", "hw.memsize"], timeout=2, stderr=subprocess.DEVNULL
                    )
                )
                // 1048576
            )
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") // 1048576
    except (AttributeError, OSError, subprocess.SubprocessError, ValueError):
        return 0


def profile_python(name, ctx, ram):
    ram = ram or 4096
    cap = max(32, min(1024, ram // 32))
    if name == "off":
        return {}
    if name == "basinkv":
        if ram < 15 * 1024:
            raise ValueError("BasinKV requires at least 15 GiB of usable system RAM")
        if not 512 <= ctx <= 524288:
            raise ValueError("BasinKV context must be between 512 and 524288 tokens")
        long = ctx > 32768
        large = ctx > 262144
        batch = 256 if long else 512
        plan = dict(
            cache_mib=0,
            batch_size=batch,
            ubatch_size=batch,
            cache_type_k="nvfp4",
            cache_type_v="nvfp4",
            flash_attn="on",
            gpu_layers=99,
            threads=6,
            load_mode="none",
            kv_host_mib=3072 if long else 256,
            moe_cache_mib=1024 if large else 2048 if long else 2800,
        )
        if long:
            plan.update(kv_hot_mib=64 if large else 16, prefill_min_tokens=32768)
        return plan
    if name == "memory":
        return dict(
            cache_mib=min(cap, 128),
            ubatch_size=min(256, ctx),
            cache_type_k="q8_0",
            cache_type_v="q8_0",
            flash_attn="on",
        )
    if name == "repeat":
        return dict(cache_mib=cap, spec_type="ngram-mod", n_match=8, n_min=2, n_max=8)
    if name == "prefill":
        return dict(
            cache_mib=cap,
            batch_size=min(ctx, 4096 if ram >= 16384 else 2048),
            ubatch_size=min(ctx, 2048 if ram >= 16384 else 512),
        )
    raise ValueError("Unsupported optimization profile")


OPTIMIZATIONS = ("repeat", "prefill", "memory", "basinkv")


def optimization_name(value):
    """Keep old single-profile settings and give equivalent combinations one residency key."""
    if value == "off" or value == []:
        return "off"
    parts = value.split("+") if isinstance(value, str) else value
    if not isinstance(parts, list) or not all(p in OPTIMIZATIONS for p in parts):
        raise ValueError("Choose N-gram drafting, Tuned prefill, Q8 KV cache or BasinKV.")
    if "memory" in parts and "basinkv" in parts:
        raise ValueError("Q8 KV cache and BasinKV use different cache formats. Choose one.")
    return "+".join(p for p in OPTIMIZATIONS if p in parts)


def profile(name, ctx, ram):
    parts = optimization_name(name).split("+")
    if "basinkv" in parts and len(parts) > 1:
        raise ValueError("The external CUDA BasinKV profile must run on its own.")
    plan = {}
    # Tuned prefill owns the batch sizes. Q8 keeps its smaller prompt-cache cap.
    for key in ("off", "repeat", "memory", "prefill", "basinkv"):
        if key not in parts:
            continue
        opts = json.loads(native.profile(key, ctx, ram)) if native else profile_python(key, ctx, ram)
        if "cache_mib" in plan:
            opts["cache_mib"] = min(plan["cache_mib"], opts["cache_mib"])
        plan.update(opts)
    return plan


def flags_python(backend, options):
    if options.get("optimization") == "basinkv":
        if backend != "cuda":
            raise ValueError("BasinKV requires a verified CUDA worker")
        flags = [
            "--parallel",
            "1",
            "--lazy-mode",
            "on",
            "--no-warmup",
            "--fit",
            "off",
            "--n-cpu-moe",
            "25",
            "-ot",
            r"blk\.25\.ffn_(up|down)_exps\.weight=CPU,per_layer_token_embd\.weight=CPU",
            "--moe-cache-cpu-share",
            "0",
        ]
        if "kv_hot_mib" in options:
            flags.append("--kv-unified")
    else:
        flags = ["--parallel", "2", "--cont-batching", "--kv-unified"]
    flags.extend(["-ngl", "0" if backend == "cpu" else str(options.get("gpu_layers", "auto"))])
    for key, flag in (
        ("threads", "-t"),
        ("batch_size", "-b"),
        ("ubatch_size", "-ub"),
        ("flash_attn", "-fa"),
        ("cache_type_k", "-ctk"),
        ("cache_type_v", "-ctv"),
        ("load_mode", "-lm"),
        ("rope_freq_base", "--rope-freq-base"),
        ("rope_freq_scale", "--rope-freq-scale"),
        ("cache_mib", "--cache-ram"),
        ("spec_type", "--spec-type"),
        ("n_match", "--spec-ngram-mod-n-match"),
        ("n_min", "--spec-ngram-mod-n-min"),
        ("n_max", "--spec-ngram-mod-n-max"),
        ("kv_host_mib", "--kv-host-mib"),
        ("kv_hot_mib", "--kv-hot-mib"),
        ("moe_cache_mib", "--moe-cache-mib"),
        ("prefill_min_tokens", "--prefill-min-tokens"),
    ):
        value = options.get(key)
        if value is not None:
            if type(value) not in (str, int, float) or isinstance(value, str) and value.startswith("-"):
                raise ValueError("Invalid native launch argument")
            flags.extend([flag, str(value)])
    for key, yes, no in (
        ("kv_offload", "-kvo", "-nkvo"),
        ("ctx_shift", "--context-shift", "--no-context-shift"),
    ):
        if key in options:
            flags.append(yes if options[key] else no)
    return flags


def native_flags(backend, options):
    return native.native_flags(backend, json.dumps(options)) if native else flags_python(backend, options)
