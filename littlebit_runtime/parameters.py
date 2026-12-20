"""Model parameter schemas, validation, context discovery, and persistent settings."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import struct
import threading
import time

from . import runtime_core

CACHE_TYPES = ("f16", "bf16", "f32", "q8_0", "q5_1", "q5_0", "q4_1", "q4_0", "iq4_nl", "f8_e4m3")
FLASH_ATTN_VALUES = ("auto", "on", "off")
LOAD_MODES = ("auto", "mmap", "mlock", "mmap+mlock", "none", "dio")
OVERFLOW_POLICIES = ("error", "truncate")
GPU_LAYER_MODES = ("auto", "all", "max")

LOAD_KEYS = frozenset({
    "inference_mode", "loop_passes", "latent_steps", "optimization",
    "context_length",
    "gpu_layers",
    "threads",
    "batch_size",
    "ubatch_size",
    "flash_attn",
    "kv_offload",
    "cache_type_k",
    "cache_type_v",
    "kv_bits",
    "load_mode",
    "rope_freq_base",
    "rope_freq_scale",
    "ctx_shift",
    "use_ssd",
    "ram_budget_gb",
})

GENERATION_KEYS = frozenset({
    "system_prompt",
    "max_input_tokens",
    "overflow_policy",
    "max_tokens",
    "n_keep",
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "typical_p",
    "repeat_penalty",
    "repeat_last_n",
    "presence_penalty",
    "frequency_penalty",
    "dry_multiplier",
    "dry_base",
    "dry_allowed_length",
    "dry_penalty_last_n",
    "xtc_probability",
    "xtc_threshold",
    "mirostat",
    "mirostat_tau",
    "mirostat_eta",
    "seed",
    "stop",
    "enable_thinking",
    "reasoning_effort",
})

ALL_PARAM_KEYS = LOAD_KEYS | GENERATION_KEYS
VARIANT_KEYS = frozenset({"inference_mode", "loop_passes", "latent_steps"})


def editor_params(params, *, preset=False):
    """Ignore legacy feature overrides without losing unrelated saved settings."""
    if not isinstance(params, dict):
        raise ValueError("Expected a parameter object")
    return {key: val for key, val in params.items()
            if key not in VARIANT_KEYS and not (preset and key == "optimization")}

DEFAULT_PARAMS = {
    "overflow_policy": "error",
    "max_tokens": 512,
    "temperature": 0.7,
    "top_p": 0.95,
    "top_k": 40,
    "min_p": 0.05,
    "typical_p": 1.0,
    "repeat_penalty": 1.0,
    "repeat_last_n": 64,
    "presence_penalty": 0.0,
    "frequency_penalty": 0.0,
    "dry_multiplier": 0.0,
    "dry_base": 1.75,
    "dry_allowed_length": 2,
    "dry_penalty_last_n": 64,
    "xtc_probability": 0.0,
    "xtc_threshold": 0.1,
    "mirostat": 0,
    "mirostat_tau": 5.0,
    "mirostat_eta": 0.1,
    "seed": -1,
}


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_num(value) -> bool:
    try:
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    except OverflowError:
        return False


def _require_int(name: str, value, *, minimum: int | None = None, maximum: int | None = None) -> int:
    if not _is_int(value):
        raise ValueError(f"{name} must be an integer")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be at most {maximum}")
    return int(value)


def _require_float(name: str, value, *, minimum: float | None = None, maximum: float | None = None,
                   exclusive_min: float | None = None) -> float:
    if not _is_num(value):
        raise ValueError(f"{name} must be a finite number")
    result = float(value)
    if exclusive_min is not None and result <= exclusive_min:
        raise ValueError(f"{name} must be greater than {exclusive_min}")
    if minimum is not None and result < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    if maximum is not None and result > maximum:
        raise ValueError(f"{name} must be at most {maximum}")
    return result


def _require_bool(name: str, value) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be true or false")
    return value


def _require_choice(name: str, value, choices: tuple[str, ...]) -> str:
    if not isinstance(value, str) or value not in choices:
        raise ValueError(f"{name} must be one of: {', '.join(choices)}")
    return value


def normalize_stop_sequences(value) -> list[str]:
    if isinstance(value, str):
        items = [value] if value else []
    elif isinstance(value, list) and all(isinstance(item, str) for item in value):
        items = [item for item in value if item]
    else:
        raise ValueError("stop must be a string or list of strings")
    if len(items) > 16:
        raise ValueError("stop accepts at most 16 sequences")
    return items


def validate_param_value(key: str, value):
    """Validate and normalize a single parameter value. `None` clears the override."""
    if key not in ALL_PARAM_KEYS:
        raise ValueError(f"Unknown parameter: {key}")
    if value is None:
        return None
    if key == "inference_mode":
        return _require_choice(key, value, ("off", "loop", "coconut", "both"))
    if key == "loop_passes":
        return _require_int(key, value, minimum=2, maximum=8)
    if key == "latent_steps":
        return _require_int(key, value, minimum=1, maximum=16)
    if key == "optimization":
        return runtime_core.optimization_name(value)
    if key == "threads":
        return _require_int(key, value, minimum=1, maximum=1024)
    if key in ("context_length", "batch_size", "ubatch_size", "max_input_tokens"):
        return _require_int(key, value, minimum=1, maximum=2**31 - 1)
    if key == "gpu_layers":
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered in GPU_LAYER_MODES:
                return "auto" if lowered in ("all", "max") else lowered
            if lowered.isdigit():
                return _require_int(key, int(lowered), maximum=2**31 - 1)
            raise ValueError("gpu_layers must be 'auto' or a nonnegative integer")
        return _require_int(key, value, minimum=0, maximum=2**31 - 1)
    if key == "flash_attn":
        if isinstance(value, bool):
            return "on" if value else "off"
        return _require_choice(key, value, FLASH_ATTN_VALUES)
    if key in ("kv_offload", "ctx_shift", "use_ssd", "enable_thinking"):
        return _require_bool(key, value)
    if key == "reasoning_effort":
        return _require_choice(key, value, ("none", "off", "minimal", "low", "medium", "high", "xhigh", "max"))
    if key in ("cache_type_k", "cache_type_v"):
        return _require_choice(key, value, CACHE_TYPES)
    if key == "kv_bits":
        return _require_int(key, value, minimum=2, maximum=16)
    if key == "load_mode":
        return _require_choice(key, value, LOAD_MODES)
    if key in ("rope_freq_base", "rope_freq_scale"):
        return _require_float(key, value, exclusive_min=0.0)
    if key == "ram_budget_gb":
        return _require_float(key, value, minimum=2.0, maximum=1024.0)
    if key == "system_prompt":
        if not isinstance(value, str):
            raise ValueError("system_prompt must be a string")
        return value
    if key == "overflow_policy":
        return _require_choice(key, value, OVERFLOW_POLICIES)
    if key == "max_tokens":
        if not _is_int(value) or (value != -1 and value < 1):
            raise ValueError("max_tokens must be -1 or a positive integer")
        return _require_int(key, value, maximum=2**31 - 1)
    if key in ("n_keep", "repeat_last_n", "seed"):
        return _require_int(key, value, minimum=-1)
    if key in ("top_k", "dry_allowed_length", "dry_penalty_last_n"):
        return _require_int(key, value, minimum=0)
    if key == "mirostat":
        return _require_int(key, value, minimum=0, maximum=2)
    if key in ("temperature", "repeat_penalty", "dry_multiplier", "mirostat_tau", "mirostat_eta"):
        return _require_float(key, value, minimum=0.0)
    if key == "dry_base":
        return _require_float(key, value, exclusive_min=0.0)
    if key in ("top_p", "min_p", "xtc_probability", "xtc_threshold"):
        return _require_float(key, value, minimum=0.0, maximum=1.0)
    if key == "typical_p":
        return _require_float(key, value, exclusive_min=0.0, maximum=1.0)
    if key in ("presence_penalty", "frequency_penalty"):
        return _require_float(key, value, minimum=-2.0, maximum=2.0)
    if key == "stop":
        return normalize_stop_sequences(value)
    raise ValueError(f"Unhandled parameter: {key}")


def validate_params(params: dict | None, *, allow_none: bool = True, allowed_keys=ALL_PARAM_KEYS) -> dict:
    if params is None:
        return {}
    if not isinstance(params, dict):
        raise ValueError("params must be a JSON object")
    cleaned = {}
    for key, raw in params.items():
        if key not in allowed_keys:
            raise ValueError(f"Unknown parameter: {key}")
        if raw is None:
            if allow_none:
                cleaned[key] = None
            continue
        cleaned[key] = validate_param_value(key, raw)
    return cleaned


def compact_params(params: dict | None) -> dict:
    """Validate parameters and drop keys whose value is None (or empty stop/system_prompt? keep explicit strings)."""
    validated = validate_params(params, allow_none=True)
    return {k: v for k, v in validated.items() if v is not None}


def split_load_options(params: dict | None, default_ctx: int) -> tuple[int, bool, float | None, dict]:
    """Return `(effective_ctx, use_ssd, ram_budget_gb, extra_load_options)`."""
    if not params:
        return default_ctx, False, None, {}
    use_ssd = bool(params.get("use_ssd", False))
    ram_budget_gb = params.get("ram_budget_gb") if use_ssd else None
    effective_ctx = params.get("context_length") or default_ctx
    extra = {}
    for key in sorted(LOAD_KEYS - {"context_length", "use_ssd", "ram_budget_gb"}):
        value = params.get(key)
        if value is None:
            continue
        extra[key] = runtime_core.optimization_name(value) if key == "optimization" else value
    return effective_ctx, use_ssd, ram_budget_gb, extra


def request_defaults(saved: dict | None, body: dict) -> dict:
    """Resolve equivalent client controls before inheriting per-model defaults."""
    defaults = dict(saved or {})
    nested = body.get("chat_template_kwargs")
    if not isinstance(nested, dict):
        nested = {}
    if any(body.get(k) is not None or nested.get(k) is not None for k in ("enable_thinking", "reasoning_effort")):
        defaults.pop("reasoning_effort", None)
        defaults.pop("enable_thinking", None)
    if body.get("max_completion_tokens") is not None:
        defaults.pop("max_tokens", None)
    return defaults


def merge_chat_and_request(saved: dict | None, body: dict) -> dict:
    """Merge per-model saved settings with an explicit request body (request wins)."""
    merged = request_defaults(saved, body)
    for key in ALL_PARAM_KEYS:
        if key in body and body[key] is not None:
            merged[key] = validate_param_value(key, body[key])
        elif key in body and body[key] is None:
            merged.pop(key, None)
    return compact_params(merged)


def validate_preset_name(name: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Preset name is required")
    cleaned = " ".join(name.strip().split())
    if len(cleaned) > 80:
        raise ValueError("Preset name must be at most 80 characters")
    return cleaned


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return slug or "preset"


def native_context_length(path: Path) -> int | None:
    """Best-effort native context window extraction for GGUF files and model directories."""
    target = Path(path)
    if target.is_file() and target.suffix == ".gguf":
        return _read_gguf_context_length(target)
    if target.is_dir():
        for filename in ("config.json", "params.json"):
            cfg_path = target / filename
            if cfg_path.is_file():
                try:
                    data = json.loads(cfg_path.read_text(encoding="utf-8"))
                except (OSError, ValueError, RecursionError):
                    continue
                if isinstance(data, dict):
                    for candidate in _extract_config_contexts(data):
                        if candidate is not None:
                            return candidate
        tok_cfg = target / "tokenizer_config.json"
        if tok_cfg.is_file():
            try:
                tok = json.loads(tok_cfg.read_text(encoding="utf-8"))
            except (OSError, ValueError, RecursionError):
                tok = None
            if isinstance(tok, dict):
                max_len = tok.get("model_max_length")
                if _is_int(max_len) and 1 <= max_len < 100_000_000:
                    return max_len
    return None


def _extract_config_contexts(data: dict):
    for key in ("max_position_embeddings", "n_positions", "max_seq_len", "seq_len", "context_length"):
        val = data.get(key)
        if _is_int(val) and 1 <= val < 100_000_000:
            yield val
    for subkey in ("text_config", "llm_config", "language_config", "model_config"):
        sub = data.get(subkey)
        if isinstance(sub, dict):
            yield from _extract_config_contexts(sub)


def _read_gguf_context_length(path: Path) -> int | None:
    scalar_sizes = {
        0: 1,   # uint8
        1: 1,   # int8
        2: 2,   # uint16
        3: 2,   # int16
        4: 4,   # uint32
        5: 4,   # int32
        6: 4,   # float32
        7: 1,   # bool
        10: 8,  # uint64
        11: 8,  # int64
        12: 8,  # float64
    }

    def read_u32(fh):
        raw = fh.read(4)
        if len(raw) < 4:
            raise EOFError
        return struct.unpack("<I", raw)[0]

    def read_u64(fh):
        raw = fh.read(8)
        if len(raw) < 8:
            raise EOFError
        return struct.unpack("<Q", raw)[0]

    def read_str(fh, v1=False):
        length = read_u32(fh) if v1 else read_u64(fh)
        if length > 16 * 1024 * 1024:
            raise ValueError("string too long")
        data = fh.read(length)
        if len(data) < length:
            raise EOFError
        return data.decode("utf-8", errors="replace")

    def skip_value(fh, vtype, v1=False):
        if vtype in scalar_sizes:
            fh.seek(scalar_sizes[vtype], os.SEEK_CUR)
            return
        if vtype == 8:  # string
            length = read_u32(fh) if v1 else read_u64(fh)
            fh.seek(length, os.SEEK_CUR)
            return
        if vtype == 9:  # array
            elem_type = read_u32(fh)
            count = read_u32(fh) if v1 else read_u64(fh)
            if elem_type in scalar_sizes:
                fh.seek(scalar_sizes[elem_type] * count, os.SEEK_CUR)
            else:
                for _ in range(count):
                    skip_value(fh, elem_type, v1=v1)
            return
        raise ValueError(f"Unsupported GGUF type {vtype}")

    def read_int_value(fh, vtype) -> int | None:
        fmt_map = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 10: "<Q", 11: "<q"}
        fmt = fmt_map.get(vtype)
        if not fmt:
            return None
        size = struct.calcsize(fmt)
        raw = fh.read(size)
        if len(raw) < size:
            raise EOFError
        return int(struct.unpack(fmt, raw)[0])

    try:
        with open(path, "rb") as fh:
            if fh.read(4) != b"GGUF":
                return None
            version = read_u32(fh)
            if version not in (1, 2, 3):
                return None
            v1 = version == 1
            _tensor_count = read_u32(fh) if v1 else read_u64(fh)
            kv_count = read_u32(fh) if v1 else read_u64(fh)
            arch = None
            fallback = None
            for _ in range(min(kv_count, 4096)):
                key = read_str(fh, v1=v1)
                vtype = read_u32(fh)
                if key == "general.architecture" and vtype == 8:
                    arch = read_str(fh, v1=v1)
                elif key.endswith(".context_length"):
                    val = read_int_value(fh, vtype)
                    if val is None:
                        skip_value(fh, vtype, v1=v1)
                    elif arch and key == f"{arch}.context_length":
                        return val if val > 0 else None
                    elif fallback is None and val > 0:
                        fallback = val
                else:
                    skip_value(fh, vtype, v1=v1)
            return fallback
    except (OSError, EOFError, ValueError, struct.error):
        return None


def truncate_messages(messages: list[dict], count_tokens, limit: int) -> tuple[list[dict], bool, int]:
    """Keep leading system/developer prompts and drop oldest conversation turns until tokens <= limit.

    Returns `(kept_messages, was_truncated, token_count)`.
    Raises `ValueError` if even the system prefix plus latest message exceeds `limit`.
    """
    if limit < 1:
        raise ValueError("max_input_tokens must be positive")
    initial_tokens = count_tokens(messages)
    if initial_tokens <= limit:
        return list(messages), False, initial_tokens

    split = 0
    while split < len(messages) and messages[split].get("role") in ("system", "developer"):
        split += 1
    prefix = list(messages[:split])
    tail = list(messages[split:])

    if not tail:
        raise ValueError(
            f"Prompt exceeds max_input_tokens ({initial_tokens} > {limit}) with only system messages present."
        )

    # Try dropping oldest turns from tail while keeping at least tail[-1], avoiding
    # leaving an orphan leading assistant message before a user turn.
    smallest_tokens = None
    for start in range(1, len(tail)):
        # A user request, its calls and all their results form one agent turn.
        if tail[start]["role"] == "tool" or tail[start].get("tool_calls"):
            continue
        if (
            tail[start].get("role") == "assistant"
            and start < len(tail) - 1
            and any(m.get("role") == "user" for m in tail[start + 1:])
        ):
            continue
        candidate = prefix + tail[start:]
        tokens = count_tokens(candidate)
        if tokens <= limit:
            return candidate, True, tokens
        if start == len(tail) - 1:
            smallest_tokens = tokens

    if tail[-1]["role"] == "tool" or tail[-1].get("tool_calls"):
        raise ValueError("The latest tool exchange exceeds max_input_tokens. Shorten the tool result or raise the limit.")
    if smallest_tokens is None:
        smallest_tokens = count_tokens(prefix + [tail[-1]])
    raise ValueError(
        f"Current message still exceeds max_input_tokens ({smallest_tokens} > {limit}) "
        f"even after dropping earlier turns; raise max_input_tokens or shorten the prompt."
    )


def translate_generation_payload(params: dict, *, backend: str, context_length: int | None = None,
                                 prompt_tokens: int | None = None) -> dict:
    """Translate normalized generation settings into backend-compatible chat completion fields."""
    if runtime_core.native:
        return runtime_core.native.generation(params, backend, context_length, prompt_tokens)
    return _generation_python(params, backend, context_length, prompt_tokens)


def _generation_python(params, backend, context_length, prompt_tokens):
    out = {}
    max_tokens = params.get("max_tokens")
    if max_tokens is not None:
        if backend == "mlx" and max_tokens == -1:
            if context_length is not None and prompt_tokens is not None:
                out["max_tokens"] = max(1, context_length - prompt_tokens)
            elif context_length is not None:
                out["max_tokens"] = max(1, context_length)
            else:
                out["max_tokens"] = 4096
        else:
            out["max_tokens"] = max_tokens

    seed = params.get("seed")
    if seed is not None:
        if backend == "mlx":
            if seed >= 0:
                out["seed"] = seed
        else:
            out["seed"] = seed

    if "temperature" in params:
        out["temperature"] = params["temperature"]
    if "top_p" in params:
        out["top_p"] = params["top_p"]
    if "top_k" in params:
        out["top_k"] = params["top_k"]
    if "min_p" in params:
        out["min_p"] = params["min_p"]
    if "stop" in params and params["stop"]:
        out["stop"] = list(params["stop"])

    repeat_penalty = params.get("repeat_penalty")
    repeat_last_n = params.get("repeat_last_n")
    presence = params.get("presence_penalty")
    frequency = params.get("frequency_penalty")

    if backend == "mlx":
        # Avoid mlx_lm repetition_penalty slicing bug when penalty == 1.0 or context_size == 0.
        if repeat_penalty is not None and repeat_penalty != 1.0 and repeat_last_n != 0:
            out["repetition_penalty"] = float(repeat_penalty)
            if repeat_last_n is not None and repeat_last_n > 0:
                out["repetition_context_size"] = int(repeat_last_n)
        if presence is not None and presence != 0.0:
            out["presence_penalty"] = float(presence)
            if repeat_last_n is not None and repeat_last_n > 0:
                out["presence_context_size"] = int(repeat_last_n)
        if frequency is not None and frequency != 0.0:
            out["frequency_penalty"] = float(frequency)
            if repeat_last_n is not None and repeat_last_n > 0:
                out["frequency_context_size"] = int(repeat_last_n)
        xtc_p = params.get("xtc_probability")
        xtc_t = params.get("xtc_threshold")
        if xtc_p is not None and xtc_p > 0:
            out["xtc_probability"] = float(xtc_p)
        if xtc_t is not None and xtc_p is not None and xtc_p > 0:
            out["xtc_threshold"] = float(xtc_t)
    elif backend in ("torch", "hf", "coconut"):
        for key in ("repeat_penalty", "repeat_last_n", "presence_penalty", "frequency_penalty"):
            if key in params:
                out[key] = params[key]
    else:
        # Native llama-server / InferSSD supports the full llama.cpp sampling suite.
        for key in (
            "n_keep", "typical_p", "repeat_penalty", "repeat_last_n",
            "presence_penalty", "frequency_penalty",
            "dry_multiplier", "dry_base", "dry_allowed_length", "dry_penalty_last_n",
            "xtc_probability", "xtc_threshold",
            "mirostat", "mirostat_tau", "mirostat_eta",
        ):
            if key not in params:
                continue
            val = params[key]
            # llama-server HTTP schema rejects repeat_last_n < 0, while -1 means full context in UI/reference.
            if key in ("repeat_last_n", "dry_penalty_last_n") and val == -1:
                if context_length is not None:
                    out[key] = int(context_length)
            else:
                out[key] = val

    if "enable_thinking" in params:
        out["chat_template_kwargs"] = {"enable_thinking": bool(params["enable_thinking"])}

    return out


class SettingsStore:
    """Persistent per-model settings (Chat & Server) and named parameter presets."""

    FILENAME = ".lmengine-settings.json"

    def __init__(self, directory: str | Path):
        self.directory = Path(directory).resolve()
        self.path = self.directory / self.FILENAME
        self._lock = threading.RLock()
        self._data = self._load()

    def _empty(self) -> dict:
        return {"version": 1, "chat_models": {}, "server_models": {}, "presets": {}}

    def _load(self) -> dict:
        if not self.path.exists():
            return self._empty()
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Failed to read {self.path.name}: {exc}") from exc
        if not isinstance(raw, dict):
            return self._empty()
        data = self._empty()
        for bucket in ("chat_models", "server_models"):
            section = raw.get(bucket) or {}
            if isinstance(section, dict):
                for model_id, cfg in section.items():
                    if isinstance(model_id, str) and isinstance(cfg, dict):
                        try:
                            data[bucket][model_id] = compact_params(editor_params(cfg))
                        except ValueError:
                            continue
        presets = raw.get("presets") or {}
        if isinstance(presets, dict):
            for preset_id, entry in presets.items():
                if not isinstance(preset_id, str) or not isinstance(entry, dict):
                    continue
                try:
                    name = validate_preset_name(entry.get("name", preset_id))
                    params = compact_params(editor_params(entry.get("params") or {}, preset=True))
                except ValueError:
                    continue
                data["presets"][preset_id] = {
                    "id": preset_id,
                    "name": name,
                    "params": params,
                    "updated_at": float(entry.get("updated_at") or time.time()),
                }
        return data

    def _save(self) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f".{self.path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(self._data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, self.path)

    def _bucket_name(self, scope: str) -> str:
        if scope == "chat":
            return "chat_models"
        if scope == "server":
            return "server_models"
        raise ValueError("scope must be 'chat' or 'server'")

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "chat_models": {k: dict(v) for k, v in self._data["chat_models"].items()},
                "server_models": {k: dict(v) for k, v in self._data["server_models"].items()},
                "presets": {
                    k: {"id": v["id"], "name": v["name"], "params": dict(v["params"]), "updated_at": v["updated_at"]}
                    for k, v in self._data["presets"].items()
                },
                "defaults": dict(DEFAULT_PARAMS),
                "choices": {
                    "cache_types": list(CACHE_TYPES),
                    "flash_attn": list(FLASH_ATTN_VALUES),
                    "load_modes": list(LOAD_MODES),
                    "overflow_policies": list(OVERFLOW_POLICIES),
                },
            }

    def get_model_params(self, scope: str, model_id: str) -> dict:
        bucket = self._bucket_name(scope)
        with self._lock:
            return dict(self._data[bucket].get(model_id, {}))

    def inherit_generation(self, source_id, output_id):
        """Initialize each scope independently, without carrying hardware or mode overrides."""
        with self._lock:
            changed = False
            for name in ("chat_models", "server_models"):
                bucket = self._data[name]
                if output_id in bucket:
                    continue
                cfg = {k: v for k, v in bucket.get(source_id, {}).items() if k in GENERATION_KEYS}
                if cfg:
                    bucket[output_id] = cfg
                    changed = True
            if changed:
                self._save()

    def set_model_params(self, scope: str, model_id: str, params: dict, *, replace: bool = False) -> dict:
        if not isinstance(model_id, str) or not model_id:
            raise ValueError("model must be a non-empty string")
        bucket = self._bucket_name(scope)
        validated = validate_params(editor_params(params), allow_none=True)
        with self._lock:
            current = {} if replace else dict(self._data[bucket].get(model_id, {}))
            for key, value in validated.items():
                if value is None:
                    current.pop(key, None)
                else:
                    current[key] = value
            if current:
                self._data[bucket][model_id] = current
            else:
                self._data[bucket].pop(model_id, None)
            self._save()
            return dict(current)

    def reset_model_params(self, scope: str, model_id: str) -> dict:
        return self.set_model_params(scope, model_id, {}, replace=True)

    def save_preset(self, name: str, params: dict, *, preset_id: str | None = None) -> dict:
        clean_name = validate_preset_name(name)
        clean_params = compact_params(editor_params(params, preset=True))
        with self._lock:
            target_id = preset_id if preset_id and preset_id in self._data["presets"] else None
            if target_id is None:
                # Match existing preset by case-insensitive name so re-saving updates in place.
                lowered = clean_name.lower()
                for existing_id, existing in self._data["presets"].items():
                    if existing["name"].lower() == lowered:
                        target_id = existing_id
                        break
            if target_id is None:
                base = _slugify(clean_name)
                target_id = base
                suffix = 2
                while target_id in self._data["presets"]:
                    target_id = f"{base}-{suffix}"
                    suffix += 1
            entry = {
                "id": target_id,
                "name": clean_name,
                "params": clean_params,
                "updated_at": time.time(),
            }
            self._data["presets"][target_id] = entry
            self._save()
            return {"id": entry["id"], "name": entry["name"], "params": dict(clean_params),
                    "updated_at": entry["updated_at"]}

    def delete_preset(self, preset_id: str) -> dict:
        if not isinstance(preset_id, str) or not preset_id:
            raise ValueError("preset_id is required")
        with self._lock:
            if preset_id not in self._data["presets"]:
                raise KeyError(f"Unknown preset: {preset_id}")
            removed = self._data["presets"].pop(preset_id)
            self._save()
            return removed

    def apply_preset(self, preset_id: str, scope: str, model_id: str) -> dict:
        if not isinstance(preset_id, str) or not preset_id:
            raise ValueError("preset_id is required")
        with self._lock:
            preset = self._data["presets"].get(preset_id)
            if preset is None:
                raise KeyError(f"Unknown preset: {preset_id}")
            params = dict(preset["params"])
            previous = self.get_model_params(scope, model_id)
            if "optimization" in previous:
                params["optimization"] = previous["optimization"]
            return self.set_model_params(scope, model_id, params, replace=True)
