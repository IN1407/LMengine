"""Depth recurrence and markerless continuous thought for ordinary decoder weights."""

from __future__ import annotations

from dataclasses import dataclass
import os

from . import runtime_core
from .parameters import validate_param_value

ARCHITECTURES = {"llama", "qwen2", "qwen3", "gpt2"}
MODES = ("off", "loop", "coconut", "both")


@dataclass(frozen=True)
class InferencePlan:
    mode: str = "off"
    passes: int = 1
    latent_steps: int = 0

    @classmethod
    def parse(cls, options):
        mode = validate_param_value("inference_mode", options.get("inference_mode", "off"))
        if mode is None:
            raise ValueError("Expected an inference mode")
        passes = validate_param_value("loop_passes", options.get("loop_passes", 2))
        steps = validate_param_value("latent_steps", options.get("latent_steps", 1))
        if passes is None or steps is None:
            raise ValueError("Expected positive pass and step counts")
        if runtime_core.native:
            passes, steps = runtime_core.native.plan(mode, passes, steps)
        else:
            passes = passes if mode in ("loop", "both") else 1
            steps = steps if mode in ("coconut", "both") else 0
        return cls(mode, passes, steps)

    def describe(self):
        return {
            "mode": self.mode,
            "passes": self.passes,
            "latent_steps": self.latent_steps,
            "experimental": self.mode != "off",
        }

    def args(self):
        return [
            "--inference-mode",
            self.mode,
            "--loop-passes",
            str(max(2, self.passes)),
            "--latent-steps",
            str(max(1, self.latent_steps)),
        ]


def unsupported_reason(model):
    if not model.available:
        return model.reason or "This model is unavailable."
    if model.backend.startswith("coconut-"):
        return "This checkpoint already runs its trained Coconut adapter."
    if model.architecture not in ARCHITECTURES:
        return "Experimental passes support Llama, Qwen2, Qwen3 and GPT-2."
    if model.id.startswith("gguf/"):
        from .cli import native_binary

        if os.getenv("LMENGINE_DISABLE_RUST") == "1":
            return "GGUF experimental passes are disabled by LMENGINE_DISABLE_RUST=1."
        if not native_binary(model.backend, "lmengine-gguf").is_file():
            return f"Build the Rust worker with bin/lmengine build-rust --backend {model.backend}."
    elif not (model.backend.startswith("hf-") or model.backend == "mlx"):
        return "This worker has its own model-specific state."
    return None


def validate_load(model, options, use_ssd):
    plan = InferencePlan.parse(options)
    profile = options.get("optimization", "off")
    if plan.mode != "off":
        reason = unsupported_reason(model)
        if reason:
            raise ValueError(reason)
        if use_ssd or profile != "off":
            raise ValueError(
                "Switch off SSD offload and GGUF optimization profiles before using experimental passes."
            )
        if model.id.startswith("gguf/") and not 2 <= options.get("context_length", 4096) <= 1048576:
            raise ValueError("Experimental GGUF context_length must be between 2 and 1048576.")
        if model.id.startswith("gguf/") and (
            any(options.get(k, "f16") != "f16" for k in ("cache_type_k", "cache_type_v"))
            or options.get("ctx_shift") is True
        ):
            raise ValueError(
                "Experimental GGUF passes require the default F16 KV cache and no context shifting."
            )
        if model.backend == "mlx" and options.get("kv_bits") is not None:
            raise ValueError("Experimental MLX passes require full precision KV caches.")
    if profile != "off" and (use_ssd or not model.id.startswith("gguf/")):
        raise ValueError("Optimization profiles require a native GGUF worker without SSD offload.")
    if profile == "basinkv":
        from . import betelgeuse

        betelgeuse.verify(model, options)
    if profile == "memory" and options.get("flash_attn") == "off":
        raise ValueError("The lower-memory profile needs Flash Attention. Clear the manual override first.")
    if profile == "memory" and any(
        options.get(k, "q8_0") != "q8_0" for k in ("cache_type_k", "cache_type_v")
    ):
        raise ValueError("Clear the manual key and value cache overrides before selecting Q8 KV cache.")
    return plan


class RecurrentTransformer:
    """Weights are shared. Every pass owns KV state at the same token positions."""

    def __init__(self, plan):
        self.plan = plan

    def forward_tokens(self, model, input_ids, *, state=None):
        if model.config.model_type not in ARCHITECTURES:
            raise ValueError("Unsupported decoder for experimental inference")
        fresh = state is None
        caches = [None] * self.plan.passes if fresh else state
        x = model.get_input_embeddings()(input_ids)
        for step in range(1 + (self.plan.latent_steps if fresh else 0)):
            if step:
                x = x[:, -1:, :]
            for i in range(self.plan.passes):
                result = model.base_model(
                    inputs_embeds=x, past_key_values=caches[i], use_cache=True, return_dict=True
                )
                x, caches[i] = result.last_hidden_state, result.past_key_values
                if caches[i] is None:
                    raise ValueError("Decoder did not return a KV cache")
        return model.get_output_embeddings()(x[:, -1:, :]), caches
