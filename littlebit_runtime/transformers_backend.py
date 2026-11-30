"""Local dense text generation using the installed Transformers auto registry."""
import json
from pathlib import Path


def load_model(path, device="cpu"):
    import torch
    from transformers import AutoModelForCausalLM
    from .model_discovery import checkpoint_reason, causal_model_types, complete_weights
    path = Path(path).resolve()
    config = json.loads((path / "config.json").read_text())
    reason = complete_weights(path) or checkpoint_reason(config, causal_model_types())
    if reason:
        raise ValueError(reason)
    # CPU float32 supports a wider set of operators; GPU uses the checkpoint dtype.
    model, info = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, trust_remote_code=False,
        dtype=torch.float32 if device == "cpu" else "auto", output_loading_info=True)
    if any(info.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError("Checkpoint weights do not match its architecture: " + str(info))
    model.to(device).eval()
    return model, config


def forward_tokens(model, input_ids, *, state=None):
    result = model(input_ids=input_ids, past_key_values=state, use_cache=True, return_dict=True)
    return result.logits, result.past_key_values
