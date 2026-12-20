"""Shared chat formatting and exact token traces for the local workers."""

import json
import re
import struct
from functools import lru_cache

from .modes import QWEN4


def raw_trace(tokenizer, prompt_ids, response_ids, *, protocol=None):
    options = dict(skip_special_tokens=False, clean_up_tokenization_spaces=False)
    result = {
        "prompt": tokenizer.decode(prompt_ids, **options),
        "response": tokenizer.decode(response_ids, **options),
        "prompt_token_ids": list(prompt_ids),
        "response_token_ids": list(response_ids),
    }
    if protocol:
        result["protocol"] = protocol
    return result


# Derive display and feature hints from the checkpoint. Never evaluate checkpoint
# templates in the gateway. The worker's tokenizer owns prompt rendering.
THINK_PAIRS = (
    ("<think>", "</think>"),
    ("<thinking>", "</thinking>"),
    ("<longcat_think>", "</longcat_think>"),
    ("<|think:start|>", "<|think:end|>"),
    ("<|open|>think<|sep|>", "<|close|>think<|sep|>"),
)
PROTOCOLS = {
    "chatml": "<|im_start|>",
    "llama": "<|start_header_id|>",
    "gemma": "<start_of_turn>",
    "turn": "<|turn>",
    "inst": "[INST]",
    "harmony": "<|channel|>",
    "channel": "<|channel>",
    "xtml": "<|open|>",
}
FEATURE_ARGS = {"enable_loop", "loop_passes", "enable_coconut", "latent_steps", "enable_littlebit"}


def default_template(value):
    if isinstance(value, list):
        value = next(
            (
                item.get("template")
                for item in value
                if isinstance(item, dict) and item.get("name") == "default"
            ),
            "",
        )
    if isinstance(value, dict):
        value = value.get("default")
    return value if isinstance(value, str) else ""


@lru_cache(maxsize=128)
def _read_template(path, inode, size, mtime):
    if path.suffix.lower() == ".gguf":
        import gguf

        field = gguf.GGUFReader(path).get_field("tokenizer.chat_template")
        return default_template(field.contents()) if field is not None else ""
    if path.suffix == ".jinja":
        return path.read_text(encoding="utf-8")
    data = json.loads(path.read_text(encoding="utf-8"))
    return default_template(data.get("chat_template")) if isinstance(data, dict) else ""


def model_template(model):
    path = model.path
    files = [path] if path.is_file() else [path / "chat_template.jinja", path / "tokenizer_config.json"]
    for source in files:
        if not source.is_file() or source.is_symlink():
            continue
        try:
            stat = source.stat()
            return _read_template(source, stat.st_ino, stat.st_size, stat.st_mtime_ns)
        except (
            ImportError,
            OSError,
            ValueError,
            TypeError,
            IndexError,
            KeyError,
            OverflowError,
            RecursionError,
            struct.error,
            AssertionError,
        ):
            continue
    return ""


@lru_cache(maxsize=128)
def template_names(template):
    """Read Jinja identifiers without executing the checkpoint's template."""
    if not template:
        return frozenset()
    try:
        from jinja2 import Environment, TemplateSyntaxError
    except ImportError:
        # A minimal GGUF-only installation may only have llama.cpp's renderer.
        return frozenset()
    try:
        return frozenset(value for _, kind, value in Environment().lex(template) if kind == "name")
    except TemplateSyntaxError:
        return frozenset()


def thinking_argument(template):
    names = template_names(template)
    if "enable_thinking" in names:
        return "enable_thinking"
    if "thinking" in names and re.search(r"{[%{]-?\s*(?:if\s+|set\s+)?thinking\b", template):
        return "thinking"
    return None


def display_profile(model):
    if model.backend.startswith("coconut-"):
        return {"protocols": ["assistant_json"], "thinking": [], "can_toggle_thinking": False}
    template = model_template(model)
    if not template:
        return None
    return {
        "protocols": [key for key, marker in PROTOCOLS.items() if marker in template],
        "thinking": [list(pair) for pair in THINK_PAIRS if any(tag in template for tag in pair)],
        "can_toggle_thinking": bool(thinking_argument(template)),
        **({"reasoning_efforts": ["off", "low", "high", "xhigh"]} if model.architecture in QWEN4 else {}),
    }


def template_options(model, plan, params, supplied=None):
    """Apply only the switches used by this model's own template."""
    if supplied is None:
        supplied = {}
    if not isinstance(supplied, dict):
        raise ValueError("chat_template_kwargs must be an object")
    template = model_template(model)
    options = {}
    # Only accept template options, never tokenizer, template or message overrides.
    for key, value in supplied.items():
        if key == "enable_thinking" or key == "preserve_thinking":
            if type(value) is not bool:
                raise ValueError(f"{key} must be a boolean")
        elif key == "reasoning_effort":
            if not isinstance(value, str):
                raise ValueError("reasoning_effort must be a string")
        elif key not in FEATURE_ARGS:
            raise ValueError(f"Unsupported chat template option: {key}")
        else:
            continue  # The active worker owns these values.
        options[key] = value
    for key in ("enable_thinking", "reasoning_effort"):
        if key in params:
            options.setdefault(key, params[key])
    if model.architecture in QWEN4:
        enabled = options.get("enable_thinking")
        effort = options.get("reasoning_effort", {None: "low", True: "high", False: "off"}[enabled])
        effort = {"none": "off", "minimal": "low", "medium": "low", "max": "xhigh"}.get(effort, effort)
        if effort not in ("off", "low", "high", "xhigh"):
            raise ValueError("Qwen4 reasoning_effort must be off, low, high or xhigh")
        if enabled is not None and enabled != (effort != "off"):
            raise ValueError("Conflicting enable_thinking and reasoning_effort settings")
        # MLX supplies enable_thinking=True when omitted, even with effort off.
        options.update(reasoning_effort=effort, enable_thinking=effort != "off")
    elif ("reasoning_effort" in options and thinking_argument(template)
          and "reasoning_effort" not in template_names(template)):
        options.setdefault("enable_thinking", options.pop("reasoning_effort") not in ("none", "off"))
    if "enable_thinking" in options and thinking_argument(template) == "thinking":
        options["thinking"] = options.pop("enable_thinking")
    switches = {}
    if plan and plan.passes > 1:
        switches.update(enable_loop=True, loop_passes=plan.passes)
    if plan and plan.latent_steps:
        switches.update(enable_coconut=True, latent_steps=plan.latent_steps)
    if model.littlebit:
        switches["enable_littlebit"] = True
    for key, value in switches.items():
        if key in template_names(template):
            options[key] = value
    return options


def template_messages(model, messages, *, allow_images=False):
    from .tool_calls import messages_for_chat

    template = model_template(model)
    key = (
        "reasoning"
        if (
            "reasoning_content" not in template
            and re.search(r"""['"]reasoning['"]|\.reasoning\b""", template)
            and not model.id.startswith("gguf/")
        )
        else "reasoning_content"
    )
    result = []
    for turn in messages_for_chat(messages, allow_images=allow_images):
        if turn["role"] == "assistant":
            thought = turn.pop("reasoning_content", turn.pop("reasoning", None))
            if thought:
                turn[key] = thought
        result.append(turn)
    return result


def _in_code(text):
    """Keep literal special tokens inside Markdown code examples."""
    fence = inline = ""
    for line in text.split("\n"):
        marker = re.match(r" {0,3}(`{3,}|~{3,})(.*)", line)
        if marker:
            ticks, rest = marker.groups()
            if not fence:
                fence, inline = ticks, ""
            elif ticks.startswith(fence) and not rest.strip():
                fence = ""
            continue
        if not fence:
            for ticks in re.findall(r"`+", line):
                if not inline or ticks == inline:
                    inline = "" if inline else ticks
    return bool(fence or inline)


class ReplyDecoder:
    """Keep special thinking boundaries that skip_special_tokens would erase."""

    def __init__(self, tokenizer, prompt, *, tools=False):
        self.tokenizer = tokenizer
        self.ids = []
        self.prefix = ""
        self.boundaries = [(0, "content")]
        self.markers = {}
        self.channels = {}
        self.thinking_prefix = None
        template = default_template(getattr(tokenizer, "chat_template", ""))
        if not template:
            return
        vocab = getattr(tokenizer, "get_added_vocab", lambda: {})()
        if tools:
            for marker in ("<tool_call>", "</tool_call>"):
                if marker in vocab:
                    self.channels[vocab[marker]] = marker
        tail = tokenizer.decode(
            prompt[-64:], skip_special_tokens=False, clean_up_tokenization_spaces=False
        ).rstrip()
        for opening, closing in THINK_PAIRS:
            if opening not in template and closing not in template:
                continue
            if opening in vocab and closing in vocab:
                self.markers[vocab[opening]] = (opening, "reasoning_content")
                self.markers[vocab[closing]] = (closing, "content")
                if tail.endswith(opening):
                    self.boundaries[0] = (0, "reasoning_content")
            elif tail.endswith(opening):
                self.thinking_prefix = opening
        for marker in ("<|channel>thought", "<|channel>analysis", "<|channel|>analysis<|message|>"):
            if tail.endswith(marker) and "<|channel" in template:
                self.thinking_prefix = marker
        # Multi-token channel protocols are parsed by the display layer.
        if any(key in template for key in ("<|channel", "<|open|>")):
            for symbol in (
                "<|channel>",
                "<channel|>",
                "<|channel|>",
                "<|message|>",
                "<|start|>",
                "<|end|>",
                "<|open|>",
                "<|close|>",
                "<|sep|>",
            ):
                if symbol in vocab:
                    self.channels[vocab[symbol]] = symbol

    def decode(self, ident):
        if ident in self.markers or ident in self.channels:
            if self.ids:
                self.prefix += self._text()
                self.ids.clear()
            if ident in self.markers:
                marker, field = self.markers[ident]
                if _in_code(self.prefix[self.boundaries[-1][0] :]):
                    self.prefix += marker
                else:
                    self.boundaries.append((len(self.prefix), field))
            else:
                self.prefix += self.channels[ident]
            return self.prefix
        self.ids.append(ident)
        return self.prefix + self._text()

    def _text(self):
        return self.tokenizer.decode(self.ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    def deltas(self, text, offset):
        # Stop-sequence holdback can straddle a transition between channels.
        for i, (start, field) in enumerate(self.boundaries):
            end = self.boundaries[i + 1][0] if i + 1 < len(self.boundaries) else len(text)
            part = text[max(start, offset) : end]
            if part:
                chunk = {"choices": [{"index": 0, "delta": {field: part}, "finish_reason": None}]}
                if self.thinking_prefix and offset == 0:
                    chunk["thinking_prefix"] = self.thinking_prefix
                yield chunk
