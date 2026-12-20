"""Translate OpenAI function tools at the chat template boundary. Never execute calls."""

import json
import re
import uuid

from .chat_format import THINK_PAIRS, _in_code

OPEN, CLOSE = "<tool_call>", "</tool_call>"


def _function(item):
    fn = item.get("function") if isinstance(item, dict) and item.get("type") == "function" else None
    if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"].strip():
        raise ValueError("Expected a function tool with a nonempty name")
    return fn


def tool_options(body):
    tools = body.get("tools")
    if tools is None:
        tools = []
    if not isinstance(tools, list):
        raise ValueError("tools must be an array of functions")
    names = set()
    for tool in tools:
        fn = _function(tool)
        if fn["name"] in names:
            raise ValueError("Duplicate tool name: " + fn["name"])
        names.add(fn["name"])
        schema = fn.get("parameters", {})
        if not isinstance(schema, dict) or not isinstance(schema.get("properties", {}), dict):
            raise ValueError("Function parameters must be a JSON schema object")
    choice = body.get("tool_choice", "auto")
    if isinstance(choice, dict):
        selected = _function(choice)["name"]
        if selected not in names:
            raise ValueError("tool_choice must name an advertised function")
        # Some native servers only implement the string form of tool_choice.
        tools = [t for t in tools if t["function"]["name"] == selected]
        choice = "required"
    elif choice not in ("none", "auto", "required", None):
        raise ValueError("Invalid tool_choice")
    if choice == "required" and not tools:
        raise ValueError("tool_choice requires at least one function")
    parallel = body.get("parallel_tool_calls")
    if parallel is not None and type(parallel) is not bool:
        raise ValueError("parallel_tool_calls must be a boolean")
    if not tools or choice == "none":
        return {}
    options = {"tools": tools}
    if body.get("tool_choice") is not None:
        options["tool_choice"] = choice
    if parallel is not None:
        options["parallel_tool_calls"] = parallel
    return options


def _arguments(value):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (ValueError, RecursionError) as error:
            raise ValueError("Function arguments must be a JSON object") from error
    if not isinstance(value, dict):
        raise ValueError("Function arguments must be a JSON object")
    return value


def messages_for_chat(messages, *, render=False, allow_images=False):
    """Keep OpenAI arguments serialized on the wire and give Jinja real mappings."""
    if not isinstance(messages, list) or not messages:
        raise ValueError("Expected text chat messages")
    turns = []
    for message in messages:
        role = message.get("role") if isinstance(message, dict) else None
        if role not in ("system", "developer", "user", "assistant", "tool"):
            raise ValueError("Expected text chat messages")
        text = message.get("content")
        if isinstance(text, list):
            if not all(
                isinstance(p, dict) and (
                    p.get("type") == "text" and isinstance(p.get("text"), str)
                    or allow_images and role == "user" and p.get("type") == "image_url"
                    and isinstance(p.get("image_url"), dict) and isinstance(p["image_url"].get("url"), str)
                    and p["image_url"]["url"].startswith(("data:image/png;base64,", "data:image/jpeg;base64,",
                                                        "data:image/webp;base64,", "data:image/gif;base64,"))
                )
                for p in text
            ):
                raise ValueError("This model runtime accepts text only, or the attachment format is unsupported.")
            if not any(p.get("type") == "image_url" for p in text):
                text = "".join(p["text"] for p in text)
        turn = {"role": "system" if role == "developer" else role}
        if isinstance(message.get("name"), str):
            turn["name"] = message["name"]
        if role == "assistant":
            for key in ("reasoning_content", "reasoning"):
                if message.get(key) is not None:
                    if not isinstance(message[key], str):
                        raise ValueError("Assistant reasoning must be text")
                    turn[key] = message[key]
            calls = message.get("tool_calls")
            if calls is not None and not isinstance(calls, list):
                raise ValueError("tool_calls must be an array")
            if calls:
                turn["tool_calls"] = []
                for call in calls:
                    fn = _function(call)
                    ident = call.get("id")
                    if not isinstance(ident, str) or not ident:
                        raise ValueError("Each tool call requires an id")
                    args = _arguments(fn.get("arguments"))
                    encoded = json.dumps(args, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                    turn["tool_calls"].append(
                        {
                            "id": ident,
                            "type": "function",
                            "function": {"name": fn["name"], "arguments": args if render else encoded},
                        }
                    )
                if text is None:
                    text = ""
        if role == "tool":
            ident = message.get("tool_call_id")
            if not isinstance(ident, str) or not ident:
                raise ValueError("Tool results require a tool_call_id")
            turn["tool_call_id"] = ident
        if not isinstance(text, str) and not (allow_images and isinstance(text, list)):
            raise ValueError("Expected text chat messages")
        turn["content"] = text
        turns.append(turn)
    return turns


def _types(schema):
    if not isinstance(schema, dict):
        return ()
    kind = schema.get("type")
    if isinstance(kind, str):
        return (kind,)
    if isinstance(kind, list):
        return kind
    return tuple(t for branch in schema.get("anyOf", []) for t in _types(branch))


def _parameter(text, schema):
    # Qwen writes strings literally, including leading zeros and multiline code.
    kinds = _types(schema)
    if not kinds or "string" in kinds:
        return text
    return json.loads(text)


def _parse(block, functions):
    """Recognize complete Qwen function/parameter blocks and Hermes JSON objects."""
    block = block.strip()
    if block.startswith("{"):
        data = json.loads(block)
        if not isinstance(data.get("name"), str) or data["name"] not in functions:
            raise ValueError("Unknown function")
        name, args = data["name"], _arguments(data.get("arguments", {}))
    else:
        header = re.match(r"<function=([^<>\n]+)>", block)
        if not header or header[1] not in functions or not block.endswith("</function>"):
            raise ValueError("Invalid function")
        name, args = header[1], {}
        rest = block[header.end() : -len("</function>")].strip()
        props = functions[name].get("properties", {})
        while rest:
            param = re.match(r"<parameter=([^<>\n]+)>", rest)
            if not param or param[1] in args:
                raise ValueError("Invalid parameter")
            value, end, rest = rest[param.end() :].partition("</parameter>")
            if not end or "<parameter=" in value:
                raise ValueError("Incomplete parameter")
            value = value.removeprefix("\n").removesuffix("\n")
            args[param[1]] = _parameter(value, props.get(param[1]))
            rest = rest.strip()
    schema = functions[name]
    if any(key not in args for key in schema.get("required", [])):
        raise ValueError("Missing required argument")
    if schema.get("additionalProperties") is False and args.keys() - schema.get("properties", {}).keys():
        raise ValueError("Unknown argument")
    # Catch common decoding errors. The client still owns full schema validation.
    types = {
        str: "string",
        int: "integer",
        float: "number",
        bool: "boolean",
        list: "array",
        dict: "object",
        type(None): "null",
    }
    for key, value in args.items():
        kinds = _types(schema.get("properties", {}).get(key))
        if kinds and types[type(value)] not in kinds and not (type(value) is int and "number" in kinds):
            raise ValueError("Invalid argument type")
    return {
        "name": name,
        "arguments": json.dumps(args, ensure_ascii=False, allow_nan=False, separators=(",", ":")),
    }


def _chunk(delta):
    return {"choices": [{"index": 0, "delta": delta, "finish_reason": None}]}


class ToolStream:
    """Stream ordinary text immediately, withholding only potential tool markup."""

    def __init__(self, tools, *, parallel=True):
        self.functions = {t["function"]["name"]: t["function"].get("parameters", {}) for t in tools}
        self.parallel = parallel
        self.content = ""
        self.pending = ""
        self.count = 0

    @property
    def done(self):
        return not self.parallel and self.count > 0

    def feed(self, chunk):
        if self.done:
            return
        delta = chunk["choices"][0]["delta"]
        if not self.functions or "content" not in delta:
            yield chunk
            return
        if chunk.get("thinking_prefix"):
            self.content += chunk["thinking_prefix"]
        self.pending += delta["content"]
        while self.pending and not self.done:
            if not self.pending.startswith(OPEN):
                start = self.pending.find("<")
                if start == 0:
                    if OPEN.startswith(self.pending):
                        return
                    start = self.pending.find("<", 1)
                if start == -1:
                    start = len(self.pending)
                text, self.pending = self.pending[:start], self.pending[start:]
                self.content += text
                yield _chunk({"content": text})
                continue
            end = self.pending.find(CLOSE, len(OPEN))
            if end == -1:
                return
            block, self.pending = self.pending[: end + len(CLOSE)], self.pending[end + len(CLOSE) :]
            try:
                # Some templates use ordinary tokens for thought boundaries.
                if _in_code(self.content) or any(
                    self.content.rfind(start) > self.content.rfind(end) for start, end in THINK_PAIRS
                ):
                    raise ValueError("Tool example inside code or reasoning")
                function = _parse(block[len(OPEN) : end], self.functions)
            except (ValueError, TypeError, RecursionError):
                self.content += block
                yield _chunk({"content": block})
                continue
            call = {
                "index": self.count,
                "id": "call_" + uuid.uuid4().hex,
                "type": "function",
                "function": function,
            }
            self.count += 1
            yield _chunk({"tool_calls": [call]})

    def finish(self):
        if self.pending and not self.done:
            yield _chunk({"content": self.pending})
