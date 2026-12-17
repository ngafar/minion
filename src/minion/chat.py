from __future__ import annotations

import http.client
import json
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from typing import Mapping, Protocol

from minion.catalog import Catalog
from minion.harness import HarnessCall
from minion.history import Usage
from minion.loop import Call, Message, ModelError, ModelTurn, Saved, parse_call, tool_name


def _schema(name: str, *fields: str, optional: bool = False, description: str | None = None):
    function = {
        "name": name,
        "parameters": {
            "type": "object",
            "properties": {field: {"type": "string"} for field in fields},
            "required": [] if optional else list(fields),
        },
    }
    if description is not None:
        function["description"] = description
    return {"type": "function", "function": function}


_TOOLS = [
    _schema("read", "path"),
    _schema("edit", "path", "old", "new"),
    _schema("exec", "command"),
    _schema("source", "path"),
    {
        "type": "function",
        "function": {
            "name": "history",
            "parameters": {
                "type": "object",
                "properties": {
                    "run_id": {"type": "string"},
                    "limit": {"type": "integer"},
                    "offset": {"type": "integer"},
                },
                "required": [],
            },
        },
    },
    _schema("save_tool", "name", "description", "command"),
    _schema("save_skill", "name", "body"),
    _schema("skill", "name", optional=True),
]


_HARNESS = {
    "type": "function",
    "function": {
        "name": "harness-policy",
        "description": "Inspect, test a complete replacement policy, activate its tested revision, rollback or reset.",
        "parameters": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["inspect", "test", "activate", "rollback", "reset"]},
                "revision": {"type": "string", "description": "Required only for activate."},
                "policy": {
                    "type": "object",
                    "description": "Required only for test. Zero retains all turns or all tool text.",
                    "properties": {
                        "instructions": {"type": "string", "maxLength": 4096},
                        "recent_turns": {"type": "integer", "minimum": 0, "maximum": 128},
                        "tool_chars": {"type": "integer", "description": "0 or 256 to 65536"},
                        "routing": {
                            "type": "object",
                            "description": "Adaptive mode only. Omit for local-first defaults (3, 80, 4).",
                            "properties": {
                                "min_samples": {"type": "integer", "minimum": 1, "maximum": 16},
                                "success_target": {"type": "integer", "minimum": 1, "maximum": 100},
                                "probe_interval": {"type": "integer", "minimum": 1, "maximum": 16},
                            },
                            "required": ["min_samples", "success_target", "probe_interval"],
                            "additionalProperties": False,
                        },
                        "selector": {
                            "type": "string",
                            "maxLength": 4096,
                            "description": (
                                "Optional Python subset, once per turn newest first. Set recent_turns=0. "
                                "Newest always kept. Older turns omitted unless keep() or brief(). "
                                "Use if/elif/else, comparisons, and/or/not, age, failed, chars, kept, kept_chars. "
                                "Inside for call in calls: use call.tool, call.path, call.failed, call.chars, "
                                "seen(call.path), remember(call.path). Example: if failed or age < 2:\n    keep()"
                            ),
                        },
                    },
                    "required": ["instructions", "recent_turns", "tool_chars"],
                    "additionalProperties": False,
                },
            },
            "required": ["action"],
            "additionalProperties": False,
        },
    },
}


def _present(value: str, label: str) -> None:
    if value == "":
        raise ValueError(f"{label} is empty")


def _header_safe(value: str, label: str) -> None:
    try:
        raw = value.encode("latin-1")
    except UnicodeEncodeError:
        raise ValueError(f"{label} is not a valid header value") from None
    if any(byte < 32 or byte == 127 for byte in raw):
        raise ValueError(f"{label} is not a valid header value")


@dataclass(frozen=True)
class LlamaCpp:
    base_url: str
    model: str

    def __post_init__(self) -> None:
        _present(self.base_url, "base_url")
        _present(self.model, "model")


@dataclass(frozen=True)
class Frontier:
    base_url: str
    model: str
    api_key: str

    def __post_init__(self) -> None:
        _present(self.base_url, "base_url")
        _present(self.model, "model")
        _present(self.api_key, "api_key")
        _header_safe(self.api_key, "api_key")


class Transport(Protocol):
    def post(self, url: str, headers: Mapping[str, str], body: bytes, timeout: float) -> tuple[int, bytes]: ...


class _UrllibTransport:
    def post(self, url: str, headers: Mapping[str, str], body: bytes, timeout: float) -> tuple[int, bytes]:
        request = urllib.request.Request(url, data=body, headers=dict(headers), method="POST")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.status, response.read()
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read()


class ChatModel:
    def __init__(
        self,
        endpoint: LlamaCpp | Frontier,
        transport: Transport | None = None,
        timeout: float = 120,
        catalog: Catalog | None = None,
        self_modify: bool = False,
    ) -> None:
        self._self_modify = self_modify
        self._catalog = catalog
        self._endpoint = endpoint
        self._transport = _UrllibTransport() if transport is None else transport
        self._timeout = timeout

    def complete(self, messages: tuple[Message, ...]) -> ModelTurn:
        endpoint = self._endpoint
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if isinstance(endpoint, Frontier):
            headers["Authorization"] = f"Bearer {endpoint.api_key}"
        tools = _TOOLS.copy()
        if self._self_modify:
            tools.append(_HARNESS)
        if self._catalog is not None:
            tools.extend(_schema(t.name, "input", optional=True, description=t.description)
                         for t in self._catalog.tools())
        body = json.dumps(
            {
                "model": endpoint.model,
                "messages": _history(messages),
                "tools": tools,
                "tool_choice": "auto",
            }
        ).encode()
        url = f"{endpoint.base_url.rstrip('/')}/v1/chat/completions"
        try:
            status, payload = self._transport.post(url, headers, body, self._timeout)
        except (OSError, http.client.HTTPException):
            raise ModelError("request failed", retryable=True) from None
        except ValueError:
            raise ModelError("request failed") from None
        if status < 200 or status > 299:
            raise ModelError(f"HTTP {status}", retryable=status in (408, 429) or 500 <= status < 600)
        try:
            parsed = json.loads(payload)
        except (json.JSONDecodeError, UnicodeDecodeError, TypeError):
            raise ModelError("response is not JSON")
        return _turn(parsed, self._catalog)


def _history(messages: tuple[Message, ...]) -> list[dict[str, object]]:
    encoded: list[dict[str, object]] = []
    pending: list[str] = []
    next_id = 0
    for message in messages:
        if message.role == "tool":
            encoded.append(
                {
                    "role": "tool",
                    "tool_call_id": pending.pop(0),
                    "content": message.content,
                }
            )
            continue
        if message.role != "assistant" or not message.calls:
            encoded.append({"role": message.role, "content": message.content})
            continue
        tool_calls = []
        for call in message.calls:
            name = tool_name(call)
            if isinstance(call, HarnessCall):
                fields = call.arguments()
            elif isinstance(call, Saved):
                fields = {"input": call.input}
            else:
                fields = asdict(call)
            call_id = f"call_{next_id}"
            next_id += 1
            pending.append(call_id)
            tool_calls.append(
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(fields)},
                }
            )
        encoded.append(
            {
                "role": "assistant",
                "content": message.content if message.content != "" else None,
                "tool_calls": tool_calls,
            }
        )
    return encoded


def _turn(payload: object, catalog: Catalog | None) -> ModelTurn:
    if not isinstance(payload, dict):
        raise ModelError("response has no choices")
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ModelError("response has no choices")
    first = choices[0]
    if not isinstance(first, dict):
        raise ModelError("response has no choices")
    message = first.get("message")
    if not isinstance(message, dict):
        raise ModelError("response has no choices")
    usage = _usage(payload)
    try:
        _check_stop(first, message)
        text = _text(message)
        calls = _calls(message, catalog)
        if not calls and not text.strip():
            raise ModelError("empty model response")
        return ModelTurn(text, calls, usage)
    except ModelError as exc:
        raise ModelError(str(exc), usage) from None


def _check_stop(choice: Mapping[str, object], message: Mapping[str, object]) -> None:
    reason = choice.get("finish_reason")
    if reason == "length":
        raise ModelError("model response was cut short")
    if reason == "content_filter":
        raise ModelError("model response was filtered")
    refusal = message.get("refusal")
    if isinstance(refusal, str) and refusal != "":
        raise ModelError("model refused the turn")


def _usage(payload: Mapping[str, object]) -> Usage | None:
    raw = payload.get("usage")
    if not isinstance(raw, dict):
        return None
    prompt = raw.get("prompt_tokens")
    completion = raw.get("completion_tokens")
    if type(prompt) is not int or prompt < 0:
        return None
    if type(completion) is not int or completion < 0:
        return None
    return Usage(prompt, completion, _cached(raw))


def _cached(raw: Mapping[str, object]) -> int | None:
    details = raw.get("prompt_tokens_details")
    if not isinstance(details, dict) or "cached_tokens" not in details:
        return None
    cached = details.get("cached_tokens")
    if type(cached) is not int or cached < 0:
        return None
    return cached


def _text(message: Mapping[str, object]) -> str:
    content = message.get("content")
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    raise ModelError("invalid response")


def _calls(message: Mapping[str, object], catalog: Catalog | None) -> tuple[Call, ...]:
    raw = message.get("tool_calls")
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise ModelError("invalid tool call")
    return tuple(_call(item, catalog) for item in raw)


def _call(item: object, catalog: Catalog | None) -> Call:
    if not isinstance(item, dict):
        raise ModelError("invalid tool call")
    function = item.get("function")
    if not isinstance(function, dict):
        raise ModelError("invalid tool call")
    name = function.get("name")
    arguments = _arguments(function.get("arguments"))
    try:
        return parse_call(name, arguments, catalog)
    except ValueError:
        raise ModelError("invalid tool call") from None


def _arguments(raw: object) -> Mapping[str, object]:
    parsed = raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            raise ModelError("invalid tool call")
    if not isinstance(parsed, dict):
        raise ModelError("invalid tool call")
    return parsed
