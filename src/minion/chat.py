from __future__ import annotations

import http.client
import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Mapping, Protocol

from minion.history import PAGE_DEFAULT, Usage
from minion.loop import Call, Edit, Exec, HistoryRead, Message, ModelError, ModelTurn, Read, Source

_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old": {"type": "string"},
                    "new": {"type": "string"},
                },
                "required": ["path", "old", "new"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "exec",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "source",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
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
]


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
    ) -> None:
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
        body = json.dumps(
            {
                "model": endpoint.model,
                "messages": _history(messages),
                "tools": _TOOLS,
                "tool_choice": "auto",
            }
        ).encode()
        url = f"{endpoint.base_url.rstrip('/')}/v1/chat/completions"
        try:
            status, payload = self._transport.post(url, headers, body, self._timeout)
        except (OSError, http.client.HTTPException, ValueError):
            raise ModelError("request failed") from None
        if status < 200 or status > 299:
            raise ModelError(f"HTTP {status}")
        try:
            parsed = json.loads(payload)
        except (json.JSONDecodeError, UnicodeDecodeError, TypeError):
            raise ModelError("response is not JSON")
        return _turn(parsed)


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
            name, fields = _function(call)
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


def _function(call: Call) -> tuple[str, dict[str, object]]:
    if isinstance(call, Read):
        return "read", {"path": call.path}
    if isinstance(call, Edit):
        return "edit", {"path": call.path, "old": call.old, "new": call.new}
    if isinstance(call, Exec):
        return "exec", {"command": call.command}
    if isinstance(call, Source):
        return "source", {"path": call.path}
    if isinstance(call, HistoryRead):
        return "history", {"run_id": call.run_id, "limit": call.limit, "offset": call.offset}
    raise TypeError(type(call).__name__)


def _turn(payload: object) -> ModelTurn:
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
        return ModelTurn(_text(message), _calls(message), usage)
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


def _calls(message: Mapping[str, object]) -> tuple[Call, ...]:
    raw = message.get("tool_calls")
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise ModelError("invalid tool call")
    return tuple(_call(item) for item in raw)


def _call(item: object) -> Call:
    if not isinstance(item, dict):
        raise ModelError("invalid tool call")
    function = item.get("function")
    if not isinstance(function, dict):
        raise ModelError("invalid tool call")
    name = function.get("name")
    arguments = _arguments(function.get("arguments"))
    if name == "read" and isinstance(arguments.get("path"), str):
        return Read(arguments["path"])
    if name == "edit" and all(isinstance(arguments.get(key), str) for key in ("path", "old", "new")):
        return Edit(arguments["path"], arguments["old"], arguments["new"])
    if name == "exec" and isinstance(arguments.get("command"), str):
        return Exec(arguments["command"])
    if name == "source" and isinstance(arguments.get("path"), str):
        return Source(arguments["path"])
    if name == "history":
        run_id = arguments.get("run_id", "")
        limit = arguments.get("limit", PAGE_DEFAULT)
        offset = arguments.get("offset", 0)
        if isinstance(run_id, str) and type(limit) is int and type(offset) is int:
            return HistoryRead(run_id, limit, offset)
    raise ModelError("invalid tool call")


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
