from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from minion.boundary import Boundary, BoundaryError
from minion.sandbox import run_command

SYSTEM = (
    "You are a coding agent. The workspace is the current directory. "
    "Use read, edit, and exec. read takes a path. "
    "edit replaces one exact occurrence of old with new in a file. "
    "exec runs a shell command in the workspace. "
    "Paths outside the workspace and protected paths cannot be written. "
    "When the task is done, reply with no tool call."
)


@dataclass(frozen=True)
class Read:
    path: str


@dataclass(frozen=True)
class Edit:
    path: str
    old: str
    new: str


@dataclass(frozen=True)
class Exec:
    command: str


Call = Read | Edit | Exec


@dataclass(frozen=True)
class ModelTurn:
    text: str
    calls: tuple[Call, ...]


@dataclass(frozen=True)
class Message:
    role: str
    content: str


@dataclass(frozen=True)
class RunResult:
    status: str
    final: str
    messages: tuple[Message, ...]


class Model(Protocol):
    def complete(self, messages: tuple[Message, ...]) -> ModelTurn: ...


def run(
    model: Model,
    boundary: Boundary,
    task: str,
    max_steps: int = 16,
    timeout: float = 30,
) -> RunResult:
    if max_steps < 1:
        raise ValueError("max_steps must be at least 1")
    messages = [Message("system", SYSTEM), Message("user", task)]
    for _ in range(max_steps):
        turn = model.complete(tuple(messages))
        messages.append(Message("assistant", _assistant(turn)))
        if not turn.calls:
            return RunResult("finished", turn.text, tuple(messages))
        for call in turn.calls:
            messages.append(Message("tool", _dispatch(boundary, call, timeout)))
    return RunResult("max_steps", "", tuple(messages))


def _assistant(turn: ModelTurn) -> str:
    lines: list[str] = []
    if turn.text:
        lines.append(turn.text)
    lines.extend(_render(call) for call in turn.calls)
    return "\n".join(lines)


def _render(call: Call) -> str:
    if isinstance(call, Read):
        return f"read {call.path}"
    if isinstance(call, Edit):
        return f"edit {call.path}"
    return f"exec {call.command}"


def _tool_name(call: Call) -> str:
    if isinstance(call, Read):
        return "read"
    if isinstance(call, Edit):
        return "edit"
    return "exec"


def _dispatch(boundary: Boundary, call: Call, timeout: float) -> str:
    try:
        if isinstance(call, Read):
            return f"ok read\n{_read(boundary, call)}"
        if isinstance(call, Edit):
            return f"ok edit\n{_edit(boundary, call)}"
        code, output = run_command(boundary, call.command, timeout)
        label = "ok" if code == 0 else "error"
        return f"{label} exec\nexit {code}\n{output}"
    except BoundaryError as exc:
        return f"error {_tool_name(call)}\n{exc}"
    except OSError as exc:
        detail = exc.strerror or str(exc)
        return f"error {_tool_name(call)}\n{detail}"


def _read(boundary: Boundary, call: Read) -> str:
    path = boundary.resolve_read(call.path)
    if not path.is_file():
        raise BoundaryError(f"{call.path} is not a file")
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise BoundaryError(f"{call.path} is not text") from exc


def _edit(boundary: Boundary, call: Edit) -> str:
    if call.old == "":
        raise BoundaryError("old string is empty")
    path = boundary.resolve_write(call.path)
    if not path.is_file():
        raise BoundaryError(f"{call.path} is not a file")
    text = path.read_text(encoding="utf-8")
    count = text.count(call.old)
    if count != 1:
        raise BoundaryError(f"old string occurs {count} times")
    path.write_text(text.replace(call.old, call.new, 1), encoding="utf-8")
    return "replaced 1"
