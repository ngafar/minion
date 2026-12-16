from __future__ import annotations

import os
import stat
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from minion.boundary import Boundary, BoundaryError
from minion.history import CallRecord, History, Usage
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
    usage: Usage | None = None


@dataclass(frozen=True)
class Message:
    role: str
    content: str
    calls: tuple[Call, ...] = ()


class ModelStopped(Exception):
    pass


class ModelError(Exception):
    def __init__(self, message: str, usage: Usage | None = None) -> None:
        super().__init__(message)
        self.usage = usage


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
    history: History | None = None,
    clock: Callable[[], float] | None = None,
    model_name: str = "",
    source: str = "",
) -> RunResult:
    if max_steps < 1:
        raise ValueError("max_steps must be at least 1")
    tick = None
    run_id = ""
    started_run = 0.0
    if history is not None:
        tick = time.perf_counter if clock is None else clock
        run_id = history.start(task, model_name, source)
        started_run = tick()
    messages = [Message("system", SYSTEM), Message("user", task)]
    for _ in range(max_steps):
        started = tick() if tick is not None else 0.0
        try:
            turn = model.complete(tuple(messages))
        except (ModelStopped, ModelError) as exc:
            text = str(exc)
            if history is not None and tick is not None:
                usage = exc.usage if isinstance(exc, ModelError) else None
                history.model_failed(run_id, _millis(tick, started), text, usage)
                history.finish(run_id, "incomplete", text, _millis(tick, started_run))
            return RunResult("incomplete", text, tuple(messages))
        if history is not None and tick is not None:
            history.model_turn(
                run_id,
                _millis(tick, started),
                turn.usage,
                turn.text,
                tuple(_call_record(call) for call in turn.calls),
            )
        messages.append(Message("assistant", turn.text, turn.calls))
        if not turn.calls:
            if history is not None and tick is not None:
                history.finish(run_id, "finished", turn.text, _millis(tick, started_run))
            return RunResult("finished", turn.text, tuple(messages))
        for call in turn.calls:
            started_tool = tick() if tick is not None else 0.0
            output = _dispatch(boundary, call, timeout)
            if history is not None and tick is not None:
                history.tool_result(run_id, _tool_name(call), output.startswith("ok "), _millis(tick, started_tool))
            messages.append(Message("tool", output))
    if history is not None and tick is not None:
        history.finish(run_id, "max_steps", "", _millis(tick, started_run))
    return RunResult("max_steps", "", tuple(messages))


def _millis(clock: Callable[[], float], started: float) -> int:
    return max(0, int((clock() - started) * 1000))


def _call_record(call: Call) -> CallRecord:
    if isinstance(call, Read):
        return CallRecord("read", (("path", call.path),))
    if isinstance(call, Edit):
        return CallRecord("edit", (("path", call.path), ("old", call.old), ("new", call.new)))
    return CallRecord("exec", (("command", call.command),))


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
    return _read_text(path)


def _edit(boundary: Boundary, call: Edit) -> str:
    if call.old == "":
        raise BoundaryError("old string is empty")
    path = boundary.resolve_write(call.path)
    if not path.is_file():
        raise BoundaryError(f"{call.path} is not a file")
    text = _read_text(path)
    count = text.count(call.old)
    if count != 1:
        raise BoundaryError(f"old string occurs {count} times")
    _write_text(path, text.replace(call.old, call.new, 1))
    return "replaced 1"


def _write_text(path: Path, text: str) -> None:
    mode = stat.S_IMODE(path.stat().st_mode)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".minion.")
    tmp = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp, mode)
        os.replace(tmp, path)
        dir_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except UnicodeEncodeError as exc:
        raise BoundaryError("replacement is not text") from exc
    finally:
        if tmp.exists():
            tmp.unlink()


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", newline="")
    except UnicodeDecodeError as exc:
        raise BoundaryError(f"{path} is not text") from exc
