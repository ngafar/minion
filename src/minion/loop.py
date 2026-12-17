from __future__ import annotations

import os
import stat
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from minion.boundary import Boundary, BoundaryError, resolve_package_read
from minion.history import PAGE_DEFAULT, CallRecord, History, Usage
from minion.sandbox import run_command

SYSTEM = (
    "You are a coding agent. The workspace is the current directory. "
    "Use read, edit, exec, source, and history. read takes a path. "
    "edit replaces one exact occurrence of old with new in a file. "
    "exec runs a shell command in the workspace. "
    "source reads a path inside the minion package. A directory lists its names. "
    "history reads this run log. With no run_id it lists the 10 most recent runs. "
    "limit and offset page that list, and limit is at most 50. "
    "Pass run_id for that run's steps, paged by the same limit and offset. "
    "A history response is at most 32 KiB. "
    "Paths outside the workspace and protected paths cannot be written. "
    "source and history do not write. "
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


@dataclass(frozen=True)
class Source:
    path: str


@dataclass(frozen=True)
class HistoryRead:
    run_id: str = ""
    limit: int = PAGE_DEFAULT
    offset: int = 0


Call = Read | Edit | Exec | Source | HistoryRead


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
            output = _dispatch(boundary, call, timeout, history)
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
    if isinstance(call, Exec):
        return CallRecord("exec", (("command", call.command),))
    if isinstance(call, Source):
        return CallRecord("source", (("path", call.path),))
    if isinstance(call, HistoryRead):
        return CallRecord(
            "history",
            (("run_id", call.run_id), ("limit", str(call.limit)), ("offset", str(call.offset))),
        )
    raise TypeError(type(call).__name__)


def _tool_name(call: Call) -> str:
    if isinstance(call, Read):
        return "read"
    if isinstance(call, Edit):
        return "edit"
    if isinstance(call, Exec):
        return "exec"
    if isinstance(call, Source):
        return "source"
    if isinstance(call, HistoryRead):
        return "history"
    raise TypeError(type(call).__name__)


def _dispatch(boundary: Boundary, call: Call, timeout: float, history: History | None) -> str:
    try:
        if isinstance(call, Read):
            return f"ok read\n{_read(boundary, call)}"
        if isinstance(call, Edit):
            return f"ok edit\n{_edit(boundary, call)}"
        if isinstance(call, Exec):
            code, output = run_command(boundary, call.command, timeout)
            label = "ok" if code == 0 else "error"
            return f"{label} exec\nexit {code}\n{output}"
        if isinstance(call, Source):
            return f"ok source\n{_source(call)}"
        if isinstance(call, HistoryRead):
            return _history_read(history, call)
        raise TypeError(type(call).__name__)
    except BoundaryError as exc:
        return f"error {_tool_name(call)}\n{exc}"
    except OSError as exc:
        detail = exc.strerror or str(exc)
        return f"error {_tool_name(call)}\n{detail}"


def _source(call: Source) -> str:
    path = resolve_package_read(call.path)
    if path.is_dir():
        names = sorted(entry.name for entry in path.iterdir())
        listing = "\n".join(names)
        if names:
            listing += "\n"
        return f"directory\n{listing}"
    if path.is_file():
        return f"file\n{_read_text(path)}"
    raise BoundaryError(f"{call.path} is not a file")


def _history_read(history: History | None, call: HistoryRead) -> str:
    if history is None:
        return "error history\nhistory is not recording"
    try:
        if call.run_id == "":
            body = history.page_json(call.limit, call.offset)
        else:
            body = history.run_json(call.run_id, call.limit, call.offset)
    except ValueError as exc:
        return f"error history\n{exc}"
    return f"ok history\n{body}"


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
