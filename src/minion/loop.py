from __future__ import annotations

import json
import os
import stat
import tempfile
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

from minion.boundary import Boundary, BoundaryError, resolve_package_read
from minion.catalog import Catalog
from minion.harness import GUIDE, Guardian, HarnessCall, Policy
from minion.history import PAGE_DEFAULT, CallRecord, History, Usage
from minion.routing import Adaptive, Router, RoutingPolicy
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
    "save_tool stores a name, a description, and a command for later runs. "
    "save_skill stores a name and a body for later runs. "
    "skill with a name reads that body. skill with no name lists skill names. "
    "A later run calls a saved tool by its name with an optional input. "
    "input is the MINION_INPUT environment value and is not inserted into the command. "
    "A saved command runs in the workspace the same way exec does. "
    "A saved name cannot replace read, edit, exec, source, history, save_tool, save_skill, or skill. "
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


@dataclass(frozen=True)
class SaveTool:
    name: str
    description: str
    command: str


@dataclass(frozen=True)
class SaveSkill:
    name: str
    body: str


@dataclass(frozen=True)
class SkillRead:
    name: str = ""


@dataclass(frozen=True)
class Saved:
    name: str
    input: str = ""


Call = Read | Edit | Exec | Source | HistoryRead | SaveTool | SaveSkill | SkillRead | Saved | HarnessCall


def parse_call(tool: object, item: Mapping[str, object], catalog: Catalog | None) -> Call:
    if tool == "harness-policy":
        return HarnessCall.parse(dict(item))
    if tool == "read" and isinstance(item.get("path"), str):
        return Read(item["path"])
    if tool == "edit" and all(isinstance(item.get(key), str) for key in ("path", "old", "new")):
        return Edit(item["path"], item["old"], item["new"])
    if tool == "exec" and isinstance(item.get("command"), str):
        return Exec(item["command"])
    if tool == "source" and isinstance(item.get("path"), str):
        return Source(item["path"])
    if tool == "history":
        run_id = item.get("run_id", "")
        limit = item.get("limit", PAGE_DEFAULT)
        offset = item.get("offset", 0)
        if isinstance(run_id, str) and type(limit) is int and type(offset) is int:
            return HistoryRead(run_id, limit, offset)
    if tool == "save_tool" and all(isinstance(item.get(k), str) for k in ("name", "description", "command")):
        return SaveTool(item["name"], item["description"], item["command"])
    if tool == "save_skill" and all(isinstance(item.get(k), str) for k in ("name", "body")):
        return SaveSkill(item["name"], item["body"])
    if tool == "skill" and isinstance(item.get("name", ""), str):
        return SkillRead(item.get("name", ""))
    if isinstance(tool, str) and catalog is not None and catalog.tool(tool) is not None:
        if isinstance(item.get("input", ""), str):
            return Saved(tool, item.get("input", ""))
    raise ValueError(f"unknown tool {tool}")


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
    def __init__(self, message: str, usage: Usage | None = None, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.usage = usage
        self.retryable = retryable


@dataclass(frozen=True)
class RunResult:
    status: str
    final: str
    messages: tuple[Message, ...]


class Model(Protocol):
    def complete(self, messages: tuple[Message, ...]) -> ModelTurn: ...


def run(
    model: Model | Adaptive,
    boundary: Boundary,
    task: str,
    max_steps: int = 16,
    timeout: float = 30,
    history: History | None = None,
    clock: Callable[[], float] | None = None,
    model_name: str = "",
    source: str = "",
    catalog: Catalog | None = None,
    self_modify: bool = False,
) -> RunResult:
    if max_steps < 1:
        raise ValueError("max_steps must be at least 1")
    prompt = SYSTEM
    router = None
    if isinstance(model, Adaptive):
        if history is None:
            raise ValueError("adaptive routing requires history")
        router = Router(model, boundary.root, history)
        model_name, source = f"{model.local_model} / {model.frontier_model}", "adaptive"
        prompt += (
            " Adaptive mode may switch between local and frontier models. History steps show routing decisions. "
            "Success measures responses and tool outcomes. It does not establish task correctness."
        )
    if catalog is not None or self_modify:
        directory = boundary.root / ".minion"
        if directory.resolve() != directory or (catalog is not None and catalog.path.parent != directory):
            raise BoundaryError("runtime state must be in the workspace .minion directory")
        directory.mkdir(exist_ok=True)
        boundary = boundary.protect_runtime_directory(directory)
    if catalog is not None:
        if catalog.tools():
            prompt += " Saved tools: " + ", ".join(t.name for t in catalog.tools()) + "."
        if catalog.skills():
            prompt += " Skills: " + ", ".join(s.name for s in catalog.skills()) + "."
    guardian = None
    if self_modify:
        guardian = Guardian(boundary)
        prompt += GUIDE
        if guardian.recovered:
            prompt += " Startup recovered a fallback policy. Inspect it before making changes."
    revision = guardian.active.revision if guardian else Policy().revision
    tick = None
    run_id = ""
    started_run = 0.0
    if history is not None:
        tick = time.perf_counter if clock is None else clock
        run_id = history.start(
            task, model_name, source, self_modify=self_modify, policy_revision=revision,
            workspace=boundary.root, recovered=guardian is not None and guardian.recovered,
            routing_scope=router.scope if router else None,
        )
        started_run = tick()
    messages = [Message("system", prompt), Message("user", task)]
    for step_index in range(max_steps):
        started = tick() if tick is not None else 0.0
        route = None
        try:
            request = tuple(messages)
            if guardian is not None:
                request = guardian.project(request)
                current = guardian.active.revision
                if current != revision:
                    if history is not None:
                        history.policy_transition(run_id, "fallback", revision, current)
                    revision = current
                if guardian.fallback_reason:
                    notice = " Using a fallback policy for this run. " + guardian.fallback_reason
                    request = (Message("system", request[0].content + notice), *request[1:])
            if router:
                policy = guardian.active.routing if guardian else None
                selected, route = router.choose(policy or RoutingPolicy())
            else:
                selected = model
            turn = selected.complete(request)
        except (ModelStopped, ModelError) as exc:
            text = str(exc)
            if history is not None and tick is not None:
                usage = exc.usage if isinstance(exc, ModelError) else None
                history.model_failed(run_id, _millis(tick, started), text, usage, policy_revision=revision, route=route)
                if (router and route and isinstance(exc, ModelError) and exc.retryable
                        and step_index + 1 < max_steps and router.retry_failure(route)):
                    continue
                history.finish(run_id, "incomplete", text, _millis(tick, started_run), policy_revision=revision)
            return RunResult("incomplete", text, tuple(messages))
        if history is not None and tick is not None:
            history.model_turn(
                run_id,
                _millis(tick, started),
                turn.usage,
                turn.text,
                tuple(_call_record(call) for call in turn.calls),
                policy_revision=revision, route=route,
            )
        messages.append(Message("assistant", turn.text, turn.calls))
        if not turn.calls:
            if history is not None and tick is not None:
                history.finish(run_id, "finished", turn.text, _millis(tick, started_run), policy_revision=revision)
            return RunResult("finished", turn.text, tuple(messages))
        all_ok = True
        for call in turn.calls:
            started_tool = tick() if tick is not None else 0.0
            output = _dispatch(boundary, call, timeout, history, catalog, guardian)
            ok = output.startswith("ok ")
            all_ok = all_ok and ok
            if history is not None and tick is not None:
                history.tool_result(run_id, tool_name(call), ok, _millis(tick, started_tool))
                if ok and guardian and isinstance(call, HarnessCall) and call.action in ("activate", "rollback", "reset"):
                    previous, revision = revision, guardian.active.revision
                    history.policy_transition(run_id, call.action, previous, revision)
            messages.append(Message("tool", output))
        if router and route:
            router.observe(route, all_ok)
    if history is not None and tick is not None:
        history.finish(run_id, "max_steps", "", _millis(tick, started_run), policy_revision=revision)
    return RunResult("max_steps", "", tuple(messages))


def _millis(clock: Callable[[], float], started: float) -> int:
    return max(0, int((clock() - started) * 1000))


def _call_record(call: Call) -> CallRecord:
    if isinstance(call, HarnessCall):
        return CallRecord(tool_name(call), tuple((k, v if isinstance(v, str) else json.dumps(v))
                                                 for k, v in call.arguments().items()))
    return CallRecord(tool_name(call), tuple((k, str(v)) for k, v in asdict(call).items()))


def tool_name(call: Call) -> str:
    if isinstance(call, HarnessCall):
        return "harness-policy"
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
    if isinstance(call, SaveTool):
        return "save_tool"
    if isinstance(call, SaveSkill):
        return "save_skill"
    if isinstance(call, SkillRead):
        return "skill"
    if isinstance(call, Saved):
        return call.name
    raise TypeError(type(call).__name__)


def _dispatch(
    boundary: Boundary, call: Call, timeout: float, history: History | None,
    catalog: Catalog | None, guardian: Guardian | None,
) -> str:
    try:
        if isinstance(call, HarnessCall):
            if guardian is None:
                raise BoundaryError("self-modification is disabled")
            return f"ok harness-policy\n{guardian.handle(call)}"
        if isinstance(call, Read):
            return f"ok read\n{_read(boundary, call)}"
        if isinstance(call, Edit):
            return f"ok edit\n{_edit(boundary, call)}"
        if isinstance(call, (SaveTool, SaveSkill, SkillRead)):
            if catalog is None:
                raise BoundaryError("catalog is not recording")
            if isinstance(call, SkillRead):
                if not call.name:
                    return "ok skill\n" + "".join(s.name + "\n" for s in catalog.skills())
                skill = catalog.skill(call.name)
                if skill is None:
                    raise BoundaryError(f"unknown skill {call.name}")
                return f"ok skill\n{skill.body}"
            boundary.check_runtime_write(catalog.path)
            if isinstance(call, SaveTool):
                catalog.save_tool(call.name, call.description, call.command)
            else:
                catalog.save_skill(call.name, call.body)
            return f"ok {tool_name(call)}\n{call.name}"
        if isinstance(call, (Exec, Saved)):
            if isinstance(call, Saved):
                tool = catalog.tool(call.name) if catalog else None
                if tool is None:
                    raise BoundaryError("unknown tool")
                if len(call.input) > 4096:
                    raise BoundaryError("input is too long")
                if "\0" in call.input:
                    raise BoundaryError("input is invalid")
                code, output = run_command(boundary, tool.command, timeout, input=call.input)
            else:
                code, output = run_command(boundary, call.command, timeout)
            label = "ok" if code == 0 else "error"
            return f"{label} {tool_name(call)}\nexit {code}\n{output}"
        if isinstance(call, Source):
            return f"ok source\n{_source(call)}"
        if isinstance(call, HistoryRead):
            return _history_read(history, call)
        raise TypeError(type(call).__name__)
    except (BoundaryError, ValueError) as exc:
        return f"error {tool_name(call)}\n{exc}"
    except OSError as exc:
        detail = exc.strerror or str(exc)
        return f"error {tool_name(call)}\n{detail}"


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
