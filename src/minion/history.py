from __future__ import annotations

import copy
import hashlib
import json
import sqlite3
import uuid
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int | None = None


@dataclass(frozen=True)
class CallRecord:
    tool: str
    args: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class Route:
    source: str
    model: str
    task_kind: str
    context: str
    reason: str
    frontier_remaining: int
    local_samples: int
    local_successes: int
    frontier_samples: int
    frontier_successes: int


@dataclass(frozen=True)
class ModelStep:
    latency_ms: int
    usage: Usage | None
    text: str
    calls: tuple[CallRecord, ...]
    policy_revision: str | None = None
    route: Route | None = None


@dataclass(frozen=True)
class ToolStep:
    tool: str
    ok: bool
    latency_ms: int


@dataclass(frozen=True)
class ModelFailure:
    latency_ms: int
    error: str
    usage: Usage | None
    policy_revision: str | None = None
    route: Route | None = None


@dataclass(frozen=True)
class PolicyTransition:
    action: str
    previous_revision: str | None
    policy_revision: str


Step = ModelStep | ToolStep | ModelFailure | PolicyTransition


@dataclass(frozen=True)
class RecordedRun:
    run_id: str
    task: str
    model: str
    source: str
    status: str | None
    final: str
    latency_ms: int | None
    prompt_tokens: int | None
    completion_tokens: int | None
    cached_tokens: int | None
    steps: tuple[Step, ...]
    self_modify: bool | None = None
    initial_policy_revision: str | None = None
    final_policy_revision: str | None = None


_SOURCES = ("script", "llama", "frontier", "adaptive")
_STATUSES = ("finished", "incomplete", "max_steps")
PAGE_DEFAULT = 10
PAGE_MAX = 50
TEXT_CAP = 4096
RESPONSE_BUDGET = 32 * 1024
_SQLITE_INT_MAX = 2**63 - 1
_PROTECTED = frozenset({
    "run_id", "model", "source", "kind", "tool", "action", "previous_revision",
    "policy_revision", "initial_policy_revision", "final_policy_revision",
})

_CREATE = """
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    seq INTEGER NOT NULL,
    kind TEXT NOT NULL,
    at TEXT NOT NULL,
    payload TEXT NOT NULL,
    UNIQUE (run_id, seq)
)
"""


def _token_fields(usage: Usage | None) -> dict[str, int | None]:
    if usage is None:
        return {"prompt_tokens": None, "completion_tokens": None, "cached_tokens": None}
    return {
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "cached_tokens": usage.cached_tokens,
    }


def _revision_fields(revision: str | None) -> dict[str, str]:
    return {} if revision is None else {"policy_revision": revision}


def _route_fields(route: Route | None) -> dict:
    return {"route": asdict(route)} if route else {}


def _route(payload: dict[str, object]) -> Route | None:
    if "route" not in payload:
        return None
    raw = payload["route"]
    if not isinstance(raw, dict):
        raise ValueError("invalid route")
    return Route(
        _string(raw, "source"), _string(raw, "model"), _string(raw, "task_kind"),
        _string(raw, "context"), _string(raw, "reason"), _integer(raw, "frontier_remaining"),
        _integer(raw, "local_samples"), _integer(raw, "local_successes"),
        _integer(raw, "frontier_samples"), _integer(raw, "frontier_successes"),
    )


class History:
    def __init__(self, path: str | Path) -> None:
        self._conn = sqlite3.connect(path)
        try:
            self._conn.execute(_CREATE)
            self._conn.commit()
        except Exception:
            self._conn.close()
            raise

    def start(
        self, task: str, model: str, source: str, *,
        self_modify: bool | None = None, policy_revision: str | None = None,
        workspace: Path | None = None, recovered: bool = False, routing_scope: str | None = None,
    ) -> str:
        if source not in _SOURCES:
            raise ValueError(f"unknown source {source}")
        run_id = uuid.uuid4().hex
        payload: dict[str, object] = {"task": task, "model": model, "source": source}
        if routing_scope is not None:
            payload["routing_scope"] = routing_scope
        if self_modify is not None:
            payload["self_modify"] = self_modify
        previous = None
        if self_modify and workspace is not None:
            workspace_id = hashlib.sha256(bytes(workspace)).hexdigest()
            payload["workspace_id"] = workspace_id
            if recovered:
                previous = self._last_revision(workspace_id)
        self._append(run_id, "run_started", {**payload, **_revision_fields(policy_revision)})
        if recovered and policy_revision is not None:
            self.policy_transition(run_id, "recovery", previous, policy_revision)
        return run_id

    def routing_runs(self, scope: str) -> Iterator[RecordedRun]:
        """Use matching adaptive runs from a bounded window, oldest first."""
        rows = self._conn.execute(
            "SELECT run_id, payload FROM events WHERE kind = 'run_started' ORDER BY id DESC LIMIT 256"
        )
        ids = []
        for run_id, raw in rows:
            try:
                if _object(raw).get("routing_scope") == scope:
                    ids.append(run_id)
            except ValueError:
                continue
            if len(ids) == 64:
                break
        for run_id in reversed(ids):
            try:
                yield self.recorded_one(run_id)
            except ValueError:
                continue

    def _last_revision(self, workspace_id: str) -> str | None:
        # One custom history database may contain runs from several workspaces.
        starts = self._conn.execute(
            "SELECT run_id, payload FROM events WHERE kind = 'run_started' ORDER BY id DESC"
        )
        for run_id, raw in starts:
            try:
                start = _object(raw)
            except ValueError:
                continue
            if start.get("workspace_id") != workspace_id or start.get("self_modify") is not True:
                continue
            change = self._conn.execute(
                "SELECT payload FROM events WHERE run_id = ? AND kind = 'policy_transition' ORDER BY seq DESC LIMIT 1",
                (run_id,),
            ).fetchone()
            try:
                return _optional_revision(_object(change[0]) if change else start)
            except ValueError:
                return None
        return None

    def model_turn(
        self,
        run_id: str,
        latency_ms: int,
        usage: Usage | None,
        text: str,
        calls: tuple[CallRecord, ...],
        *, policy_revision: str | None = None, route: Route | None = None,
    ) -> None:
        self._append(
            run_id,
            "model_turn",
            {
                "latency_ms": latency_ms,
                "text": text,
                "calls": [{"tool": call.tool, "args": call.args} for call in calls],
                **_token_fields(usage),
                **_route_fields(route),
                **_revision_fields(policy_revision),
            },
        )

    def tool_result(self, run_id: str, tool: str, ok: bool, latency_ms: int) -> None:
        self._append(run_id, "tool_result", {"tool": tool, "ok": ok, "latency_ms": latency_ms})

    def policy_transition(
        self, run_id: str, action: str, previous_revision: str | None, policy_revision: str,
    ) -> None:
        self._append(run_id, "policy_transition", {
            "action": action, "previous_revision": previous_revision, "policy_revision": policy_revision,
        })

    def model_failed(
        self, run_id: str, latency_ms: int, error: str, usage: Usage | None, *,
        policy_revision: str | None = None, route: Route | None = None,
    ) -> None:
        self._append(
            run_id,
            "model_failed",
            {"latency_ms": latency_ms, "error": error, **_token_fields(usage),
             **_revision_fields(policy_revision), **_route_fields(route)},
        )

    def finish(
        self, run_id: str, status: str, final: str, latency_ms: int, *,
        policy_revision: str | None = None,
    ) -> None:
        if status not in _STATUSES:
            raise ValueError(f"unknown status {status}")
        self._append(
            run_id,
            "run_finished",
            {
                "status": status,
                "final": final,
                "latency_ms": latency_ms,
                **_token_fields(self._usage_total(run_id)),
                **_revision_fields(policy_revision),
            },
        )

    def runs(self) -> tuple[RecordedRun, ...]:
        grouped: dict[str, list[tuple[str, dict[str, object]]]] = {}
        order: list[str] = []
        rows = self._conn.execute("SELECT run_id, kind, payload FROM events ORDER BY id").fetchall()
        for run_id, kind, payload in rows:
            if not isinstance(run_id, str) or not isinstance(kind, str) or not isinstance(payload, str):
                raise ValueError("invalid event payload")
            parsed = _object(payload)
            if run_id not in grouped:
                grouped[run_id] = []
                order.append(run_id)
            grouped[run_id].append((kind, parsed))
        return tuple(_recorded(run_id, grouped[run_id]) for run_id in order)

    def page_json(self, limit: int, offset: int) -> str:
        return _dump({"runs": self.summaries(limit, offset)})

    def run_json(self, run_id: str, limit: int, offset: int) -> str:
        _check_page(limit, offset)
        return _dump(render_run(self.recorded_one(run_id), limit, offset))

    def summaries(self, limit: int, offset: int) -> list[dict[str, object]]:
        _check_page(limit, offset)
        rows = self._conn.execute(
            """
            SELECT run_id FROM (
                SELECT run_id, MIN(id) AS start_id
                FROM events
                GROUP BY run_id
            )
            ORDER BY start_id DESC
            LIMIT ? OFFSET ?
            """,
            (limit, offset),
        ).fetchall()
        ids = [row[0] for row in reversed(rows) if isinstance(row[0], str)]
        if not ids:
            return []
        placeholders = ",".join("?" for _ in ids)
        loaded = self._conn.execute(
            f"""
            SELECT run_id, kind, payload FROM events
            WHERE run_id IN ({placeholders})
              AND kind IN ('run_started', 'run_finished')
            ORDER BY id
            """,
            ids,
        ).fetchall()
        grouped: dict[str, list[tuple[str, dict[str, object]]]] = {run_id: [] for run_id in ids}
        failed: set[str] = set()
        for run_id, kind, payload in loaded:
            if not isinstance(run_id, str) or run_id not in grouped or run_id in failed:
                continue
            if not isinstance(kind, str) or not isinstance(payload, str):
                failed.add(run_id)
                continue
            try:
                grouped[run_id].append((kind, _object(payload)))
            except ValueError:
                failed.add(run_id)
        items: list[dict[str, object]] = []
        for run_id in ids:
            if run_id in failed:
                items.append({"run_id": run_id, "error": "invalid event payload"})
                continue
            try:
                items.append(_summary(_recorded(run_id, grouped[run_id])))
            except ValueError:
                items.append({"run_id": run_id, "error": "invalid event payload"})
        return items

    def recorded_one(self, run_id: str) -> RecordedRun:
        rows = self._conn.execute(
            "SELECT kind, payload FROM events WHERE run_id = ? ORDER BY seq",
            (run_id,),
        ).fetchall()
        if not rows:
            raise ValueError("unknown run")
        events: list[tuple[str, dict[str, object]]] = []
        for kind, payload in rows:
            if not isinstance(kind, str) or not isinstance(payload, str):
                raise ValueError("invalid event payload")
            events.append((kind, _object(payload)))
        return _recorded(run_id, events)

    def close(self) -> None:
        self._conn.close()

    def _usage_total(self, run_id: str) -> Usage | None:
        rows = self._conn.execute(
            """
            SELECT kind, payload FROM events
            WHERE run_id = ? AND kind IN ('model_turn', 'model_failed')
            ORDER BY seq
            """,
            (run_id,),
        ).fetchall()
        prompt = 0
        completion = 0
        cached = 0
        saw = False
        known = True
        cache_known = True
        for kind, payload in rows:
            if not isinstance(payload, str):
                raise ValueError("invalid event payload")
            parsed = _object(payload)
            usage = _failure(parsed).usage if kind == "model_failed" else _model_step(parsed).usage
            saw = True
            if usage is None:
                known = False
                continue
            prompt += usage.prompt_tokens
            completion += usage.completion_tokens
            if usage.cached_tokens is None:
                cache_known = False
                continue
            cached += usage.cached_tokens
        if not saw or not known:
            return None
        return Usage(prompt, completion, cached if cache_known else None)

    def _append(self, run_id: str, kind: str, payload: dict[str, object]) -> None:
        row = self._conn.execute(
            "SELECT COALESCE(MAX(seq), -1) + 1 FROM events WHERE run_id = ?",
            (run_id,),
        ).fetchone()
        seq = int(row[0])
        self._conn.execute(
            "INSERT INTO events (run_id, seq, kind, at, payload) VALUES (?, ?, ?, ?, ?)",
            (run_id, seq, kind, datetime.now(timezone.utc).isoformat(), json.dumps(payload)),
        )
        self._conn.commit()


def _recorded(run_id: str, events: list[tuple[str, dict[str, object]]]) -> RecordedRun:
    task: str | None = None
    model: str | None = None
    source: str | None = None
    self_modify = None
    initial_revision = None
    steps: list[Step] = []
    finished: dict[str, object] | None = None
    for kind, payload in events:
        if kind == "run_started":
            if task is None:
                task = _string(payload, "task")
                model = _string(payload, "model")
                source = _source(payload)
                self_modify = payload.get("self_modify")
                if self_modify is not None and type(self_modify) is not bool:
                    raise ValueError("invalid event payload")
                initial_revision = _optional_revision(payload)
            continue
        if kind == "run_finished":
            finished = payload
            continue
        steps.append(_step(kind, payload))
    if task is None or model is None or source is None:
        raise ValueError("invalid event payload")
    recorded_steps = tuple(steps)
    if finished is None:
        return RecordedRun(run_id, task, model, source, None, "", None, None, None, None,
                           recorded_steps, self_modify, initial_revision)
    usage = _stored_usage(finished)
    return RecordedRun(
        run_id,
        task,
        model,
        source,
        _status(finished),
        _string(finished, "final"),
        _integer(finished, "latency_ms"),
        None if usage is None else usage.prompt_tokens,
        None if usage is None else usage.completion_tokens,
        None if usage is None else usage.cached_tokens,
        recorded_steps,
        self_modify,
        initial_revision,
        _optional_revision(finished),
    )


def _optional_revision(payload: dict[str, object], key: str = "policy_revision") -> str | None:
    return None if payload.get(key) is None else _string(payload, key)


def _step(kind: str, payload: dict[str, object]) -> Step:
    if kind == "policy_transition":
        return PolicyTransition(_string(payload, "action"), _optional_revision(payload, "previous_revision"),
                                _string(payload, "policy_revision"))
    if kind == "model_turn":
        return _model_step(payload)
    if kind == "tool_result":
        return _tool_step(payload)
    if kind == "model_failed":
        return _failure(payload)
    raise ValueError("invalid event payload")


def _model_step(payload: dict[str, object]) -> ModelStep:
    return ModelStep(
        _integer(payload, "latency_ms"),
        _stored_usage(payload),
        _string(payload, "text"),
        _calls(payload.get("calls")),
        _optional_revision(payload),
        _route(payload),
    )


def _tool_step(payload: dict[str, object]) -> ToolStep:
    ok = payload.get("ok")
    if type(ok) is not bool:
        raise ValueError("invalid event payload")
    return ToolStep(_string(payload, "tool"), ok, _integer(payload, "latency_ms"))


def _failure(payload: dict[str, object]) -> ModelFailure:
    return ModelFailure(_integer(payload, "latency_ms"), _string(payload, "error"),
                        _stored_usage(payload), _optional_revision(payload), _route(payload))


def _stored_usage(payload: dict[str, object]) -> Usage | None:
    prompt = _maybe_int(payload, "prompt_tokens")
    completion = _maybe_int(payload, "completion_tokens")
    cached = _maybe_int(payload, "cached_tokens")
    if (prompt is None) != (completion is None) or (prompt is None and cached is not None):
        raise ValueError("invalid event payload")
    if prompt is None or completion is None:
        return None
    return Usage(prompt, completion, cached)


def _calls(raw: object) -> tuple[CallRecord, ...]:
    if not isinstance(raw, list):
        raise ValueError("invalid event payload")
    records: list[CallRecord] = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("invalid event payload")
        tool = item.get("tool")
        if not isinstance(tool, str):
            raise ValueError("invalid event payload")
        records.append(CallRecord(tool, _pairs(item.get("args"))))
    return tuple(records)


def _pairs(raw: object) -> tuple[tuple[str, str], ...]:
    if not isinstance(raw, list):
        raise ValueError("invalid event payload")
    pairs: list[tuple[str, str]] = []
    for item in raw:
        if not isinstance(item, list) or len(item) != 2:
            raise ValueError("invalid event payload")
        key, value = item
        if not isinstance(key, str) or not isinstance(value, str):
            raise ValueError("invalid event payload")
        pairs.append((key, value))
    return tuple(pairs)


def _object(payload: str) -> dict[str, object]:
    try:
        parsed = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise ValueError("invalid event payload") from exc
    if not isinstance(parsed, dict):
        raise ValueError("invalid event payload")
    return parsed


def _string(payload: dict[str, object], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str):
        raise ValueError("invalid event payload")
    return value


def _source(payload: dict[str, object]) -> str:
    value = _string(payload, "source")
    if value not in _SOURCES:
        raise ValueError("invalid event payload")
    return value


def _status(payload: dict[str, object]) -> str:
    value = _string(payload, "status")
    if value not in _STATUSES:
        raise ValueError("invalid event payload")
    return value


def _integer(payload: dict[str, object], key: str) -> int:
    value = payload.get(key)
    if type(value) is not int:
        raise ValueError("invalid event payload")
    return value


def _maybe_int(payload: dict[str, object], key: str) -> int | None:
    if key not in payload:
        raise ValueError("invalid event payload")
    value = payload[key]
    if value is None:
        return None
    if type(value) is not int:
        raise ValueError("invalid event payload")
    return value


def render_history(
    runs: tuple[RecordedRun, ...],
    run_id: str,
    limit: int = PAGE_DEFAULT,
    offset: int = 0,
) -> str:
    _check_page(limit, offset)
    if run_id == "":
        payload: object = {"runs": [_summary(run) for run in runs]}
    else:
        chosen = next((run for run in runs if run.run_id == run_id), None)
        if chosen is None:
            raise ValueError("unknown run")
        payload = render_run(chosen, limit, offset)
    return _dump(payload)


def render_run(run: RecordedRun, limit: int, offset: int) -> dict[str, object]:
    _check_page(limit, offset)
    body = _summary(run)
    body["steps"] = [_render_step(step) for step in run.steps[offset : offset + limit]]
    body["step_offset"] = offset
    body["step_count"] = len(run.steps)
    return body


def _check_page(limit: int, offset: int) -> None:
    if type(limit) is not int or limit < 1 or limit > PAGE_MAX:
        raise ValueError(f"limit must be from 1 to {PAGE_MAX}")
    if type(offset) is not int or offset < 0:
        raise ValueError("offset must be at least 0")
    if offset > _SQLITE_INT_MAX:
        raise ValueError("offset is too large")


def _clip(value: str) -> tuple[str, bool]:
    if len(value) <= TEXT_CAP:
        return value, False
    return value[:TEXT_CAP], True


def _dump(payload: object) -> str:
    if isinstance(payload, dict):
        return _bounded(payload)
    return _compact(payload)


def _compact(payload: object) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _nbytes(text: str) -> int:
    return len(text.encode("utf-8"))


def _bounded(payload: dict[str, object]) -> str:
    if _nbytes(_compact(payload)) <= RESPONSE_BUDGET:
        return _compact(payload)
    if _nbytes(_render(payload, 0)) <= RESPONSE_BUDGET:
        return _render(payload, _best_cap(payload))
    body = copy.deepcopy(payload)
    _shrink_lists(body)
    text = _render(body, _best_cap(body))
    if _nbytes(text) <= RESPONSE_BUDGET:
        return text
    return _compact({"truncated": True})


def _render(body: dict[str, object], cap: int) -> str:
    fitted = copy.deepcopy(body)
    _clip_tree(fitted, cap)
    fitted["truncated"] = True
    return _compact(fitted)


def _best_cap(body: dict[str, object]) -> int:
    best = 0
    low = 0
    high = TEXT_CAP
    while low <= high:
        mid = (low + high) // 2
        if _nbytes(_render(body, mid)) <= RESPONSE_BUDGET:
            best = mid
            low = mid + 1
        else:
            high = mid - 1
    return best


def _clip_tree(node: object, cap: int) -> bool:
    if isinstance(node, dict):
        changed = False
        for key, value in list(node.items()):
            if key == "truncated":
                continue
            if isinstance(value, str):
                if key not in _PROTECTED and len(value) > cap:
                    node[key] = value[:cap]
                    changed = True
            elif _clip_tree(value, cap):
                changed = True
        if changed:
            node["truncated"] = True
        return changed
    if isinstance(node, list):
        changed = False
        for index, value in enumerate(node):
            if isinstance(value, str):
                if _clip_list_string(node, index) and len(value) > cap:
                    node[index] = value[:cap]
                    changed = True
            elif _clip_tree(value, cap):
                changed = True
        return changed
    return False


def _clip_list_string(items: list[object], index: int) -> bool:
    if len(items) == 2 and index == 0 and all(isinstance(item, str) for item in items):
        return False
    return True


def _shrink_lists(body: dict[str, object]) -> None:
    while _nbytes(_render(body, 0)) > RESPONSE_BUDGET:
        target = _longest_content_list(body)
        if target is None:
            return
        before = len(target)
        _keep_prefix(body, target)
        if len(target) >= before:
            return


def _longest_content_list(node: object) -> list[object] | None:
    best: list[object] | None = None

    def walk(current: object) -> None:
        nonlocal best
        if isinstance(current, dict):
            for value in current.values():
                walk(value)
        elif isinstance(current, list) and current and isinstance(current[0], (dict, list)):
            if best is None or len(current) > len(best):
                best = current
            for item in current:
                walk(item)

    walk(node)
    return best


def _keep_prefix(body: dict[str, object], items: list[object]) -> None:
    original = list(items)
    low = 0
    high = len(original)
    best = 0
    while low <= high:
        mid = (low + high) // 2
        items[:] = original[:mid]
        if _nbytes(_render(body, 0)) <= RESPONSE_BUDGET:
            best = mid
            low = mid + 1
        else:
            high = mid - 1
    items[:] = original[:best]


def _summary(run: RecordedRun) -> dict[str, object]:
    task, cut = _clip(run.task)
    body: dict[str, object] = {
        "run_id": run.run_id,
        "task": task,
        "model": run.model,
        "source": run.source,
        "status": run.status,
        "latency_ms": run.latency_ms,
        "prompt_tokens": run.prompt_tokens,
        "completion_tokens": run.completion_tokens,
        "cached_tokens": run.cached_tokens,
    }
    if run.self_modify is not None:
        body["self_modify"] = run.self_modify
    if run.initial_policy_revision is not None:
        body["initial_policy_revision"] = run.initial_policy_revision
    if run.final_policy_revision is not None:
        body["final_policy_revision"] = run.final_policy_revision
    if cut:
        body["truncated"] = True
    return body


def _render_step(step: Step) -> dict[str, object]:
    if isinstance(step, ModelStep):
        text, cut = _clip(step.text)
        calls = []
        for call in step.calls:
            args = []
            for key, value in call.args:
                short, arg_cut = _clip(value)
                cut = cut or arg_cut
                args.append([key, short])
            calls.append({"tool": call.tool, "args": args})
        body: dict[str, object] = {
            "kind": "model",
            "latency_ms": step.latency_ms,
            "text": text,
            **_token_fields(step.usage),
            **_revision_fields(step.policy_revision),
            **_route_fields(step.route),
            "calls": calls,
        }
        if cut:
            body["truncated"] = True
        return body
    if isinstance(step, PolicyTransition):
        return {"kind": "policy_transition", "action": step.action,
                "previous_revision": step.previous_revision, "policy_revision": step.policy_revision}
    if isinstance(step, ToolStep):
        return {"kind": "tool", "tool": step.tool, "ok": step.ok, "latency_ms": step.latency_ms}
    if isinstance(step, ModelFailure):
        error, cut = _clip(step.error)
        body = {
            "kind": "model_failed",
            "latency_ms": step.latency_ms,
            "error": error,
            **_token_fields(step.usage),
            **_revision_fields(step.policy_revision),
            **_route_fields(step.route),
        }
        if cut:
            body["truncated"] = True
        return body
    raise TypeError(type(step).__name__)
