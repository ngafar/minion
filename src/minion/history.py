from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import dataclass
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
class ModelStep:
    latency_ms: int
    usage: Usage | None
    text: str
    calls: tuple[CallRecord, ...]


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


Step = ModelStep | ToolStep | ModelFailure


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


_SOURCES = ("script", "llama", "frontier")
_STATUSES = ("finished", "incomplete", "max_steps")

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


class History:
    def __init__(self, path: str | Path) -> None:
        self._conn = sqlite3.connect(path)
        try:
            self._conn.execute(_CREATE)
            self._conn.commit()
        except Exception:
            self._conn.close()
            raise

    def start(self, task: str, model: str, source: str) -> str:
        if source not in _SOURCES:
            raise ValueError(f"unknown source {source}")
        run_id = uuid.uuid4().hex
        self._append(run_id, "run_started", {"task": task, "model": model, "source": source})
        return run_id

    def model_turn(
        self,
        run_id: str,
        latency_ms: int,
        usage: Usage | None,
        text: str,
        calls: tuple[CallRecord, ...],
    ) -> None:
        self._append(
            run_id,
            "model_turn",
            {
                "latency_ms": latency_ms,
                "text": text,
                "calls": [{"tool": call.tool, "args": call.args} for call in calls],
                **_token_fields(usage),
            },
        )

    def tool_result(self, run_id: str, tool: str, ok: bool, latency_ms: int) -> None:
        self._append(run_id, "tool_result", {"tool": tool, "ok": ok, "latency_ms": latency_ms})

    def model_failed(self, run_id: str, latency_ms: int, error: str, usage: Usage | None) -> None:
        self._append(
            run_id,
            "model_failed",
            {"latency_ms": latency_ms, "error": error, **_token_fields(usage)},
        )

    def finish(self, run_id: str, status: str, final: str, latency_ms: int) -> None:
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
    steps: list[Step] = []
    finished: dict[str, object] | None = None
    for kind, payload in events:
        if kind == "run_started":
            if task is None:
                task = _string(payload, "task")
                model = _string(payload, "model")
                source = _source(payload)
            continue
        if kind == "run_finished":
            finished = payload
            continue
        steps.append(_step(kind, payload))
    if task is None or model is None or source is None:
        raise ValueError("invalid event payload")
    recorded_steps = tuple(steps)
    if finished is None:
        return RecordedRun(run_id, task, model, source, None, "", None, None, None, None, recorded_steps)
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
    )


def _step(kind: str, payload: dict[str, object]) -> Step:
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
    )


def _tool_step(payload: dict[str, object]) -> ToolStep:
    ok = payload.get("ok")
    if type(ok) is not bool:
        raise ValueError("invalid event payload")
    return ToolStep(_string(payload, "tool"), ok, _integer(payload, "latency_ms"))


def _failure(payload: dict[str, object]) -> ModelFailure:
    return ModelFailure(_integer(payload, "latency_ms"), _string(payload, "error"), _stored_usage(payload))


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


def render_history(runs: tuple[RecordedRun, ...], run_id: str) -> str:
    if run_id == "":
        payload: object = {"runs": [_summary(run) for run in runs]}
    else:
        chosen = next((run for run in runs if run.run_id == run_id), None)
        if chosen is None:
            raise ValueError("unknown run")
        payload = {**_summary(chosen), "steps": [_render_step(step) for step in chosen.steps]}
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _summary(run: RecordedRun) -> dict[str, object]:
    return {
        "run_id": run.run_id,
        "task": run.task,
        "model": run.model,
        "source": run.source,
        "status": run.status,
        "latency_ms": run.latency_ms,
        "prompt_tokens": run.prompt_tokens,
        "completion_tokens": run.completion_tokens,
        "cached_tokens": run.cached_tokens,
    }


def _render_step(step: Step) -> dict[str, object]:
    if isinstance(step, ModelStep):
        return {
            "kind": "model",
            "latency_ms": step.latency_ms,
            "text": step.text,
            **_token_fields(step.usage),
            "calls": [{"tool": call.tool, "args": call.args} for call in step.calls],
        }
    if isinstance(step, ToolStep):
        return {"kind": "tool", "tool": step.tool, "ok": step.ok, "latency_ms": step.latency_ms}
    if isinstance(step, ModelFailure):
        return {
            "kind": "model_failed",
            "latency_ms": step.latency_ms,
            "error": step.error,
            **_token_fields(step.usage),
        }
    raise TypeError(type(step).__name__)
