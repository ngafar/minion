from __future__ import annotations

import json
import math
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int
    completion_tokens: int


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
    cost_usd: float | None
    input_price: float | None
    output_price: float | None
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


def cost_usd(usage: Usage | None, input_price: float | None, output_price: float | None) -> float | None:
    if usage is None or input_price is None or output_price is None:
        return None
    return (usage.prompt_tokens * input_price + usage.completion_tokens * output_price) / 1_000_000


def _prices(input_price: float | None, output_price: float | None) -> tuple[float | None, float | None]:
    if input_price is None and output_price is None:
        return None, None
    if input_price is None or output_price is None:
        raise ValueError("set both prices or neither")
    return _price(input_price), _price(output_price)


def _price(value: float) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("price must be a finite number that is zero or greater")
    return float(value)


class History:
    def __init__(
        self,
        path: str | Path,
        *,
        input_price: float | None = None,
        output_price: float | None = None,
    ) -> None:
        self._input_price, self._output_price = _prices(input_price, output_price)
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
        if usage is None:
            prompt: int | None = None
            completion: int | None = None
        else:
            prompt = usage.prompt_tokens
            completion = usage.completion_tokens
        self._append(
            run_id,
            "model_turn",
            {
                "latency_ms": latency_ms,
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "text": text,
                "calls": [{"tool": call.tool, "args": call.args} for call in calls],
            },
        )

    def tool_result(self, run_id: str, tool: str, ok: bool, latency_ms: int) -> None:
        self._append(run_id, "tool_result", {"tool": tool, "ok": ok, "latency_ms": latency_ms})

    def model_failed(self, run_id: str, latency_ms: int, error: str) -> None:
        self._append(run_id, "model_failed", {"latency_ms": latency_ms, "error": error})

    def finish(self, run_id: str, status: str, final: str, latency_ms: int) -> None:
        if status not in _STATUSES:
            raise ValueError(f"unknown status {status}")
        usage = self._usage_total(run_id)
        prompt = None if usage is None else usage.prompt_tokens
        completion = None if usage is None else usage.completion_tokens
        self._append(
            run_id,
            "run_finished",
            {
                "status": status,
                "final": final,
                "latency_ms": latency_ms,
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "cost_usd": cost_usd(usage, self._input_price, self._output_price),
                "input_price": self._input_price,
                "output_price": self._output_price,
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
        complete = True
        for kind, payload in rows:
            if not isinstance(payload, str):
                raise ValueError("invalid event payload")
            parsed = _object(payload)
            if kind == "model_failed":
                _failure(parsed)
                complete = False
                continue
            step = _model_step(parsed)
            if step.usage is None:
                complete = False
                continue
            prompt += step.usage.prompt_tokens
            completion += step.usage.completion_tokens
        if not complete:
            return None
        return Usage(prompt, completion)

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
        return RecordedRun(run_id, task, model, source, None, "", None, None, None, None, None, None, recorded_steps)
    prompt, completion = _int_pair(finished, "prompt_tokens", "completion_tokens")
    input_price, output_price = _number_pair(finished, "input_price", "output_price")
    return RecordedRun(
        run_id,
        task,
        model,
        source,
        _status(finished),
        _string(finished, "final"),
        _integer(finished, "latency_ms"),
        prompt,
        completion,
        _number(finished, "cost_usd"),
        input_price,
        output_price,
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
    prompt, completion = _int_pair(payload, "prompt_tokens", "completion_tokens")
    usage = None if prompt is None or completion is None else Usage(prompt, completion)
    return ModelStep(
        _integer(payload, "latency_ms"),
        usage,
        _string(payload, "text"),
        _calls(payload.get("calls")),
    )


def _tool_step(payload: dict[str, object]) -> ToolStep:
    ok = payload.get("ok")
    if type(ok) is not bool:
        raise ValueError("invalid event payload")
    return ToolStep(_string(payload, "tool"), ok, _integer(payload, "latency_ms"))


def _failure(payload: dict[str, object]) -> ModelFailure:
    return ModelFailure(_integer(payload, "latency_ms"), _string(payload, "error"))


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


def _int_pair(payload: dict[str, object], left: str, right: str) -> tuple[int | None, int | None]:
    first = _maybe_int(payload, left)
    second = _maybe_int(payload, right)
    if (first is None) != (second is None):
        raise ValueError("invalid event payload")
    return first, second


def _maybe_int(payload: dict[str, object], key: str) -> int | None:
    if key not in payload:
        raise ValueError("invalid event payload")
    value = payload[key]
    if value is None:
        return None
    if type(value) is not int:
        raise ValueError("invalid event payload")
    return value


def _number(payload: dict[str, object], key: str) -> float | None:
    if key not in payload:
        raise ValueError("invalid event payload")
    return _finite(payload[key])


def _number_pair(payload: dict[str, object], left: str, right: str) -> tuple[float | None, float | None]:
    first = _number(payload, left)
    second = _number(payload, right)
    if (first is None) != (second is None):
        raise ValueError("invalid event payload")
    return first, second


def _finite(value: object) -> float | None:
    if value is None:
        return None
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("invalid event payload")
    return float(value)
