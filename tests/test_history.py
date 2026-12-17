from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path

from minion.boundary import Boundary
from minion.history import (
    CallRecord,
    History,
    ModelFailure,
    ModelStep,
    RESPONSE_BUDGET,
    RecordedRun,
    ToolStep,
    Usage,
    render_history,
)
from minion.loop import ModelError, ModelStopped, ModelTurn, Read, run


class HistoryTests(unittest.TestCase):
    def test_two_runs_reopen_in_order(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "history.sqlite"
            first = History(path)
            try:
                one = first.start("first", "model-a", "script")
                first.model_turn(
                    one,
                    5,
                    Usage(3, 4),
                    "hello",
                    (CallRecord("read", (("path", "a.txt"),)),),
                )
                first.tool_result(one, "read", True, 2)
                first.finish(one, "finished", "hello", 9)
                two = first.start("second", "llama-model", "llama")
                first.model_turn(two, 4, None, "later", (CallRecord("exec", (("command", "true"),)),))
                first.tool_result(two, "exec", False, 1)
                first.finish(two, "incomplete", "later", 8)
                while_open = History(path)
                try:
                    seen = while_open.runs()
                finally:
                    while_open.close()
            finally:
                first.close()
            self.assertEqual(seen, _runs(path))
            self.assertEqual(
                seen,
                (
                    RecordedRun(
                        one,
                        "first",
                        "model-a",
                        "script",
                        "finished",
                        "hello",
                        9,
                        3,
                        4,
                        None,
                        (
                            ModelStep(5, Usage(3, 4), "hello", (CallRecord("read", (("path", "a.txt"),)),)),
                            ToolStep("read", True, 2),
                        ),
                    ),
                    RecordedRun(
                        two,
                        "second",
                        "llama-model",
                        "llama",
                        "incomplete",
                        "later",
                        8,
                        None,
                        None,
                        None,
                        (
                            ModelStep(4, None, "later", (CallRecord("exec", (("command", "true"),)),)),
                            ToolStep("exec", False, 1),
                        ),
                    ),
                ),
            )
            with closing(sqlite3.connect(path)) as conn, conn:
                self.assertEqual(conn.execute("PRAGMA journal_mode").fetchone()[0], "delete")
                stamp = conn.execute("SELECT at FROM events ORDER BY id LIMIT 1").fetchone()[0]
            parsed = datetime.fromisoformat(stamp)
            self.assertIsNotNone(parsed.tzinfo)
            self.assertEqual(parsed.utcoffset(), timedelta(0))

    def test_start_without_finish_reopens_with_no_status(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "history.sqlite"
            history = History(path)
            try:
                run_id = history.start("orphan", "", "frontier")
            finally:
                history.close()
            recorded = _runs(path)[0]
            self.assertEqual(recorded.run_id, run_id)
            self.assertIsNone(recorded.status)
            self.assertEqual(recorded.final, "")
            self.assertIsNone(recorded.latency_ms)
            self.assertIsNone(recorded.prompt_tokens)
            self.assertIsNone(recorded.completion_tokens)
            self.assertIsNone(recorded.cached_tokens)
            self.assertEqual(recorded.steps, ())

    def test_cached_tokens_stay_separate_from_prompt_tokens(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "history.sqlite"
            history = History(path)
            try:
                present = history.start("present", "m", "frontier")
                history.model_turn(present, 1, Usage(10, 4, 7), "a", ())
                history.model_turn(present, 1, Usage(3, 1, 0), "b", ())
                history.finish(present, "finished", "b", 2)
                missing = history.start("missing", "m", "frontier")
                history.model_turn(missing, 1, Usage(10, 4, 7), "a", ())
                history.model_turn(missing, 1, Usage(3, 1, None), "b", ())
                history.finish(missing, "finished", "b", 2)
                unknown = history.start("unknown", "m", "script")
                history.model_turn(unknown, 1, None, "done", ())
                history.finish(unknown, "finished", "done", 1)
            finally:
                history.close()
            present_run, missing_run, unknown_run = _runs(path)
            self.assertEqual(present_run.prompt_tokens, 13)
            self.assertEqual(present_run.completion_tokens, 5)
            self.assertEqual(present_run.cached_tokens, 7)
            self.assertEqual(present_run.steps[0].usage, Usage(10, 4, 7))
            self.assertEqual(present_run.steps[1].usage, Usage(3, 1, 0))
            self.assertEqual(missing_run.prompt_tokens, 13)
            self.assertEqual(missing_run.completion_tokens, 5)
            self.assertIsNone(missing_run.cached_tokens)
            self.assertEqual(missing_run.steps[1].usage, Usage(3, 1, None))
            self.assertIsNone(unknown_run.prompt_tokens)
            self.assertIsNone(unknown_run.completion_tokens)
            self.assertIsNone(unknown_run.cached_tokens)
            self.assertIsNone(unknown_run.steps[0].usage)

    def test_known_failure_usage_is_kept_and_an_unknown_call_clears_the_total(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "history.sqlite"
            history = History(path)
            try:
                counted = history.start("counted", "m", "llama")
                history.model_turn(counted, 1, Usage(2, 3, 1), "a", ())
                history.model_failed(counted, 2, "cut short", Usage(4, 5, 0))
                history.finish(counted, "incomplete", "cut short", 3)
                gap = history.start("gap", "m", "llama")
                history.model_turn(gap, 1, Usage(8, 8, 2), "kept", ())
                history.model_failed(gap, 3, "boom", None)
                history.finish(gap, "incomplete", "boom", 4)
            finally:
                history.close()
            counted_run, gap_run = _runs(path)
            self.assertEqual(counted_run.prompt_tokens, 6)
            self.assertEqual(counted_run.completion_tokens, 8)
            self.assertEqual(counted_run.cached_tokens, 1)
            self.assertEqual(counted_run.steps[0].usage, Usage(2, 3, 1))
            self.assertIsInstance(counted_run.steps[1], ModelFailure)
            assert isinstance(counted_run.steps[1], ModelFailure)
            self.assertEqual(counted_run.steps[1].usage, Usage(4, 5, 0))
            self.assertIsNone(gap_run.prompt_tokens)
            self.assertIsNone(gap_run.completion_tokens)
            self.assertIsNone(gap_run.cached_tokens)
            self.assertEqual(gap_run.steps[0].usage, Usage(8, 8, 2))
            assert isinstance(gap_run.steps[1], ModelFailure)
            self.assertIsNone(gap_run.steps[1].usage)

    def test_unknown_source_raises_before_a_run_row(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            history = History(Path(raw) / "ok.sqlite")
            try:
                with self.assertRaises(ValueError):
                    history.start("task", "m", "other")
                self.assertEqual(history.runs(), ())
            finally:
                history.close()

    def test_bad_payload_and_non_database_raise(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            path = root / "history.sqlite"
            history = History(path)
            try:
                history.start("task", "m", "script")
            finally:
                history.close()
            with closing(sqlite3.connect(path)) as conn, conn:
                conn.execute("UPDATE events SET payload = ? WHERE kind = 'run_started'", ("[]",))
            reopened = History(path)
            try:
                with self.assertRaises(ValueError):
                    reopened.runs()
            finally:
                reopened.close()
            junk = root / "notes.txt"
            junk.write_bytes(b"not a database")
            with self.assertRaises(sqlite3.DatabaseError):
                History(junk)


class RunHistoryTests(unittest.TestCase):
    def test_clock_steps_are_positive_multiples_of_one_second(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            (root / "a.txt").write_text("one")
            path = root / "history.sqlite"

            class Clock:
                def __init__(self) -> None:
                    self.now = 0.0

                def __call__(self) -> float:
                    self.now += 1.0
                    return self.now

            class ReadThenDone:
                def __init__(self) -> None:
                    self.step = 0

                def complete(self, _messages: tuple[object, ...]) -> ModelTurn:
                    self.step += 1
                    if self.step == 1:
                        return ModelTurn("", (Read("a.txt"),))
                    return ModelTurn("done", ())

            history = History(path)
            try:
                result = run(
                    ReadThenDone(),
                    Boundary.create(root),
                    "read it",
                    history=history,
                    clock=Clock(),
                    source="script",
                )
            finally:
                history.close()
            self.assertEqual(result.status, "finished")
            recorded = _runs(path)[0]
            self.assertIsNotNone(recorded.latency_ms)
            assert recorded.latency_ms is not None
            self.assertGreater(recorded.latency_ms, 0)
            self.assertEqual(recorded.latency_ms % 1000, 0)
            self.assertGreater(len(recorded.steps), 0)
            for step in recorded.steps:
                self.assertGreater(step.latency_ms, 0)
                self.assertEqual(step.latency_ms % 1000, 0)

    def test_clock_is_not_sampled_without_history(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)

            class Boom:
                def __call__(self) -> float:
                    raise AssertionError("clock")

            class Done:
                def complete(self, _messages: tuple[object, ...]) -> ModelTurn:
                    return ModelTurn("done", ())

            result = run(Done(), Boundary.create(root), "task", clock=Boom())
            self.assertEqual(result.status, "finished")
            self.assertEqual(result.final, "done")

    def test_bad_max_steps_leaves_no_run_row(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            path = root / "history.sqlite"
            history = History(path)
            try:
                with self.assertRaises(ValueError):
                    run(
                        _Done(),
                        Boundary.create(root),
                        "task",
                        max_steps=0,
                        history=history,
                        source="script",
                    )
            finally:
                history.close()
            self.assertEqual(_runs(path), ())

    def test_model_stopped_records_a_failure(self) -> None:
        cases = (
            ModelStopped("script ended before a terminal turn"),
            ModelError("model response was cut short"),
        )
        for exc in cases:
            with self.subTest(error=type(exc).__name__):
                with tempfile.TemporaryDirectory() as raw:
                    root = Path(raw)
                    path = root / "history.sqlite"

                    class Stop:
                        def complete(self, _messages: tuple[object, ...]) -> ModelTurn:
                            raise exc

                    history = History(path)
                    try:
                        result = run(Stop(), Boundary.create(root), "stop", history=history, source="script")
                    finally:
                        history.close()
                    self.assertEqual(result.status, "incomplete")
                    self.assertEqual(result.final, str(exc))
                    recorded = _runs(path)[0]
                    self.assertEqual(recorded.status, "incomplete")
                    self.assertEqual(recorded.final, str(exc))
                    self.assertIsNone(recorded.prompt_tokens)
                    self.assertEqual(len(recorded.steps), 1)
                    self.assertIsInstance(recorded.steps[0], ModelFailure)
                    assert isinstance(recorded.steps[0], ModelFailure)
                    self.assertEqual(recorded.steps[0].error, str(exc))
                    self.assertIsNone(recorded.steps[0].usage)
                    self.assertIsNone(recorded.prompt_tokens)

    def test_failed_turn_keeps_known_usage_and_does_not_edit(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            target = root / "a.txt"
            target.write_text("keep")
            path = root / "history.sqlite"

            class CutOff:
                def complete(self, _messages: tuple[object, ...]) -> ModelTurn:
                    raise ModelError("model response was cut short", Usage(4, 5, 2))

            history = History(path)
            try:
                result = run(CutOff(), Boundary.create(root), "edit it", history=history, source="llama", model_name="m")
            finally:
                history.close()
            self.assertEqual(result.status, "incomplete")
            self.assertEqual(target.read_text(), "keep")
            recorded = _runs(path)[0]
            self.assertEqual(recorded.prompt_tokens, 4)
            self.assertEqual(recorded.completion_tokens, 5)
            self.assertEqual(recorded.cached_tokens, 2)
            self.assertEqual(recorded.model, "m")
            self.assertEqual(recorded.source, "llama")
            self.assertEqual(len(recorded.steps), 1)
            assert isinstance(recorded.steps[0], ModelFailure)
            self.assertEqual(recorded.steps[0].usage, Usage(4, 5, 2))
            self.assertEqual(recorded.steps[0].error, "model response was cut short")

    def test_max_steps_is_recorded(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            (root / "a.txt").write_text("x")
            path = root / "history.sqlite"

            class AlwaysRead:
                def complete(self, _messages: tuple[object, ...]) -> ModelTurn:
                    return ModelTurn("", (Read("a.txt"),))

            history = History(path)
            try:
                result = run(
                    AlwaysRead(),
                    Boundary.create(root),
                    "loop",
                    max_steps=1,
                    history=history,
                    source="script",
                )
            finally:
                history.close()
            self.assertEqual(result.status, "max_steps")
            self.assertEqual(result.final, "")
            recorded = _runs(path)[0]
            self.assertEqual(recorded.status, "max_steps")
            self.assertEqual(recorded.final, "")
            self.assertEqual(recorded.steps[0].calls, (CallRecord("read", (("path", "a.txt"),)),))
            self.assertIsInstance(recorded.steps[1], ToolStep)
            assert isinstance(recorded.steps[1], ToolStep)
            self.assertTrue(recorded.steps[1].ok)


class RenderHistoryTests(unittest.TestCase):
    def test_many_calls_stay_inside_the_response_budget(self) -> None:
        calls = tuple(
            CallRecord("edit", (("path", "f.txt"), ("old", "z"), ("new", "z"))) for _ in range(2000)
        )
        recorded = RecordedRun(
            "run-1",
            "task",
            "m",
            "script",
            "finished",
            "ok",
            1,
            1,
            1,
            0,
            (ModelStep(1, Usage(1, 1, 0), "go", calls),),
        )
        raw = render_history((recorded,), "run-1", 1, 0)
        body = json.loads(raw)
        self.assertLessEqual(len(raw.encode()), RESPONSE_BUDGET)
        self.assertEqual(RESPONSE_BUDGET, 32 * 1024)
        self.assertTrue(body["truncated"])
        self.assertLess(len(body["steps"][0]["calls"]), 2000)
        self.assertEqual(body["step_count"], 1)
        self.assertEqual(len(recorded.steps[0].calls), 2000)

    def test_list_omits_steps_and_detail_includes_each_kind(self) -> None:
        task = "caf\u00e9"
        finished = RecordedRun(
            "run-1",
            task,
            "model",
            "script",
            "finished",
            "hello",
            9,
            4,
            5,
            0,
            (
                ModelStep(5, Usage(3, 4, 0), "hello", (CallRecord("read", (("path", "a.txt"),)),)),
                ToolStep("read", True, 2),
                ModelFailure(7, "boom", Usage(1, 1, None)),
            ),
        )
        open_run = RecordedRun("run-2", "open", "m", "llama", None, "", None, None, None, None, ())
        listed_raw = render_history((finished, open_run), "")
        detail_raw = render_history((finished, open_run), "run-1")
        self.assertNotIn(" ", listed_raw)
        self.assertNotIn(" ", detail_raw)
        self.assertIn(task, listed_raw)
        self.assertNotIn("\\u00e9", listed_raw)
        listed = json.loads(listed_raw)
        detail = json.loads(detail_raw)
        self.assertEqual(
            listed,
            {
                "runs": [
                    {
                        "run_id": "run-1",
                        "task": task,
                        "model": "model",
                        "source": "script",
                        "status": "finished",
                        "latency_ms": 9,
                        "prompt_tokens": 4,
                        "completion_tokens": 5,
                        "cached_tokens": 0,
                    },
                    {
                        "run_id": "run-2",
                        "task": "open",
                        "model": "m",
                        "source": "llama",
                        "status": None,
                        "latency_ms": None,
                        "prompt_tokens": None,
                        "completion_tokens": None,
                        "cached_tokens": None,
                    },
                ]
            },
        )
        self.assertEqual(
            detail,
            {
                "run_id": "run-1",
                "task": task,
                "model": "model",
                "source": "script",
                "status": "finished",
                "latency_ms": 9,
                "prompt_tokens": 4,
                "completion_tokens": 5,
                "cached_tokens": 0,
                "steps": [
                    {
                        "kind": "model",
                        "latency_ms": 5,
                        "text": "hello",
                        "prompt_tokens": 3,
                        "completion_tokens": 4,
                        "cached_tokens": 0,
                        "calls": [{"tool": "read", "args": [["path", "a.txt"]]}],
                    },
                    {"kind": "tool", "tool": "read", "ok": True, "latency_ms": 2},
                    {
                        "kind": "model_failed",
                        "latency_ms": 7,
                        "error": "boom",
                        "prompt_tokens": 1,
                        "completion_tokens": 1,
                        "cached_tokens": None,
                    },
                ],
                "step_offset": 0,
                "step_count": 3,
            },
        )
        with self.assertRaises(ValueError) as caught:
            render_history((finished,), "missing")
        self.assertEqual(str(caught.exception), "unknown run")
        for key in _keys(listed) + _keys(detail):
            self.assertNotIn(key.lower(), {"cost", "price", "dollars", "usd"})


class _Done:
    def complete(self, _messages: tuple[object, ...]) -> ModelTurn:
        return ModelTurn("done", ())


def _keys(value: object) -> list[str]:
    found: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            found.append(str(key))
            found.extend(_keys(item))
    elif isinstance(value, list):
        for item in value:
            found.extend(_keys(item))
    return found


def _runs(path: Path) -> tuple[RecordedRun, ...]:
    history = History(path)
    try:
        return history.runs()
    finally:
        history.close()
