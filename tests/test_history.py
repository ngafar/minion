from __future__ import annotations

import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

from minion.boundary import Boundary
from minion.history import (
    CallRecord,
    History,
    ModelFailure,
    ModelStep,
    RecordedRun,
    ToolStep,
    Usage,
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
                        None,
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
                        None,
                        None,
                        (
                            ModelStep(4, None, "later", (CallRecord("exec", (("command", "true"),)),)),
                            ToolStep("exec", False, 1),
                        ),
                    ),
                ),
            )
            with sqlite3.connect(path) as conn:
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
            self.assertIsNone(recorded.cost_usd)
            self.assertEqual(recorded.steps, ())

    def test_prices_turn_usage_into_an_exact_cost(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "history.sqlite"
            history = History(path, input_price=1_000_000, output_price=1_000_000)
            try:
                run_id = history.start("cost", "m", "frontier")
                history.model_turn(run_id, 1, Usage(3, 4), "x", ())
                history.finish(run_id, "finished", "x", 1)
            finally:
                history.close()
            recorded = _runs(path)[0]
            self.assertEqual(recorded.cost_usd, 7.0)
            self.assertEqual(recorded.prompt_tokens, 3)
            self.assertEqual(recorded.completion_tokens, 4)
            self.assertEqual(recorded.input_price, 1_000_000)
            self.assertEqual(recorded.output_price, 1_000_000)

    def test_two_turns_sum_and_a_gap_or_failure_clears_the_total(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "history.sqlite"
            history = History(path, input_price=1, output_price=1)
            try:
                full = history.start("full", "m", "llama")
                history.model_turn(full, 1, Usage(1, 2), "a", ())
                history.model_turn(full, 1, Usage(3, 4), "b", ())
                history.finish(full, "finished", "b", 2)
                gap = history.start("gap", "m", "llama")
                history.model_turn(gap, 1, Usage(9, 9), "kept", ())
                history.model_turn(gap, 1, None, "missing", ())
                history.finish(gap, "finished", "missing", 2)
                failed = history.start("failed", "m", "llama")
                history.model_turn(failed, 1, Usage(8, 8), "kept", ())
                history.model_failed(failed, 3, "boom")
                history.finish(failed, "incomplete", "boom", 4)
            finally:
                history.close()
            full_run, gap_run, failed_run = _runs(path)
            self.assertEqual(full_run.prompt_tokens, 4)
            self.assertEqual(full_run.completion_tokens, 6)
            self.assertEqual(full_run.cost_usd, 10 / 1_000_000)
            self.assertIsNone(gap_run.prompt_tokens)
            self.assertIsNone(gap_run.completion_tokens)
            self.assertIsNone(gap_run.cost_usd)
            self.assertEqual(gap_run.steps[0].usage, Usage(9, 9))
            self.assertIsNone(gap_run.steps[1].usage)
            self.assertEqual(gap_run.input_price, 1)
            self.assertIsNone(failed_run.prompt_tokens)
            self.assertIsNone(failed_run.completion_tokens)
            self.assertIsNone(failed_run.cost_usd)
            self.assertEqual(failed_run.steps[0].usage, Usage(8, 8))
            self.assertIsInstance(failed_run.steps[1], ModelFailure)

    def test_missing_usage_stores_null_tokens_and_null_cost(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "history.sqlite"
            history = History(path, input_price=5, output_price=7)
            try:
                run_id = history.start("script", "", "script")
                history.model_turn(run_id, 1, None, "done", ())
                history.finish(run_id, "finished", "done", 1)
            finally:
                history.close()
            recorded = _runs(path)[0]
            self.assertIsNone(recorded.prompt_tokens)
            self.assertIsNone(recorded.completion_tokens)
            self.assertIsNone(recorded.cost_usd)
            self.assertEqual(recorded.input_price, 5)
            self.assertEqual(recorded.output_price, 7)
            self.assertIsNone(recorded.steps[0].usage)

    def test_zero_price_stores_zero_cost_when_usage_exists(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "history.sqlite"
            history = History(path, input_price=0, output_price=0)
            try:
                run_id = history.start("free", "m", "llama")
                history.model_turn(run_id, 1, Usage(3, 4), "x", ())
                history.finish(run_id, "finished", "x", 1)
            finally:
                history.close()
            recorded = _runs(path)[0]
            self.assertEqual(recorded.cost_usd, 0.0)
            self.assertIsNotNone(recorded.cost_usd)

    def test_bad_prices_and_source_raise_before_a_run_row(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            missing = root / "missing.sqlite"
            with self.assertRaises(ValueError):
                History(missing, input_price=1)
            self.assertFalse(missing.exists())
            for prices in ((-1, 1), (float("nan"), 1), (1, float("inf")), (float("-inf"), 0)):
                with self.subTest(prices=prices):
                    target = root / "bad.sqlite"
                    with self.assertRaises(ValueError):
                        History(target, input_price=prices[0], output_price=prices[1])
                    self.assertFalse(target.exists())
            history = History(root / "ok.sqlite")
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
            with sqlite3.connect(path) as conn:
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


class _Done:
    def complete(self, _messages: tuple[object, ...]) -> ModelTurn:
        return ModelTurn("done", ())


def _runs(path: Path) -> tuple[RecordedRun, ...]:
    history = History(path)
    try:
        return history.runs()
    finally:
        history.close()
