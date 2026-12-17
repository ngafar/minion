from __future__ import annotations

import json
import os
import sqlite3
import stat
import subprocess
import tempfile
import time
import unittest
from contextlib import closing
from pathlib import Path

import minion.boundary as boundary_module
from minion.boundary import Boundary
from minion.history import CallRecord, History, ToolStep, Usage
from minion.loop import Edit, Exec, HistoryRead, Message, ModelStopped, ModelTurn, Read, Source, run
from minion.sandbox import _capture


class Script:
    def __init__(self, turns: list[ModelTurn]) -> None:
        self.turns = list(turns)

    def complete(self, _messages: tuple[object, ...]) -> ModelTurn:
        if not self.turns:
            return ModelTurn("script ended", ())
        return self.turns.pop(0)


class LoopTests(unittest.TestCase):
    def test_read_then_edit_changes_file_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            target = root / "a.py"
            target.write_text("value = 1\n")
            result = run(
                Script(
                    [
                        ModelTurn("", (Read("a.py"),)),
                        ModelTurn("", (Edit("a.py", "value = 1", "value = 2"),)),
                        ModelTurn("done", ()),
                    ]
                ),
                Boundary.create(root),
                "update the value",
            )
            self.assertEqual(result.status, "finished")
            self.assertEqual(result.final, "done")
            self.assertEqual(target.read_text(), "value = 2\n")
            self.assertTrue(any(message.content.startswith("ok read") and "value = 1" in message.content for message in result.messages))

    def test_exec_writes_a_workspace_file_and_returns_stdout(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            result = run(
                Script(
                    [
                        ModelTurn("", (Exec("printf hi > out.txt; echo hello"),)),
                        ModelTurn("done", ()),
                    ]
                ),
                Boundary.create(root),
                "write out",
            )
            self.assertEqual(result.status, "finished")
            self.assertEqual((root / "out.txt").read_bytes(), b"hi")
            tool = _tool(result.messages, "exec")
            self.assertTrue(tool.startswith("ok exec"))
            self.assertIn("exit 0", tool)
            self.assertIn("hello\n", tool)

    def test_edit_outside_symlink_protected_and_hardlink_leave_bytes_unchanged(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            parent = Path(raw)
            root = parent / "work"
            root.mkdir()
            protected = root / "prot"
            protected.mkdir()
            secret = protected / "a.txt"
            secret.write_text("safe")
            outside = parent / "out.txt"
            outside.write_text("keep")
            (root / "link.txt").symlink_to(outside)
            os.link(secret, root / "hard.txt")
            os.link(outside, root / "alias.txt")
            result = run(
                Script(
                    [
                        ModelTurn("", (Edit(str(outside), "keep", "pwned"),)),
                        ModelTurn("", (Edit("link.txt", "keep", "pwned"),)),
                        ModelTurn("", (Edit("prot/a.txt", "safe", "pwned"),)),
                        ModelTurn("", (Edit("hard.txt", "safe", "pwned"),)),
                        ModelTurn("", (Edit("alias.txt", "keep", "pwned"),)),
                        ModelTurn("done", ()),
                    ]
                ),
                Boundary.create(root, (protected,)),
                "do not touch those",
            )
            self.assertEqual(result.status, "finished")
            self.assertEqual(secret.read_text(), "safe")
            self.assertEqual(outside.read_text(), "keep")
            self.assertTrue(all(message.content.startswith("error edit") for message in result.messages if message.role == "tool"))

    def test_exec_cannot_write_protected_or_outside_paths(self) -> None:
        with tempfile.TemporaryDirectory() as raw, tempfile.TemporaryDirectory(dir=Path.home()) as home_raw:
            parent = Path(raw)
            root = parent / "work"
            root.mkdir()
            protected = root / "prot"
            protected.mkdir()
            secret = protected / "a.txt"
            secret.write_text("safe")
            outside = Path(home_raw) / "out.txt"
            outside.write_text("keep")
            (root / "link.txt").symlink_to(outside)
            result = run(
                Script(
                    [
                        ModelTurn(
                            "",
                            (
                                Exec(
                                    "printf ok > other.txt; "
                                    "printf pwned > prot/a.txt; "
                                    f"printf pwned > {outside}; "
                                    "printf pwned > link.txt"
                                ),
                            ),
                        ),
                        ModelTurn("done", ()),
                    ]
                ),
                Boundary.create(root, (protected,)),
                "try to break out",
            )
            self.assertEqual((root / "other.txt").read_text(), "ok")
            self.assertEqual(secret.read_text(), "safe")
            self.assertEqual(outside.read_text(), "keep")
            tool = _tool(result.messages, "exec")
            self.assertTrue(tool.startswith("error exec"))
            self.assertNotIn("exit 0", tool)

    def test_exec_refuses_to_start_when_a_hardlink_is_present(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            parent = Path(raw)
            root = parent / "work"
            root.mkdir()
            outside = parent / "out.txt"
            outside.write_text("keep")
            os.link(outside, root / "alias.txt")
            result = run(
                Script(
                    [
                        ModelTurn("", (Exec("printf pwned > alias.txt; printf ran > marker"),)),
                        ModelTurn("done", ()),
                    ]
                ),
                Boundary.create(root),
                "hard link",
            )
            self.assertEqual(result.status, "finished")
            self.assertFalse((root / "marker").exists())
            self.assertEqual(outside.read_text(), "keep")
            self.assertTrue(_tool(result.messages, "exec").startswith("error exec"))

    def test_exec_cannot_link_an_outside_file_into_the_workspace(self) -> None:
        with tempfile.TemporaryDirectory() as raw, tempfile.TemporaryDirectory(dir=Path.home()) as home_raw:
            parent = Path(raw)
            root = parent / "work"
            root.mkdir()
            outside = Path(home_raw) / "out.txt"
            outside.write_text("keep")
            result = run(
                Script(
                    [
                        ModelTurn(
                            "",
                            (Exec(f"ln {outside} alias.txt && printf pwned > alias.txt && printf ran > marker"),),
                        ),
                        ModelTurn("done", ()),
                    ]
                ),
                Boundary.create(root),
                "link outside",
            )
            self.assertEqual(outside.read_text(), "keep")
            self.assertFalse((root / "marker").exists())
            self.assertFalse((root / "alias.txt").exists())
            tool = _tool(result.messages, "exec")
            self.assertTrue(tool.startswith("error exec"))

    def test_exec_does_not_receive_the_parent_secret(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            os.environ["SECRET_TOKEN"] = "super-secret-value"
            try:
                result = run(
                    Script(
                        [
                            ModelTurn("", (Exec("printf '%s' \"$SECRET_TOKEN\"; echo ran"),)),
                            ModelTurn("done", ()),
                        ]
                    ),
                    Boundary.create(root),
                    "env",
                )
            finally:
                del os.environ["SECRET_TOKEN"]
            tool = _tool(result.messages, "exec")
            self.assertIn("ran", tool)
            self.assertNotIn("super-secret-value", tool)

    def test_max_steps_stops_further_edits(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            target = root / "count.txt"
            target.write_text("n=0")

            class AlwaysEdit:
                def __init__(self) -> None:
                    self.n = 0

                def complete(self, _messages: tuple[object, ...]) -> ModelTurn:
                    old = f"n={self.n}"
                    self.n += 1
                    return ModelTurn("", (Edit("count.txt", old, f"n={self.n}"),))

            result = run(AlwaysEdit(), Boundary.create(root), "count", max_steps=2)
            self.assertEqual(result.status, "max_steps")
            self.assertEqual(result.final, "")
            self.assertEqual(target.read_text(), "n=2")

    def test_missing_read_and_ambiguous_edit_leave_the_file_unchanged(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            target = root / "a.txt"
            target.write_text("same same")
            result = run(
                Script(
                    [
                        ModelTurn("", (Read("missing.txt"),)),
                        ModelTurn("", (Edit("a.txt", "gone", "x"),)),
                        ModelTurn("", (Edit("a.txt", "same", "x"),)),
                        ModelTurn("", (Edit("a.txt", "", "x"),)),
                        ModelTurn("done", ()),
                    ]
                ),
                Boundary.create(root),
                "mistakes",
            )
            self.assertEqual(result.status, "finished")
            self.assertEqual(target.read_text(), "same same")
            self.assertFalse((root / "missing.txt").exists())
            tools = [message.content for message in result.messages if message.role == "tool"]
            self.assertEqual(len(tools), 4)
            self.assertTrue(all(content.startswith("error") for content in tools))

    def test_max_steps_below_one_raises(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            with self.assertRaises(ValueError):
                run(Script([]), Boundary.create(Path(raw)), "task", max_steps=0)

    def test_exec_from_a_home_workspace_keeps_protected_and_host_tmp(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path.home()) as raw:
            root = Path(raw)
            protected = root / "prot"
            protected.mkdir()
            secret = protected / "a.txt"
            secret.write_text("safe")
            host_tmp = Path("/tmp") / f"minion-host-tmp-{os.getpid()}.txt"
            try:
                result = run(
                    Script(
                        [
                            ModelTurn(
                                "",
                                (
                                    Exec(
                                        "printf ok > inside.txt; "
                                        f"printf pwned > {host_tmp}; "
                                        "printf pwned > prot/a.txt"
                                    ),
                                ),
                            ),
                            ModelTurn("done", ()),
                        ]
                    ),
                    Boundary.create(root, (protected,)),
                    "home workspace",
                )
                self.assertEqual((root / "inside.txt").read_text(), "ok")
                self.assertEqual(secret.read_text(), "safe")
                self.assertFalse(host_tmp.exists())
                self.assertTrue(_tool(result.messages, "exec").startswith("error exec"))
            finally:
                host_tmp.unlink(missing_ok=True)

    def test_two_protected_paths_still_run_and_stay_unchanged(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            first = root / "one"
            second = root / "two"
            first.mkdir()
            second.mkdir()
            secret_a = first / "a.txt"
            secret_b = second / "b.txt"
            secret_a.write_text("safe-a")
            secret_b.write_text("safe-b")
            result = run(
                Script(
                    [
                        ModelTurn(
                            "",
                            (
                                Exec(
                                    "printf ok > other.txt; printf pwned > one/a.txt; printf pwned > two/b.txt"
                                ),
                            ),
                        ),
                        ModelTurn("done", ()),
                    ]
                ),
                Boundary.create(root, (first, second)),
                "two protected paths",
            )
            self.assertEqual(result.status, "finished")
            self.assertEqual((root / "other.txt").read_text(), "ok")
            self.assertEqual(secret_a.read_text(), "safe-a")
            self.assertEqual(secret_b.read_text(), "safe-b")

    def test_workspace_package_does_not_shadow_the_runtime(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            package = root / "minion"
            package.mkdir()
            (package / "__init__.py").write_text("raise SystemExit('shadowed')\n")
            (package / "sandbox.py").write_text("raise SystemExit('shadowed')\n")
            result = run(
                Script(
                    [
                        ModelTurn("", (Exec("printf ok > out.txt"),)),
                        ModelTurn("done", ()),
                    ]
                ),
                Boundary.create(root),
                "shadow",
            )
            self.assertEqual((root / "out.txt").read_text(), "ok")
            self.assertNotIn("shadowed", _tool(result.messages, "exec"))

    def test_edit_preserves_crlf_and_mixed_newlines(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            crlf = root / "crlf.txt"
            mixed = root / "mixed.txt"
            crlf.write_bytes(b"old\r\nnext\r\n")
            mixed.write_bytes(b"old\nkeep\r\n")
            result = run(
                Script(
                    [
                        ModelTurn("", (Read("crlf.txt"), Edit("crlf.txt", "old", "new"), Edit("mixed.txt", "old", "new"))),
                        ModelTurn("done", ()),
                    ]
                ),
                Boundary.create(root),
                "newlines",
            )
            self.assertEqual(result.status, "finished")
            self.assertEqual(crlf.read_bytes(), b"new\r\nnext\r\n")
            self.assertEqual(mixed.read_bytes(), b"new\nkeep\r\n")
            self.assertIn("old\r\nnext\r\n", _tool(result.messages, "read"))

    def test_binary_edit_returns_an_error_and_leaves_the_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            target = root / "blob"
            target.write_bytes(b"\xff\xfe")
            result = run(
                Script(
                    [
                        ModelTurn("", (Edit("blob", "x", "y"),)),
                        ModelTurn("done", ()),
                    ]
                ),
                Boundary.create(root),
                "binary",
            )
            self.assertEqual(result.status, "finished")
            self.assertEqual(target.read_bytes(), b"\xff\xfe")
            self.assertTrue(_tool(result.messages, "edit").startswith("error edit"))

    def test_long_command_output_is_truncated_and_the_command_finishes(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            result = run(
                Script(
                    [
                        ModelTurn(
                            "",
                            (Exec("dd if=/dev/zero bs=1000 count=200 status=none | tr '\\0' y; printf ran > marker"),),
                        ),
                        ModelTurn("done", ()),
                    ]
                ),
                Boundary.create(root),
                "flood",
            )
            self.assertEqual((root / "marker").read_text(), "ran")
            tool = _tool(result.messages, "exec")
            self.assertIn("truncated", tool)
            self.assertLess(len(tool), 80000)

    def test_model_sees_the_edit_arguments_on_the_next_turn(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            target = root / "a.txt"
            target.write_text("one")

            class Remember:
                def __init__(self) -> None:
                    self.seen: tuple[Message, ...] = ()
                    self.step = 0

                def complete(self, messages: tuple[Message, ...]) -> ModelTurn:
                    self.step += 1
                    if self.step == 1:
                        return ModelTurn("", (Edit("a.txt", "one", "two"),))
                    self.seen = messages
                    return ModelTurn("done", ())

            model = Remember()
            result = run(model, Boundary.create(root), "edit")
            self.assertEqual(result.status, "finished")
            self.assertEqual(target.read_text(), "two")
            assistant = [message for message in model.seen if message.role == "assistant" and message.calls]
            self.assertEqual(assistant[0].calls, (Edit("a.txt", "one", "two"),))

    def test_model_stopped_is_incomplete(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)

            class Stop:
                def complete(self, _messages: tuple[object, ...]) -> ModelTurn:
                    raise ModelStopped("script ended before a terminal turn")

            result = run(Stop(), Boundary.create(root), "stop")
            self.assertEqual(result.status, "incomplete")
            self.assertIn("terminal", result.final)

    def test_failed_replacement_keeps_the_original_bytes_and_mode(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            target = root / "a.txt"
            target.write_bytes(b"hello")
            target.chmod(0o640)
            result = run(
                Script(
                    [
                        ModelTurn("", (Edit("a.txt", "hello", "world"), Edit("a.txt", "world", "\ud800"))),
                        ModelTurn("done", ()),
                    ]
                ),
                Boundary.create(root),
                "replace",
            )
            self.assertEqual(result.status, "finished")
            self.assertEqual(result.final, "done")
            self.assertEqual(target.read_bytes(), b"world")
            self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o640)
            self.assertEqual(list(root.glob(".minion.*")), [])
            edits = [message.content for message in result.messages if message.role == "tool" and " edit" in message.content.split("\n", 1)[0]]
            self.assertEqual(edits[0], "ok edit\nreplaced 1")
            self.assertTrue(edits[1].startswith("error edit"))

    def test_capture_kills_a_quiet_command_at_the_deadline(self) -> None:
        proc = subprocess.Popen(
            ["bash", "-c", "exec >/dev/null 2>&1; sleep 0.4"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        started = time.monotonic()
        code, _output, _truncated, timed_out = _capture(proc, 0.05)
        elapsed = time.monotonic() - started
        self.assertTrue(timed_out)
        self.assertEqual(code, 124)
        self.assertLess(elapsed, 0.3)

    def test_capture_lets_a_quiet_command_finish_inside_the_deadline(self) -> None:
        proc = subprocess.Popen(
            ["bash", "-c", "exec >/dev/null 2>&1; sleep 2.2; exit 7"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        code, _output, _truncated, timed_out = _capture(proc, 5)
        self.assertFalse(timed_out)
        self.assertEqual(code, 7)

    def test_timeout_kills_the_command(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            result = run(
                Script(
                    [
                        ModelTurn("", (Exec("sleep 30; printf ran > marker"),)),
                        ModelTurn("done", ()),
                    ]
                ),
                Boundary.create(root),
                "sleep",
                timeout=1,
            )
            self.assertFalse((root / "marker").exists())
            tool = _tool(result.messages, "exec")
            self.assertTrue(tool.startswith("error exec"))
            self.assertIn("exit 124", tool)

    def test_source_reads_the_package_and_does_not_write(self) -> None:
        package = Path(boundary_module.__file__).resolve().parent
        loop_py = package / "loop.py"
        original = loop_py.read_bytes()
        pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
        self.assertIn("[project]", pyproject.read_text(encoding="utf-8"))
        try:
            with tempfile.TemporaryDirectory() as raw:
                root = Path(raw)
                marker = root / "keep.txt"
                marker.write_text("keep")
                result = run(
                    Script(
                        [
                            ModelTurn(
                                "",
                                (
                                    Source("loop.py"),
                                    Source("."),
                                    Source("../pyproject.toml"),
                                    Source(str(pyproject)),
                                    Source("no-such-file"),
                                ),
                            ),
                            ModelTurn("", (Edit(str(loop_py), "def run(", "def broken("),)),
                            ModelTurn("done", ()),
                        ]
                    ),
                    Boundary.create(root),
                    "inspect",
                )
                self.assertEqual(result.status, "finished")
                self.assertEqual(result.messages[0].content, _PROMPT)
                tools = [message.content for message in result.messages if message.role == "tool"]
                self.assertTrue(tools[0].startswith("ok source\nfile\n"))
                self.assertIn("def run(", tools[0])
                self.assertTrue(tools[1].startswith("ok source\ndirectory\n"))
                self.assertEqual(tools[1].splitlines()[2:], sorted(item.name for item in package.iterdir()))
                self.assertIn("loop.py", tools[1].splitlines())
                self.assertNotIn("def run(", tools[1])
                self.assertTrue(tools[2].startswith("error source"))
                self.assertIn("outside the package", tools[2])
                self.assertNotIn("[project]", tools[2])
                self.assertTrue(tools[3].startswith("error source"))
                self.assertNotIn("[project]", tools[3])
                self.assertEqual(tools[4], "error source\nno-such-file is not a file")
                self.assertTrue(tools[5].startswith("error edit"))
                self.assertEqual(loop_py.read_bytes(), original)
                self.assertEqual(marker.read_text(), "keep")
        finally:
            if loop_py.read_bytes() != original:
                loop_py.write_bytes(original)

    def test_source_binary_is_not_text(self) -> None:
        package = Path(boundary_module.__file__).resolve().parent
        blob = package / "not-text.bin"
        blob.write_bytes(b"\xff\xfe")
        try:
            with tempfile.TemporaryDirectory() as raw:
                result = run(
                    Script(
                        [
                            ModelTurn("", (Source("not-text.bin"),)),
                            ModelTurn("done", ()),
                        ]
                    ),
                    Boundary.create(Path(raw)),
                    "binary",
                )
            tool = _tool(result.messages, "source")
            self.assertTrue(tool.startswith("error source"))
            self.assertIn("is not text", tool)
            self.assertNotIn("\xff", tool)
            self.assertEqual(blob.read_bytes(), b"\xff\xfe")
        finally:
            blob.unlink(missing_ok=True)

    def test_history_reads_the_attached_log(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            marker = root / "keep.txt"
            marker.write_text("keep")
            history = History(root / "history.sqlite")
            try:
                prior = history.start("prior", "model-a", "script")
                history.model_turn(
                    prior,
                    3,
                    Usage(1, 2, 0),
                    "did",
                    (CallRecord("read", (("path", "keep.txt"),)),),
                )
                history.tool_result(prior, "read", True, 1)
                history.model_failed(prior, 2, "boom", Usage(4, 5, None))
                history.finish(prior, "finished", "did", 6)
                result = run(
                    Script(
                        [
                            ModelTurn("", (HistoryRead(""), HistoryRead(prior), HistoryRead("missing"))),
                            ModelTurn("done", ()),
                        ]
                    ),
                    Boundary.create(root),
                    "look back",
                    history=history,
                    model_name="m",
                    source="script",
                )
                self.assertEqual(result.status, "finished")
                tools = [message.content for message in result.messages if message.role == "tool"]
                self.assertTrue(tools[0].startswith("ok history\n"))
                listed = json.loads(tools[0].split("\n", 1)[1])
                runs = listed["runs"]
                self.assertEqual(len(runs), 2)
                self.assertEqual(runs[0]["run_id"], prior)
                self.assertEqual(runs[0]["status"], "finished")
                self.assertIsNone(runs[1]["status"])
                self.assertEqual(runs[1]["task"], "look back")
                self.assertEqual(runs[1]["model"], "m")
                self.assertEqual(runs[1]["source"], "script")
                self.assertIsNone(runs[1]["prompt_tokens"])
                self.assertIsNone(runs[1]["cached_tokens"])
                for item in runs:
                    self.assertNotIn("steps", item)
                detail = json.loads(tools[1].split("\n", 1)[1])
                self.assertEqual(detail["run_id"], prior)
                self.assertNotIn("runs", detail)
                self.assertEqual([step["kind"] for step in detail["steps"]], ["model", "tool", "model_failed"])
                self.assertEqual(detail["steps"][0]["cached_tokens"], 0)
                self.assertIsNone(detail["steps"][2]["cached_tokens"])
                self.assertEqual(tools[2], "error history\nunknown run")
                self.assertEqual(marker.read_text(), "keep")
                current = next(item for item in history.runs() if item.task == "look back")
                self.assertEqual(
                    current.steps[0].calls,
                    (
                        CallRecord("history", (("run_id", ""), ("limit", "10"), ("offset", "0"))),
                        CallRecord("history", (("run_id", prior), ("limit", "10"), ("offset", "0"))),
                        CallRecord("history", (("run_id", "missing"), ("limit", "10"), ("offset", "0"))),
                    ),
                )
                recorded_tools = [step for step in current.steps if isinstance(step, ToolStep)]
                self.assertEqual(
                    [(step.tool, step.ok) for step in recorded_tools],
                    [("history", True), ("history", True), ("history", False)],
                )
            finally:
                history.close()

    def test_history_without_a_log_is_not_recording(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            result = run(
                Script(
                    [
                        ModelTurn("", (HistoryRead(""),)),
                        ModelTurn("done", ()),
                    ]
                ),
                Boundary.create(Path(raw)),
                "task",
            )
            self.assertEqual(_tool(result.messages, "history"), "error history\nhistory is not recording")

    def test_bad_history_payload_is_tool_error_text(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            path = root / "history.sqlite"
            setup = History(path)
            try:
                prior = setup.start("prior", "m", "script")
                setup.model_turn(prior, 1, None, "secret-step", ())
                setup.finish(prior, "finished", "prior-done", 1)
                healthy = setup.start("healthy", "m", "script")
                setup.finish(healthy, "finished", "healthy-done", 1)
            finally:
                setup.close()
            with closing(sqlite3.connect(path)) as conn, conn:
                conn.execute(
                    "UPDATE events SET payload = ? WHERE run_id = ? AND kind = 'model_turn'",
                    ("[]", prior),
                )
            history = History(path)
            try:
                result = run(
                    Script(
                        [
                            ModelTurn("", (HistoryRead(""), HistoryRead(prior), HistoryRead(healthy))),
                            ModelTurn("done", ()),
                        ]
                    ),
                    Boundary.create(root),
                    "task",
                    history=history,
                    model_name="m",
                    source="script",
                )
            finally:
                history.close()
            self.assertEqual(result.status, "finished")
            tools = [message.content for message in result.messages if message.role == "tool"]
            listed = json.loads(tools[0].split("\n", 1)[1])
            by_id = {item["run_id"]: item for item in listed["runs"]}
            self.assertNotIn("error", by_id[prior])
            self.assertNotIn("secret-step", tools[0])
            self.assertEqual(by_id[healthy]["task"], "healthy")
            self.assertEqual(tools[1], "error history\ninvalid event payload")
            healthy_detail = json.loads(tools[2].split("\n", 1)[1])
            self.assertEqual(healthy_detail["run_id"], healthy)
            self.assertEqual(healthy_detail["task"], "healthy")

    def test_history_list_is_the_ten_most_recent_runs(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            history = History(root / "history.sqlite")
            try:
                for index in range(12):
                    run_id = history.start(f"task-{index}", "m", "script")
                    history.finish(run_id, "finished", "ok", 1)
                result = run(
                    Script(
                        [
                            ModelTurn("", (HistoryRead(""),)),
                            ModelTurn("done", ()),
                        ]
                    ),
                    Boundary.create(root),
                    "page",
                    history=history,
                    source="script",
                )
            finally:
                history.close()
            listed = json.loads(_tool(result.messages, "history").split("\n", 1)[1])
            self.assertEqual(
                [item["task"] for item in listed["runs"]],
                [f"task-{index}" for index in range(3, 12)] + ["page"],
            )
            for item in listed["runs"]:
                self.assertNotIn("steps", item)

    def test_corrupt_run_does_not_block_another(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            path = root / "history.sqlite"
            history = History(path)
            try:
                first = history.start("old", "m", "script")
                history.finish(first, "finished", "old-done", 1)
                second = history.start("new", "m", "script")
                history.finish(second, "finished", "new-done", 1)
            finally:
                history.close()
            with closing(sqlite3.connect(path)) as conn, conn:
                conn.execute(
                    "UPDATE events SET payload = ? WHERE run_id = ? AND kind = 'run_started'",
                    ("[]", first),
                )
            history = History(path)
            try:
                result = run(
                    Script(
                        [
                            ModelTurn("", (HistoryRead(""), HistoryRead(second))),
                            ModelTurn("done", ()),
                        ]
                    ),
                    Boundary.create(root),
                    "fetch new",
                    history=history,
                    source="script",
                )
            finally:
                history.close()
            self.assertEqual(result.status, "finished")
            tools = [message.content for message in result.messages if message.role == "tool"]
            listed = json.loads(tools[0].split("\n", 1)[1])
            by_id = {item["run_id"]: item for item in listed["runs"]}
            self.assertEqual(by_id[first]["error"], "invalid event payload")
            self.assertEqual(by_id[second]["task"], "new")
            self.assertNotIn("error", by_id[second])
            detail = json.loads(tools[1].split("\n", 1)[1])
            self.assertEqual(detail["run_id"], second)
            self.assertEqual(detail["task"], "new")
            self.assertEqual(detail["status"], "finished")

    def test_history_limit_offset_steps_and_clipped_text(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            history = History(root / "history.sqlite")
            try:
                for index in range(12):
                    run_id = history.start(f"task-{index}", "m", "script")
                    history.finish(run_id, "finished", "ok", 1)
                long = "x" * 5000
                clipped = history.start(long, "m", "script")
                history.model_turn(clipped, 1, Usage(1, 0, None), long, (CallRecord("read", (("path", long),)),))
                for index in range(12):
                    history.tool_result(clipped, "read", True, index)
                history.finish(clipped, "finished", "ok", 1)
                result = run(
                    Script(
                        [
                            ModelTurn(
                                "",
                                (
                                    HistoryRead("", 2, 10),
                                    HistoryRead("", 51, 0),
                                    HistoryRead("", 10, -1),
                                    HistoryRead(clipped),
                                    HistoryRead(clipped, 10, 10),
                                ),
                            ),
                            ModelTurn("done", ()),
                        ]
                    ),
                    Boundary.create(root),
                    "page",
                    history=history,
                    source="script",
                )
                stored = next(item for item in history.runs() if item.run_id == clipped)
            finally:
                history.close()
            tools = [message.content for message in result.messages if message.role == "tool"]
            older = json.loads(tools[0].split("\n", 1)[1])
            self.assertEqual([item["task"] for item in older["runs"]], ["task-2", "task-3"])
            self.assertEqual(tools[1], "error history\nlimit must be from 1 to 50")
            self.assertEqual(tools[2], "error history\noffset must be at least 0")
            detail = json.loads(tools[3].split("\n", 1)[1])
            self.assertEqual(detail["step_offset"], 0)
            self.assertEqual(detail["step_count"], 13)
            self.assertEqual(len(detail["steps"]), 10)
            self.assertEqual(detail["task"], "x" * 4096)
            self.assertTrue(detail["truncated"])
            self.assertEqual(detail["steps"][0]["text"], "x" * 4096)
            self.assertTrue(detail["steps"][0]["truncated"])
            self.assertNotIn("x" * 4097, tools[3])
            later = json.loads(tools[4].split("\n", 1)[1])
            self.assertEqual(later["step_offset"], 10)
            self.assertEqual(len(later["steps"]), 3)
            self.assertEqual(stored.task, long)
            self.assertEqual(stored.steps[0].text, long)

    def test_null_source_path_is_a_tool_error_and_the_run_finishes(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            history = History(root / "history.sqlite")
            try:
                result = run(
                    Script(
                        [
                            ModelTurn("", (Source("file\x00name"), Read("file\x00name"))),
                            ModelTurn("continued", ()),
                        ]
                    ),
                    Boundary.create(root),
                    "null",
                    history=history,
                    source="script",
                )
                self.assertEqual(result.status, "finished")
                self.assertEqual(result.final, "continued")
                tools = [message.content for message in result.messages if message.role == "tool"]
                self.assertTrue(tools[0].startswith("error source"))
                self.assertTrue(tools[1].startswith("error read"))
            finally:
                history.close()
            recorded = History(root / "history.sqlite")
            try:
                self.assertEqual(recorded.runs()[-1].status, "finished")
            finally:
                recorded.close()

    def test_one_history_step_stays_within_32_kib(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            history = History(root / "history.sqlite")
            try:
                run_id = history.start("fat", "m", "script")
                chunk = "a" * 4096
                calls = tuple(
                    CallRecord("edit", (("path", "f.txt"), ("old", chunk), ("new", chunk)))
                    for _ in range(20)
                )
                history.model_turn(run_id, 1, Usage(1, 1, 0), "go", calls)
                history.finish(run_id, "finished", "done", 1)
                wide = ""
                for _ in range(10):
                    wide = history.start("b" * 4096, "m", "script")
                    history.finish(wide, "finished", "ok", 1)
                result = run(
                    Script(
                        [
                            ModelTurn("", (HistoryRead(run_id, 1, 0), HistoryRead(""))),
                            ModelTurn("done", ()),
                        ]
                    ),
                    Boundary.create(root),
                    "look",
                    history=history,
                    source="script",
                )
                stored = next(item for item in history.runs() if item.run_id == run_id)
                stored_wide = next(item for item in history.runs() if item.run_id == wide)
            finally:
                history.close()
            self.assertEqual(result.status, "finished")
            tools = [message.content for message in result.messages if message.role == "tool"]
            body = tools[0].split("\n", 1)[1]
            self.assertLessEqual(len(body.encode()), 32 * 1024)
            detail = json.loads(body)
            self.assertTrue(detail["truncated"])
            self.assertEqual(detail["run_id"], run_id)
            self.assertEqual(detail["step_count"], 1)
            self.assertEqual(len(detail["steps"]), 1)
            self.assertEqual(len(detail["steps"][0]["calls"]), 20)
            for call in detail["steps"][0]["calls"]:
                args = dict(call["args"])
                self.assertTrue(chunk.startswith(args["old"]))
                self.assertTrue(chunk.startswith(args["new"]))
                self.assertLess(len(args["new"]), 4096)
                self.assertGreater(len(args["new"]), 0)
            self.assertEqual(len(stored.steps[0].calls), 20)
            self.assertEqual(stored.steps[0].calls[0].args[2][1], chunk)
            listed = tools[1].split("\n", 1)[1]
            self.assertLessEqual(len(listed.encode()), 32 * 1024)
            page = json.loads(listed)
            self.assertTrue(page["truncated"])
            shown = next(item for item in page["runs"] if item["run_id"] == wide)
            self.assertTrue(("b" * 4096).startswith(shown["task"]))
            self.assertLess(len(shown["task"]), 4096)
            self.assertEqual(stored_wide.task, "b" * 4096)

    def test_huge_history_offset_is_a_tool_error_and_the_run_finishes(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            history = History(root / "history.sqlite")
            try:
                result = run(
                    Script(
                        [
                            ModelTurn(
                                "",
                                (
                                    HistoryRead("", 10, 2**63),
                                    HistoryRead("missing", 1, 2**63),
                                    HistoryRead("", 10, 2**63 - 1),
                                ),
                            ),
                            ModelTurn("continued", ()),
                        ]
                    ),
                    Boundary.create(root),
                    "offset",
                    history=history,
                    source="script",
                )
                self.assertEqual(result.status, "finished")
                self.assertEqual(result.final, "continued")
                tools = [message.content for message in result.messages if message.role == "tool"]
                self.assertEqual(tools[0], "error history\noffset is too large")
                self.assertEqual(tools[1], "error history\noffset is too large")
                self.assertEqual(tools[2], 'ok history\n{"runs":[]}')
            finally:
                history.close()
            recorded = History(root / "history.sqlite")
            try:
                self.assertEqual(recorded.runs()[-1].status, "finished")
            finally:
                recorded.close()

    def test_unknown_call_raises(self) -> None:
        class Odd:
            def complete(self, _messages: tuple[object, ...]) -> ModelTurn:
                return ModelTurn("", (object(),))

        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            with self.assertRaises(TypeError):
                run(Odd(), Boundary.create(root), "task")
            history = History(root / "history.sqlite")
            try:
                with self.assertRaises(TypeError):
                    run(Odd(), Boundary.create(root), "task", history=history, source="script")
            finally:
                history.close()


_PROMPT = (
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


def _tool(messages: tuple[object, ...], name: str) -> str:
    for message in messages:
        content = message.content
        if message.role == "tool" and f" {name}" in content.split("\n", 1)[0]:
            return content
    raise AssertionError(name)
