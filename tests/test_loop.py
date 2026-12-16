from __future__ import annotations

import os
import stat
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

from minion.boundary import Boundary
from minion.loop import Edit, Exec, Message, ModelStopped, ModelTurn, Read, run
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


def _tool(messages: tuple[object, ...], name: str) -> str:
    for message in messages:
        content = message.content
        if message.role == "tool" and f" {name}" in content.split("\n", 1)[0]:
            return content
    raise AssertionError(name)
