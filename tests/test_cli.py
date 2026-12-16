from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from minion import main


REPO = Path(__file__).resolve().parents[1]


class CliTests(unittest.TestCase):
    def test_no_args_does_not_print_hello(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            code, stdout, stderr = _run(main, [])
            self.assertEqual(code, 2)
            self.assertNotIn("Hello from minion!", stdout)
            self.assertIn("usage:", stderr)
            self.assertFalse(list(Path(raw).iterdir()))

    def test_script_edits_a_file_and_prints_the_final_text(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            target = root / "a.txt"
            target.write_text("value = 1\n")
            script = root / "turns.jsonl"
            script.write_text(
                "\n".join(
                    [
                        json.dumps({"text": "", "calls": [{"tool": "read", "path": "a.txt"}]}),
                        json.dumps(
                            {
                                "text": "",
                                "calls": [
                                    {"tool": "edit", "path": "a.txt", "old": "value = 1", "new": "value = 2"}
                                ],
                            }
                        ),
                        json.dumps(
                            {"text": "", "calls": [{"tool": "exec", "command": "printf from-exec >> a.txt"}]}
                        ),
                        json.dumps({"text": "done", "calls": []}),
                    ]
                )
            )
            code, stdout, stderr = _run(
                main,
                ["--root", str(root), "--script", str(script), "update it"],
            )
            self.assertEqual(code, 0, stderr)
            self.assertEqual(stdout.strip(), "done")
            self.assertEqual(target.read_text(), "value = 2\nfrom-exec")

    def test_bad_script_does_not_run_and_unknown_tool_exits_2(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            target = root / "a.txt"
            target.write_text("keep")
            script = root / "turns.jsonl"
            script.write_text(json.dumps({"text": "", "calls": [{"tool": "write", "path": "a.txt"}]}))
            code, _stdout, stderr = _run(
                main,
                ["--root", str(root), "--script", str(script), "nope"],
            )
            self.assertEqual(code, 2)
            self.assertIn("unknown tool", stderr)
            self.assertEqual(target.read_text(), "keep")

    def test_console_script_runs_the_same_edit(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            target = root / "a.txt"
            target.write_text("one")
            script = root / "turns.jsonl"
            script.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {"text": "", "calls": [{"tool": "edit", "path": "a.txt", "old": "one", "new": "two"}]}
                        ),
                        json.dumps({"text": "finished", "calls": []}),
                    ]
                )
            )
            uv = shutil.which("uv")
            self.assertIsNotNone(uv)
            completed = subprocess.run(
                [
                    str(uv),
                    "run",
                    "--python",
                    "3.15",
                    "minion",
                    "--root",
                    str(root),
                    "--script",
                    str(script),
                    "rename",
                ],
                cwd=REPO,
                capture_output=True,
                text=True,
                env={**os.environ, "PATH": os.environ.get("PATH", "")},
                check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertEqual(completed.stdout.strip(), "finished")
            self.assertEqual(target.read_text(), "two")

    def test_script_without_a_terminal_turn_exits_1(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            target = root / "a.txt"
            target.write_text("keep")
            script = root / "turns.jsonl"
            script.write_text(
                json.dumps({"text": "", "calls": [{"tool": "edit", "path": "a.txt", "old": "missing", "new": "x"}]})
            )
            code, stdout, stderr = _run(
                main,
                ["--root", str(root), "--script", str(script), "no ending"],
            )
            self.assertEqual(code, 1)
            self.assertNotIn("script ended", stdout)
            self.assertIn("terminal", stderr)
            self.assertEqual(target.read_text(), "keep")

    def test_max_steps_exits_1(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            target = root / "a.txt"
            target.write_text("n=0")
            script = root / "turns.jsonl"
            script.write_text(
                json.dumps(
                    {"text": "", "calls": [{"tool": "edit", "path": "a.txt", "old": "n=0", "new": "n=1"}]}
                )
            )
            code, _stdout, _stderr = _run(
                main,
                ["--root", str(root), "--script", str(script), "--max-steps", "1", "once"],
            )
            self.assertEqual(code, 1)
            self.assertEqual(target.read_text(), "n=1")


def _run(entry: object, argv: list[str]) -> tuple[int, str, str]:
    from io import StringIO
    from contextlib import redirect_stderr, redirect_stdout

    stdout = StringIO()
    stderr = StringIO()
    with redirect_stdout(stdout), redirect_stderr(stderr):
        code = entry(argv)
    return code, stdout.getvalue(), stderr.getvalue()
