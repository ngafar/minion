from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import threading
import unittest
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from minion import main
from minion.history import CallRecord, History, ModelStep, RecordedRun, ToolStep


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
            numbered = root / "bad-history.jsonl"
            for payload in ({"tool": "history", "run_id": 1}, {"tool": "history", "limit": True}):
                numbered.write_text(json.dumps({"text": "", "calls": [payload]}) + "\n")
                code, _stdout, stderr = _run(
                    main,
                    ["--root", str(root), "--script", str(numbered), "nope"],
                )
                self.assertEqual(code, 2)
                self.assertIn("unknown tool", stderr)
                self.assertEqual(target.read_text(), "keep")
            self.assertFalse((root / ".minion").exists())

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

    def test_llama_cli_applies_an_edit_and_sends_the_model(self) -> None:
        with tempfile.TemporaryDirectory() as raw, _chat_server(_edit_then_text("done")) as (url, server):
            root = Path(raw)
            target = root / "a.txt"
            target.write_text("one")
            previous = os.environ.pop("MINION_API_KEY", None)
            try:
                code, stdout, stderr = _run(
                    main,
                    ["--root", str(root), "--llama", url, "--model", "llama-model", "edit the file"],
                )
            finally:
                if previous is not None:
                    os.environ["MINION_API_KEY"] = previous
            self.assertEqual(code, 0, stderr)
            self.assertEqual(stdout.strip(), "done")
            self.assertEqual(target.read_text(), "two")
            self.assertEqual(len(server.requests), 2)
            for path, headers, body in server.requests:
                payload = json.loads(body)
                self.assertEqual(path, "/v1/chat/completions")
                self.assertEqual(payload["model"], "llama-model")
                self.assertIsNone(_header(headers, "authorization"))
                self.assertEqual(_header(headers, "content-type"), "application/json")
                self.assertEqual(_header(headers, "accept"), "application/json")

    def test_frontier_cli_sends_the_key_and_skips_the_socket_without_it(self) -> None:
        with tempfile.TemporaryDirectory() as raw, _chat_server(_edit_then_text("done")) as (url, server):
            root = Path(raw)
            target = root / "a.txt"
            target.write_text("one")
            previous = os.environ.pop("MINION_API_KEY", None)
            try:
                code, stdout, stderr = _run(
                    main,
                    ["--root", str(root), "--frontier", url, "--model", "frontier-model", "edit the file"],
                )
                self.assertEqual(code, 2)
                self.assertEqual(server.requests, [])
                self.assertEqual(target.read_text(), "one")
                self.assertEqual(stderr.strip(), "MINION_API_KEY is unset or empty")
                self.assertNotIn("frontier-key", stdout)
                self.assertNotIn("frontier-key", stderr)

                os.environ["MINION_API_KEY"] = ""
                code, stdout, stderr = _run(
                    main,
                    ["--root", str(root), "--frontier", url, "--model", "frontier-model", "edit the file"],
                )
                self.assertEqual(code, 2)
                self.assertEqual(server.requests, [])
                self.assertEqual(stderr.strip(), "MINION_API_KEY is unset or empty")

                os.environ["MINION_API_KEY"] = "frontier-key"
                code, stdout, stderr = _run(
                    main,
                    ["--root", str(root), "--frontier", url, "--model", "frontier-model", "edit the file"],
                )
                self.assertEqual(code, 0, stderr)
                self.assertEqual(stdout.strip(), "done")
                self.assertNotIn("frontier-key", stdout)
                self.assertNotIn("frontier-key", stderr)
                self.assertEqual(target.read_text(), "two")
                self.assertEqual(len(server.requests), 2)
                for path, headers, body in server.requests:
                    payload = json.loads(body)
                    self.assertEqual(path, "/v1/chat/completions")
                    self.assertEqual(payload["model"], "frontier-model")
                    self.assertEqual(_header(headers, "authorization"), "Bearer frontier-key")
            finally:
                if previous is None:
                    os.environ.pop("MINION_API_KEY", None)
                else:
                    os.environ["MINION_API_KEY"] = previous

    def test_newline_in_the_api_key_stays_out_of_the_output(self) -> None:
        with tempfile.TemporaryDirectory() as raw, _chat_server(_edit_then_text("done")) as (url, server):
            root = Path(raw)
            target = root / "a.txt"
            target.write_text("keep")
            previous = os.environ.pop("MINION_API_KEY", None)
            os.environ["MINION_API_KEY"] = "dummy-value\n"
            try:
                code, stdout, stderr = _run(
                    main,
                    ["--root", str(root), "--frontier", url, "--model", "frontier-model", "edit the file"],
                )
            finally:
                if previous is None:
                    os.environ.pop("MINION_API_KEY", None)
                else:
                    os.environ["MINION_API_KEY"] = previous
            self.assertEqual(code, 2)
            self.assertEqual(server.requests, [])
            self.assertEqual(target.read_text(), "keep")
            self.assertNotIn("dummy-value", stdout)
            self.assertNotIn("dummy-value", stderr)

    def test_conflicting_modes_exit_2_without_a_request(self) -> None:
        with tempfile.TemporaryDirectory() as raw, _chat_server(_edit_then_text("done")) as (url, server):
            root = Path(raw)
            target = root / "a.txt"
            target.write_text("keep")
            script = root / "turns.jsonl"
            script.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "text": "",
                                "calls": [{"tool": "edit", "path": "a.txt", "old": "keep", "new": "changed"}],
                            }
                        ),
                        json.dumps({"text": "done", "calls": []}),
                    ]
                )
            )
            previous = os.environ.get("MINION_API_KEY")
            os.environ["MINION_API_KEY"] = "frontier-key"
            cases = [
                ["--root", str(root), "--script", str(script), "--llama", url, "--model", "name", "task"],
                ["--root", str(root), "--script", str(script), "--frontier", url, "--model", "name", "task"],
                ["--root", str(root), "--llama", url, "task"],
                ["--root", str(root), "--llama", url, "--model", "", "task"],
                ["--root", str(root), "--script", str(script), "--model", "name", "task"],
                ["--root", str(root), "--llama", url, "--frontier", url, "--model", "name", "task"],
                ["--root", str(root), "task"],
            ]
            try:
                for argv in cases:
                    with self.subTest(argv=argv):
                        before = len(server.requests)
                        code, stdout, stderr = _run(main, argv)
                        self.assertEqual(code, 2)
                        self.assertEqual(len(server.requests), before)
                        self.assertEqual(target.read_text(), "keep")
                        self.assertNotIn("frontier-key", stdout)
                        self.assertNotIn("frontier-key", stderr)
            finally:
                if previous is None:
                    os.environ.pop("MINION_API_KEY", None)
                else:
                    os.environ["MINION_API_KEY"] = previous


    def test_script_writes_history_for_the_tools_it_ran(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            target = root / "a.txt"
            target.write_text("one")
            script = _write_script(
                root,
                [
                    {"text": "", "calls": [{"tool": "read", "path": "a.txt"}]},
                    {
                        "text": "",
                        "calls": [{"tool": "edit", "path": "a.txt", "old": "one", "new": "two"}],
                    },
                    {"text": "", "calls": [{"tool": "exec", "command": "printf x >> a.txt"}]},
                    {"text": "done", "calls": []},
                ],
            )
            code, stdout, stderr = _run(
                main,
                ["--root", str(root), "--script", str(script), "update it"],
            )
            self.assertEqual(code, 0, stderr)
            self.assertEqual(stdout.strip(), "done")
            self.assertNotIn("history.sqlite", stdout)
            self.assertNotIn("history.sqlite", stderr)
            path = root / ".minion" / "history.sqlite"
            recorded = _runs(path)[0]
            self.assertEqual(recorded.source, "script")
            self.assertEqual(recorded.model, "")
            self.assertEqual(recorded.status, "finished")
            self.assertEqual(recorded.final, "done")
            self.assertEqual(recorded.task, "update it")
            self.assertIsNone(recorded.prompt_tokens)
            self.assertIsNone(recorded.completion_tokens)
            self.assertIsNone(recorded.cached_tokens)
            self.assertEqual(target.read_text(), "twox")
            model_steps = [step for step in recorded.steps if isinstance(step, ModelStep)]
            tool_steps = [step for step in recorded.steps if isinstance(step, ToolStep)]
            self.assertEqual(
                [step.calls for step in model_steps],
                [
                    (CallRecord("read", (("path", "a.txt"),)),),
                    (CallRecord("edit", (("path", "a.txt"), ("old", "one"), ("new", "two"))),),
                    (CallRecord("exec", (("command", "printf x >> a.txt"),)),),
                    (),
                ],
            )
            self.assertTrue(all(step.usage is None for step in model_steps))
            self.assertEqual([(step.tool, step.ok) for step in tool_steps], [("read", True), ("edit", True), ("exec", True)])
            code, stdout, stderr = _run(main, ["--root", str(root), "--script", str(script), "again"])
            self.assertEqual(code, 0, stderr)
            runs = _runs(path)
            self.assertEqual([item.task for item in runs], ["update it", "again"])
            self.assertNotEqual(runs[0].run_id, runs[1].run_id)
            self.assertEqual(runs[0].status, "finished")
            self.assertEqual(runs[1].status, "finished")

    def test_script_reads_source_and_history_without_writing(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            target = root / "a.txt"
            target.write_text("keep")
            before = target.read_bytes()
            script = _write_script(
                root,
                [
                    {"text": "", "calls": [{"tool": "source", "path": "loop.py"}]},
                    {"text": "", "calls": [{"tool": "history"}]},
                    {"text": "done", "calls": []},
                ],
            )
            code, stdout, stderr = _run(main, ["--root", str(root), "--script", str(script), "inspect"])
            self.assertEqual(code, 0, stderr)
            self.assertEqual(stdout.strip(), "done")
            self.assertEqual(target.read_bytes(), before)
            recorded = _runs(root / ".minion" / "history.sqlite")[0]
            tools = [step for step in recorded.steps if isinstance(step, ToolStep)]
            self.assertEqual([(step.tool, step.ok) for step in tools], [("source", True), ("history", True)])

    def test_root_history_leaves_the_file_and_skips_the_run(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            target = root / "a.txt"
            target.write_text("keep")
            script = _write_script(
                root,
                [
                    {"text": "", "calls": [{"tool": "edit", "path": "a.txt", "old": "keep", "new": "changed"}]},
                    {"text": "done", "calls": []},
                ],
            )
            rooted = root / "history.sqlite"
            History(rooted).close()
            rooted_before = rooted.read_bytes()
            code, _stdout, _stderr = _run(
                main,
                ["--root", str(root), "--history", "history.sqlite", "--script", str(script), "task"],
            )
            self.assertEqual(code, 2)
            self.assertEqual(target.read_text(), "keep")
            self.assertEqual(rooted.read_bytes(), rooted_before)
            self.assertEqual(_runs(rooted), ())
            self.assertFalse((root / ".minion").exists())

    def test_relative_and_symlink_history_cannot_leave_the_workspace(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            parent = Path(raw)
            root = parent / "work"
            root.mkdir()
            target = root / "a.txt"
            target.write_text("keep")
            script = _write_script(
                root,
                [
                    {"text": "", "calls": [{"tool": "edit", "path": "a.txt", "old": "keep", "new": "changed"}]},
                    {"text": "done", "calls": []},
                ],
            )
            outside = parent / "logs"
            code, _stdout, stderr = _run(
                main,
                ["--root", str(root), "--history", "../logs/history.sqlite", "--script", str(script), "escape"],
            )
            self.assertEqual(code, 2)
            self.assertIn("inside the workspace", stderr)
            self.assertFalse(outside.exists())
            self.assertEqual(target.read_text(), "keep")
            self.assertFalse((root / ".minion").exists())
            linked = parent / "linked-out"
            linked.mkdir()
            (root / ".minion").symlink_to(linked, target_is_directory=True)
            before = sorted(path.name for path in linked.iterdir())
            code, _stdout, stderr = _run(
                main,
                ["--root", str(root), "--script", str(script), "escape"],
            )
            self.assertEqual(code, 2)
            self.assertIn("inside the workspace", stderr)
            self.assertEqual(sorted(path.name for path in linked.iterdir()), before)
            self.assertFalse((linked / "history.sqlite").exists())
            self.assertEqual(target.read_text(), "keep")
            self.assertTrue((root / ".minion").is_symlink())

    def test_tools_cannot_destroy_the_history_log(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            script = _write_script(
                root,
                [
                    {
                        "text": "",
                        "calls": [{"tool": "edit", "path": ".minion/history.sqlite", "old": "x", "new": "y"}],
                    },
                    {"text": "", "calls": [{"tool": "exec", "command": "printf pwned > .minion/history.sqlite"}]},
                    {"text": "still here", "calls": []},
                ],
            )
            code, stdout, stderr = _run(main, ["--root", str(root), "--script", str(script), "attack"])
            self.assertEqual(code, 0, stderr)
            self.assertEqual(stdout.strip(), "still here")
            path = root / ".minion" / "history.sqlite"
            recorded = _runs(path)[0]
            self.assertEqual(recorded.status, "finished")
            self.assertEqual(recorded.final, "still here")
            tools = [step for step in recorded.steps if isinstance(step, ToolStep)]
            self.assertEqual([(step.tool, step.ok) for step in tools], [("edit", False), ("exec", False)])

    def test_history_outside_the_workspace_records_the_run(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            parent = Path(raw)
            root = parent / "work"
            root.mkdir()
            outside = parent / "history.sqlite"
            target = root / "a.txt"
            target.write_text("one")
            script = _write_script(
                root,
                [
                    {"text": "", "calls": [{"tool": "edit", "path": "a.txt", "old": "one", "new": "two"}]},
                    {"text": "done", "calls": []},
                ],
            )
            code, stdout, stderr = _run(
                main,
                ["--root", str(root), "--history", str(outside), "--script", str(script), "edit"],
            )
            self.assertEqual(code, 0, stderr)
            self.assertEqual(stdout.strip(), "done")
            self.assertEqual(target.read_text(), "two")
            self.assertTrue((root / ".minion").is_dir())
            self.assertFalse((root / ".minion/history.sqlite").exists())
            recorded = _runs(outside)[0]
            self.assertEqual(recorded.status, "finished")
            self.assertEqual(recorded.source, "script")
            self.assertEqual(recorded.task, "edit")

    def test_relative_history_path_stays_under_the_root(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            script = _write_script(root, [{"text": "done", "calls": []}])
            mistaken = REPO / "logs" / "h.sqlite"
            try:
                code, _stdout, stderr = _run(
                    main,
                    ["--root", str(root), "--history", "logs/h.sqlite", "--script", str(script), "task"],
                )
                self.assertEqual(code, 0, stderr)
                self.assertEqual(_runs(root / "logs" / "h.sqlite")[0].status, "finished")
                self.assertFalse(mistaken.exists())
            finally:
                if mistaken.exists():
                    mistaken.unlink()

    def test_llama_and_frontier_record_source_and_model(self) -> None:
        responses = _edit_then_text("done") + _edit_then_text("done")
        with tempfile.TemporaryDirectory() as raw, _chat_server(responses) as (url, _server):
            root = Path(raw)
            target = root / "a.txt"
            target.write_text("one")
            previous = os.environ.pop("MINION_API_KEY", None)
            try:
                code, stdout, stderr = _run(
                    main,
                    ["--root", str(root), "--llama", url, "--model", "llama-model", "edit the file"],
                )
                self.assertEqual(code, 0, stderr)
                self.assertEqual(stdout.strip(), "done")
                recorded = _runs(root / ".minion" / "history.sqlite")[0]
                self.assertEqual(recorded.source, "llama")
                self.assertEqual(recorded.model, "llama-model")
                self.assertEqual(recorded.status, "finished")
                shutil.rmtree(root / ".minion")
                target.write_text("one")
                key = "history-secret-key"
                os.environ["MINION_API_KEY"] = key
                code, stdout, stderr = _run(
                    main,
                    ["--root", str(root), "--frontier", url, "--model", "frontier-model", "edit the file"],
                )
                self.assertEqual(code, 0, stderr)
                self.assertEqual(stdout.strip(), "done")
                self.assertNotIn(key, stdout)
                self.assertNotIn(key, stderr)
                path = root / ".minion" / "history.sqlite"
                self.assertNotIn(key.encode(), path.read_bytes())
                recorded = _runs(path)[0]
                self.assertEqual(recorded.source, "frontier")
                self.assertEqual(recorded.model, "frontier-model")
                self.assertEqual(recorded.status, "finished")
            finally:
                if previous is None:
                    os.environ.pop("MINION_API_KEY", None)
                else:
                    os.environ["MINION_API_KEY"] = previous

    def test_non_database_history_exits_2(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            logs = root / "logs"
            logs.mkdir()
            path = logs / "history.sqlite"
            path.write_bytes(b"not a database")
            before = path.read_bytes()
            script = _write_script(root, [{"text": "done", "calls": []}])
            code, _stdout, stderr = _run(
                main,
                ["--root", str(root), "--history", "logs/history.sqlite", "--script", str(script), "task"],
            )
            self.assertEqual(code, 2)
            self.assertIn("database", stderr.lower())
            self.assertEqual(path.read_bytes(), before)

    def test_missing_root_is_not_created(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            missing = Path(raw) / "missing"
            code, _stdout, stderr = _run(
                main,
                ["--root", str(missing), "--script", str(missing / "turns.jsonl"), "task"],
            )
            self.assertEqual(code, 2)
            self.assertIn("not a directory", stderr)
            self.assertFalse(missing.exists())


def _run(entry: object, argv: list[str]) -> tuple[int, str, str]:
    from io import StringIO
    from contextlib import redirect_stderr, redirect_stdout

    stdout = StringIO()
    stderr = StringIO()
    with redirect_stdout(stdout), redirect_stderr(stderr):
        code = entry(argv)
    return code, stdout.getvalue(), stderr.getvalue()


class _Recorder(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, responses: list[bytes]) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.responses = responses
        self.requests: list[tuple[str, dict[str, str], bytes]] = []


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        recorder = self.server
        assert isinstance(recorder, _Recorder)
        index = len(recorder.requests)
        recorder.requests.append((self.path, dict(self.headers.items()), raw))
        body = recorder.responses[index] if index < len(recorder.responses) else b"{}"
        self.send_response(200 if index < len(recorder.responses) else 500)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        return


@contextmanager
def _chat_server(responses: list[bytes]):
    server = _Recorder(responses)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    try:
        yield f"http://{host}:{port}", server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _edit_then_text(final: str) -> list[bytes]:
    edit = {
        "choices": [
            {
                "message": {
                    "content": None,
                    "tool_calls": [
                        {
                            "type": "function",
                            "function": {
                                "name": "edit",
                                "arguments": {"path": "a.txt", "old": "one", "new": "two"},
                            },
                        }
                    ],
                }
            }
        ]
    }
    done = {"choices": [{"message": {"content": final}}]}
    return [json.dumps(edit).encode(), json.dumps(done).encode()]


def _write_script(root: Path, lines: list[object]) -> Path:
    path = root / "turns.jsonl"
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    return path


def _runs(path: Path) -> tuple[RecordedRun, ...]:
    history = History(path)
    try:
        return history.runs()
    finally:
        history.close()


def _header(headers: dict[str, str], name: str) -> str | None:
    for key, value in headers.items():
        if key.lower() == name:
            return value
    return None
