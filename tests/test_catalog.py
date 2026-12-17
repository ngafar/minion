import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from minion import _Script
from minion.boundary import Boundary
from minion.catalog import Catalog
from minion.chat import ChatModel, LlamaCpp
from minion.history import CallRecord, History, ToolStep
from minion.loop import Edit, Exec, ModelTurn, SaveSkill, SaveTool, Saved, SkillRead, run


class CatalogTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.path = self.root / ".minion" / "catalog.json"
        self.catalog = Catalog(self.path)

    def play(self, *calls):
        model = _Script((ModelTurn("", calls), ModelTurn("done", ())))
        result = run(model, Boundary.create(self.root), "task", catalog=self.catalog)
        return [m.content for m in result.messages if m.role == "tool"]

    def test_persistence_and_replacement(self):
        self.assertFalse(self.path.parent.exists())
        self.assertEqual(self.play(SkillRead(), SaveSkill("a", "one"), SaveSkill("b", "two"),
                                   SaveSkill("a", "three"), SkillRead(), SkillRead("a")),
                         ["ok skill\n", "ok save_skill\na", "ok save_skill\nb", "ok save_skill\na",
                          "ok skill\na\nb\n", "ok skill\nthree"])
        self.catalog.save_tool("alpha", "first", "true")
        self.catalog.save_tool("beta", "second", "true")
        self.catalog.save_tool("alpha", "updated", "false")
        other = Catalog(self.path)
        self.assertEqual([tool.name for tool in other.tools()], ["alpha", "beta"])
        self.assertEqual(other.tool("alpha").command, "false")
        self.assertEqual(other.skills(), self.catalog.skills())

    def test_limits_and_failed_write_preserve_catalog(self):
        for i in range(32):
            self.catalog.save_tool(f"t{i}", "desc", "true")
        self.catalog.save_tool("t0", "desc", "false")
        before = self.path.read_bytes()
        self.assertEqual(self.play(SaveTool("exec", "desc", "true"), SaveTool("x", "desc", ""),
                                   SaveTool("x", "desc", "true"), SaveSkill("../bad", "body")),
                         ["error save_tool\nname is reserved", "error save_tool\ncommand is empty",
                          "error save_tool\ntoo many tools", "error save_skill\nname is invalid"])
        with patch("os.replace", side_effect=OSError("full")):
            self.assertEqual(self.play(SaveSkill("x", "body")), ["error save_skill\nfull"])
        self.assertIsNone(self.catalog.skill("x"))
        self.assertEqual(self.path.read_bytes(), before)

    def test_same_run_uses_sandbox_with_literal_input_and_protected_directory(self):
        value = "$(touch injected)"
        command = 'printf "%s" "$MINION_INPUT"'
        with patch("minion.loop.run_command", return_value=(0, value)) as shell:
            outputs = self.play(SaveTool("echo_input", "print", command), Saved("echo_input", value),
                                Saved("echo_input", "\0"), Saved("echo_input", "x" * 4097),
                                Edit(".minion/catalog.json", "print", "changed"))
        self.assertEqual(outputs[:4], ["ok save_tool\necho_input", f"ok echo_input\nexit 0\n{value}",
                                      "error echo_input\ninput is invalid", "error echo_input\ninput is too long"])
        self.assertIn("protected", outputs[4])
        boundary = shell.call_args.args[0]
        self.assertIn(self.path.parent, boundary.protected)
        shell.assert_called_once_with(boundary, command, 30, input=value)

    @unittest.skipUnless(sys.platform == "linux", "requires Linux sandbox")
    def test_live_commands(self):
        with patch.dict(os.environ, MINION_INPUT="leak"):
            outputs = self.play(SaveTool("show", "print", 'printf "%s" "$MINION_INPUT"'),
                                Saved("show", "$(touch injected)"), Exec('printf "%s" "$MINION_INPUT"'),
                                SaveTool("overwrite", "write", "echo bad > .minion/catalog.json"),
                                Saved("overwrite"), Exec("echo bad > .minion/catalog.json"))
        self.assertEqual(outputs[1:3], ["ok show\nexit 0\n$(touch injected)", "ok exec\nexit 0\n"])
        self.assertFalse((self.root / "injected").exists())
        self.assertTrue(outputs[4].startswith("error overwrite"))
        self.assertTrue(outputs[5].startswith("error exec"))
        self.assertEqual(Catalog(self.path).tools(), self.catalog.tools())

    def cli(self, *calls, options=("--history", "log/db")):
        script = self.root / "turns.jsonl"
        script.write_text(json.dumps({"calls": calls}) + '\n{"text":"done"}\n')
        return subprocess.run([sys.executable, "-c", "import minion; raise SystemExit(minion.main())",
                               "--root", str(self.root), "--script", str(script),
                               *options, "task"], capture_output=True, text=True)

    def test_explicit_protection_blocks_both_saves_but_allows_reads(self):
        tool = dict(tool="save_tool", name="show", description="show", command="true")
        skill = dict(tool="save_skill", name="plan", body="original")
        self.assertEqual(self.cli(tool, skill, options=()).returncode, 0)
        before = self.path.read_bytes()
        for path in (".minion/catalog.json", ".minion", "."):
            with self.subTest(path=path):
                result = self.cli(tool | {"command": "false"}, skill | {"body": "changed"},
                                  dict(tool="skill", name="plan"), options=("--protected", path))
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(self.path.read_bytes(), before)
        history = History(self.path.parent / "history.sqlite")
        try:
            runs = history.runs()
            self.assertEqual(len(runs), 4)
            for record in runs:
                steps = [(s.tool, s.ok) for s in record.steps if isinstance(s, ToolStep)]
                if len(steps) == 3:
                    self.assertEqual(steps, [("save_tool", False), ("save_skill", False), ("skill", True)])
        finally:
            history.close()

    def test_invalid_command_preserves_previous_tool_and_is_rejected_on_load(self):
        self.catalog.save_tool("show", "show", "true")
        before = self.path.read_bytes()
        self.assertEqual(self.play(SaveTool("show", "show", "bad\0command")),
                         ["error save_tool\ncommand is invalid"])
        self.assertEqual(self.catalog.tool("show").command, "true")
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(Catalog(self.path).tool("show").command, "true")
        data = json.loads(before)
        data["tools"][0]["command"] = "bad\0command"
        self.path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "catalog is invalid"):
            Catalog(self.path)

    def test_history_cannot_occupy_catalog_path(self):
        for path in (self.path, self.path / "history.sqlite"):
            with self.subTest(path=path):
                result = self.cli(options=("--history", str(path.relative_to(self.root))))
                self.assertEqual(result.returncode, 2)
                self.assertIn("history and catalog", result.stderr)
                self.assertFalse(self.path.parent.exists())
        result = self.cli(dict(tool="save_skill", name="plan", body="ok"), options=())
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(Catalog(self.path).skill("plan").body, "ok")

    def test_cli_validates_before_run_and_reloads(self):
        save = dict(tool="save_tool", name="ping", description="ping", command="true")
        self.assertEqual(self.cli(save, dict(tool="ping")).returncode, 2)
        self.assertFalse(self.path.exists())
        self.assertFalse((self.root / "log/db").exists())
        self.assertEqual(self.cli(save, dict(tool="save_skill", name="review", body="Read.")).returncode, 0)
        before = self.path.read_bytes()
        result = self.cli(dict(tool="skill", name="review"), dict(tool="ping"),
                          dict(tool="edit", path=".minion/catalog.json", old="Read.", new="bad"))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.path.read_bytes(), before)
        history = History(self.root / "log/db")
        try:
            steps = [s for r in history.runs() for s in r.steps if isinstance(s, ToolStep)]
            self.assertIn(("skill", True), [(s.tool, s.ok) for s in steps])
            self.assertIn(("edit", False), [(s.tool, s.ok) for s in steps])
            if sys.platform == "linux":
                self.assertIn(("ping", True), [(s.tool, s.ok) for s in steps])
        finally:
            history.close()

    def test_invalid_catalog_never_rewritten(self):
        self.path.parent.mkdir()
        row = {"name": "a", "body": "x"}
        for raw in [b"{", b"{}", json.dumps({"tools": [], "skills": [row, row]}).encode()]:
            self.path.write_bytes(raw)
            result = self.cli()
            self.assertEqual(result.returncode, 2)
            self.assertIn("catalog is", result.stderr)
            self.assertEqual(self.path.read_bytes(), raw)
            self.assertFalse((self.root / "log/db").exists())

    def test_chat_discovers_saved_tools_and_records_calls(self):
        requests = []
        replies = iter([
            [("save_tool", {"name": "check", "description": "Run checks", "command": "true"})],
            [("check", {"input": "args"}), ("skill", {})],
            [],
        ])

        class Transport:
            def post(self, url, headers, body, timeout):
                requests.append(json.loads(body))
                calls = [{"function": {"name": name, "arguments": json.dumps(args)}} for name, args in next(replies)]
                message = {"tool_calls": calls} if calls else {"content": "done"}
                return 200, json.dumps({"choices": [{"message": message}]}).encode()

        self.catalog.save_skill("plan", "secret body")
        model = ChatModel(LlamaCpp("http://localhost", "test"), Transport(), catalog=self.catalog)
        history = History(self.root / "log.db")
        try:
            with patch("minion.loop.run_command", return_value=(0, "done")):
                result = run(model, Boundary.create(self.root), "task", catalog=self.catalog, history=history, source="llama")
            steps = history.runs()[0].steps
        finally:
            history.close()
        self.assertEqual(result.status, "finished")
        self.assertTrue(requests[0]["messages"][0]["content"].endswith(" Skills: plan."))
        self.assertNotIn("secret body", json.dumps(requests))
        self.assertEqual(len(requests[0]["tools"]), 8)
        tool = requests[1]["tools"][-1]["function"]
        self.assertEqual(tool["name"], "check")
        self.assertEqual(tool["description"], "Run checks")
        self.assertEqual(tool["parameters"]["required"], [])
        replay = requests[2]["messages"][-3]["tool_calls"][0]["function"]
        self.assertEqual(json.loads(replay["arguments"]), {"input": "args"})
        self.assertEqual(steps[2].calls[0], CallRecord("check", (("name", "check"), ("input", "args"))))
        self.assertEqual(steps[3].tool, "check")

    def test_sandbox_launch_environment_is_scoped_to_saved_call(self):
        value = "$(touch injected)"
        command = 'printf "%s" "$MINION_INPUT"'
        with (patch.dict(os.environ, MINION_INPUT="parent", MINION_API_KEY="private"),
              patch("minion.sandbox.shutil.which", return_value="/usr/bin/unshare"),
              patch("minion.sandbox.subprocess.Popen", side_effect=OSError("launch stopped")) as launch):
            self.play(SaveTool("show", "print", command), Saved("show", value), Saved("show"), Exec("true"))
        first, second, third = [call.kwargs["env"] for call in launch.call_args_list]
        self.assertEqual(first["MINION_COMMAND"], command)
        self.assertEqual(first["MINION_INPUT"], value)
        self.assertEqual(second["MINION_INPUT"], "")
        self.assertNotIn("MINION_INPUT", third)
        self.assertNotIn("MINION_API_KEY", first)
        self.assertIn(str(self.path.parent), json.loads(first["MINION_PROTECTED"]))

    def test_invalid_meta_calls_and_saved_input_fail_before_run(self):
        self.catalog.save_tool("show", "print", "true")
        for call in [dict(tool="skill", name=False), dict(tool="save_skill", name="a", body=1),
                     dict(tool="save_tool", name="a", description="a"), dict(tool="show", input=42)]:
            with self.subTest(call=call):
                self.assertEqual(self.cli(call).returncode, 2)
                self.assertFalse((self.root / "log/db").exists())

    def test_load_rejects_bad_records(self):
        self.path.parent.mkdir()
        for row in [{"name": "read", "body": "x"}, {"name": "a", "body": "x", "extra": 1},
                    {"name": "a", "body": "x" * 32769}, {"name": "a", "body": 123}]:
            self.path.write_text(json.dumps({"tools": [], "skills": [row]}))
            with self.assertRaisesRegex(ValueError, "catalog is invalid"):
                Catalog(self.path)
