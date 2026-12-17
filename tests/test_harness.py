import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from minion.boundary import Boundary
from minion.chat import ChatModel, LlamaCpp
from minion.harness import Policy, HarnessCall
from minion.loop import Edit, ModelTurn, Read, run


class Recorder:
    def __init__(self, *turns):
        self.turns = iter(turns)
        self.seen = []

    def complete(self, messages):
        self.seen.append(messages)
        return ModelTurn("", next(self.turns, ()))


class HarnessTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.path = self.root / ".minion/harness.json"
        self.boundary = Boundary.create(self.root)
        self.policy = Policy("Check assumptions.", 1, 256)
        self.test_call = HarnessCall("test", policy=self.policy)
        self.activate = HarnessCall("activate", revision=self.policy.revision)

    def play(self, *turns, boundary=None, enabled=True):
        model = Recorder(*turns)
        result = run(model, boundary or self.boundary, "original task", self_modify=enabled)
        self.assertEqual(result.status, "finished")
        return model.seen, result.messages

    def test_activation_projects_only_next_requests_and_rollback_restores_context(self):
        (self.root / "file").write_text("x" * 1000)
        seen, full = self.play((self.test_call,), (self.activate,), (Read("file"), Read("file")),
                               (HarnessCall("rollback"),))
        self.assertNotIn("Check assumptions.", seen[1][0].content)
        self.assertIn("Check assumptions.", seen[2][0].content)
        self.assertEqual([m.role for m in seen[3]], ["system", "user", "assistant", "tool", "tool"])
        self.assertEqual(seen[3][1].content, "original task")
        self.assertLessEqual(len(seen[3][-1].content), 256)
        self.assertIn("truncated", seen[3][-1].content)
        self.assertEqual(seen[4], full[:-1])
        self.assertIn("x" * 1000, seen[4][-3].content)

    def test_test_is_non_mutating_and_activation_requires_current_test(self):
        _, messages = self.play((self.test_call,))
        self.assertIn(self.policy.revision, messages[-2].content)
        self.assertFalse(self.path.exists())
        for calls in [(self.activate,), (self.test_call, HarnessCall("activate", revision="wrong")),
                      (self.test_call, HarnessCall("test", policy=Policy()), self.activate)]:
            _, messages = self.play(calls)
            self.assertTrue(messages[-2].content.startswith("error harness-policy"))
            self.assertFalse(self.path.exists())

    def test_recovery_and_disabled_default(self):
        self.play((self.test_call, self.activate))
        self.assertIn(self.policy.instructions, self.play()[0][0][0].content)
        model = Recorder((self.test_call, self.activate))
        run(model, self.boundary, "task")
        self.assertNotIn(self.policy.instructions, model.seen[0][0].content)
        self.assertIn("disabled", model.seen[1][-1].content)
        second = Policy("Second.")
        self.play((HarnessCall("test", policy=second), HarnessCall("activate", revision=second.revision)))
        self.path.with_name("harness.alt.json").write_text("{")
        self.assertIn(self.policy.instructions, self.play()[0][0][0].content)
        self.path.write_text("{}")
        self.assertNotIn(self.policy.instructions, self.play()[0][0][0].content)

    def test_explicit_protections_and_failed_replace(self):
        self.play((self.test_call, self.activate))
        before = self.path.read_bytes()
        for path in (self.root, self.path.parent, self.path):
            boundary = Boundary.create(self.root, (path,))
            _, messages = self.play((HarnessCall("rollback"),), boundary=boundary)
            self.assertIn("protected", messages[-2].content)
        _, messages = self.play((Edit(".minion/harness.json", "Check", "Ignore"),))
        self.assertIn("protected", messages[-2].content)
        with patch("os.replace", side_effect=OSError("disk full")):
            seen, messages = self.play((HarnessCall("rollback"),))
            self.assertIn("disk full", messages[-2].content)
            self.assertIn(self.policy.instructions, seen[-1][0].content)
        self.assertEqual(self.path.read_bytes(), before)

    def test_invalid_policy_cannot_change_runtime_settings(self):
        for change in ({"recent_turns": True}, {"recent_turns": -1}, {"instructions": "x" * 4097},
                       {"tool_chars": 1}, {"max_steps": 1000}, {"command": "echo bad"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                HarnessCall.parse({"action": "test", "policy": self.test_call.arguments()["policy"] | change})
        self.assertFalse(self.path.exists())

    def test_guardian_blocks_a_projection_that_loses_the_task(self):
        project = Policy.project

        def broken(policy, messages):
            view = project(policy, messages)
            return view[:1] + view[2:] if policy == self.policy else view

        with patch.object(Policy, "project", broken):
            _, messages = self.play((self.test_call, self.activate))
        self.assertIn("failed conversation checks", messages[-3].content)
        self.assertIn("test this revision first", messages[-2].content)
        self.assertFalse(self.path.exists())

    def test_real_chat_test_activate_and_replay(self):
        requests = []
        proposal = self.test_call.arguments()

        class Transport:
            def post(self, url, headers, body, timeout):
                request = json.loads(body)
                requests.append(request)
                if len(requests) == 1:
                    args = proposal
                elif len(requests) == 2:
                    report = json.loads(request["messages"][-1]["content"].split("\n", 1)[1])
                    self.report = report
                    args = {"action": "activate", "revision": report["revision"]}
                else:
                    return 200, b'{"choices":[{"message":{"content":"done"}}]}'
                call = {"function": {"name": "harness-policy", "arguments": json.dumps(args)}}
                return 200, json.dumps({"choices": [{"message": {"tool_calls": [call]}}]}).encode()

        transport = Transport()
        model = ChatModel(LlamaCpp("http://localhost", "m"), transport, self_modify=True)
        result = run(model, self.boundary, "task", self_modify=True)
        self.assertEqual(result.final, "done")
        self.assertEqual(transport.report["sample_turns"], 1)
        self.assertEqual(transport.report["sample_tool_chars"], 256)
        self.assertIn("harness-policy", [t["function"]["name"] for t in requests[0]["tools"]])
        replay = requests[1]["messages"][2]["tool_calls"][0]["function"]
        self.assertEqual(json.loads(replay["arguments"]), proposal)
        final = requests[2]["messages"]
        self.assertIn(self.policy.instructions, final[0]["content"])
        self.assertEqual(final[2]["tool_calls"][0]["id"], final[3]["tool_call_id"])
        self.assertEqual(len(final), 4)

    def test_script_activation_and_history(self):
        from minion.history import History, ToolStep

        script = self.root / "turns.jsonl"
        calls = [{"tool": "harness-policy", **c.arguments()} for c in (self.test_call, self.activate)]
        script.write_text(json.dumps({"calls": calls}) + '\n{"text":"done"}\n')
        cmd = [sys.executable, "-c", "import minion; raise SystemExit(minion.main())",
               "--root", str(self.root), "--script", str(script), "--self-modify", "task"]
        conflict = subprocess.run(cmd + ["--history", ".minion/harness.alt.json/db"], capture_output=True)
        self.assertEqual(conflict.returncode, 2)
        self.assertFalse(self.path.parent.exists())
        result = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(self.policy.instructions, self.play()[0][0][0].content)
        history = History(self.root / ".minion/history.sqlite")
        try:
            steps = history.runs()[0].steps
            self.assertEqual([s.ok for s in steps if isinstance(s, ToolStep)], [True, True])
            self.assertEqual(dict(steps[0].calls[1].args)["revision"], self.policy.revision)
        finally:
            history.close()

    def test_reset_and_inspect_across_sessions(self):
        self.play((self.test_call, self.activate))
        seen, messages = self.play((HarnessCall("inspect"),), (HarnessCall("reset"),))
        inspected = json.loads(messages[3].content.split("\n", 1)[1])
        self.assertEqual(inspected["revision"], self.policy.revision)
        self.assertNotIn(self.policy.instructions, seen[-1][0].content)
        self.assertNotIn(self.policy.instructions, self.play()[0][0][0].content)

    @unittest.skipUnless(sys.platform == "linux", "requires Linux sandbox")
    def test_exec_cannot_change_policy(self):
        from minion.loop import Exec

        self.play((self.test_call, self.activate))
        before = self.path.read_bytes()
        _, messages = self.play((Exec("echo bad > .minion/harness.json"),))
        self.assertTrue(messages[-2].content.startswith("error exec"))
        self.assertEqual(self.path.read_bytes(), before)
