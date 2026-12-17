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
        for change in ({"recent_turns": -1}, {"instructions": "x" * 4097}, {"tool_chars": 1}):
            call = HarnessCall.parse({"action": "test", "policy": self.test_call.arguments()["policy"] | change})
            _, messages = self.play((self.test_call, call, self.activate))
            self.assertTrue(messages[-3].content.startswith("error harness-policy"))
            self.assertIn("test this revision first", messages[-2].content)
        for change in ({"recent_turns": True}, {"max_steps": 1000}, {"command": "echo bad"}):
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

    def history(self):
        from minion.history import History

        log = History(self.root / "runs.sqlite")
        self.addCleanup(log.close)
        return log

    def test_projected_history_pages_and_details_retain_valid_json(self):
        from minion.loop import HistoryRead

        log = self.history()
        run(Recorder((Read("missing"),)), self.boundary, "x" * 500, history=log, source="script")
        prior = log.runs()[0].run_id
        model = Recorder((self.test_call, self.activate), (HistoryRead(), HistoryRead(prior)))
        result = run(model, self.boundary, "history", self_modify=True, history=log, source="script")
        for index, key in [(-2, "runs"), (-1, "steps")]:
            with self.subTest(key=key):
                content = model.seen[-1][index].content
                self.assertIn(key, json.loads(content.split("\n", 1)[1]))
                self.assertEqual(content, result.messages[index - 1].content)
                self.assertGreater(len(content), self.policy.tool_chars)

    def test_chat_corrects_rejected_policy_and_activates_in_same_run(self):
        log = self.history()
        requests = []
        invalid = self.test_call.arguments()
        invalid["policy"]["tool_chars"] = 128
        valid = self.test_call.arguments()

        class Transport:
            def post(self, url, headers, body, timeout):
                requests.append(json.loads(body))
                if len(requests) == 1:
                    args = invalid
                elif len(requests) == 2:
                    args = valid
                elif len(requests) == 3:
                    report = json.loads(requests[-1]["messages"][-1]["content"].split("\n")[1])
                    args = {"action": "activate", "revision": report["revision"]}
                else:
                    return 200, b'{"choices":[{"message":{"content":"done"}}]}'
                call = {"function": {"name": "harness-policy", "arguments": args}}
                return 200, json.dumps({"choices": [{"message": {"tool_calls": [call]}}]}).encode()

        model = ChatModel(LlamaCpp("http://localhost", "m"), Transport(), self_modify=True)
        result = run(model, self.boundary, "task", self_modify=True, history=log, source="llama")
        self.assertEqual(result.status, "finished")
        self.assertIn("256", requests[1]["messages"][-1]["content"])
        self.assertEqual(requests[0]["messages"][0], requests[1]["messages"][0])
        self.assertIn(self.policy.instructions, requests[3]["messages"][0]["content"])
        steps = log.runs()[0].steps
        self.assertEqual(json.loads(dict(steps[0].calls[0].args)["policy"]), invalid["policy"])
        self.assertFalse(steps[1].ok)
        self.assertTrue(steps[3].ok)

    def test_revisions_follow_requests_and_transitions(self):
        from minion.loop import ModelError

        class FailsAfterTurns(Recorder):
            def complete(self, messages):
                turn = super().complete(messages)
                if not turn.calls:
                    raise ModelError("offline")
                return turn

        log = self.history()
        self.play((self.test_call, self.activate))
        model = FailsAfterTurns((HarnessCall("rollback"),), (self.test_call, self.activate),
                                (HarnessCall("reset"),))
        run(model, self.boundary, "test", self_modify=True, history=log, source="llama")
        summary = json.loads(log.page_json(1, 0))["runs"][0]
        default, active = Policy().revision, self.policy.revision
        self.assertTrue(summary["self_modify"])
        self.assertEqual(summary["initial_policy_revision"], active)
        self.assertEqual(summary["final_policy_revision"], default)
        detail = json.loads(log.run_json(summary["run_id"], 50, 0))
        self.assertEqual([s["policy_revision"] for s in detail["steps"] if s["kind"].startswith("model")],
                         [active, default, active, default])
        self.assertEqual(detail["steps"][-1]["kind"], "model_failed")
        self.assertEqual([(s["action"], s["previous_revision"], s["policy_revision"])
                          for s in detail["steps"] if s["kind"] == "policy_transition"],
                         [("rollback", active, default), ("activate", default, active), ("reset", active, default)])

    def test_recovery_disabled_and_legacy_records_are_distinct(self):
        log = self.history()
        legacy = log.start("old", "", "script")
        log.model_turn(legacy, 1, None, "done", ())
        log.finish(legacy, "finished", "done", 1)
        self.play((self.test_call, self.activate))
        run(Recorder(), self.boundary, "disabled", history=log, source="script")
        self.path.write_text("{")
        run(Recorder(), self.boundary, "recovered", history=log, source="script", self_modify=True)
        old, disabled, recovered = json.loads(log.page_json(3, 0))["runs"]
        self.assertNotIn("self_modify", old)
        self.assertNotIn("policy_revision", json.loads(log.run_json(legacy, 1, 0))["steps"][0])
        self.assertFalse(disabled["self_modify"])
        self.assertEqual(disabled["initial_policy_revision"], Policy().revision)
        first = json.loads(log.run_json(recovered["run_id"], 1, 0))["steps"][0]
        self.assertEqual(first["action"], "recovery")
        self.assertIsNone(first["previous_revision"])
        self.assertEqual(first["policy_revision"], Policy().revision)

    def test_recovery_uses_last_enabled_revision_for_this_workspace_only(self):
        log = self.history()
        run(Recorder((self.test_call, self.activate)), self.boundary, "activate", history=log,
            source="script", self_modify=True)
        other = self.root / "other"
        other.mkdir()
        run(Recorder(), Boundary.create(other), "other", history=log, source="script", self_modify=True)
        run(Recorder(), self.boundary, "disabled", history=log, source="script")
        self.path.write_text("{")
        run(Recorder(), self.boundary, "recover", history=log, source="script", self_modify=True)
        event = log.runs()[-1].steps[0]
        self.assertEqual(event.previous_revision, self.policy.revision)
        self.assertEqual(event.policy_revision, Policy().revision)
