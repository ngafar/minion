import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from minion import main
from minion.history import History
from test_cli import _chat_server, _run


def reply(*calls, text="done", reason="stop"):
    functions = [{"function": {"name": name, "arguments": args}} for name, args in calls]
    return json.dumps({"choices": [{"finish_reason": reason, "message": {
        "content": text, "tool_calls": functions,
    }}], "usage": {"prompt_tokens": 10, "completion_tokens": 3}}).encode()


class RoutingTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch.dict(os.environ, MINION_API_KEY="test-private-token"))
        self.log = self.root / ".minion/history.sqlite"

    def start(self, local, remote, budget="2"):
        url, self.local = self.enterContext(_chat_server(local))
        api, self.remote = self.enterContext(_chat_server(remote))
        self.args = ["--root", str(self.root), "--adaptive", "--llama", url,
                     "--local-model", "small", "--frontier", api, "--frontier-model", "large",
                     "--max-frontier-calls", budget]

    def run_task(self, *options):
        return _run(main, self.args + list(options) + ["task"])

    def records(self):
        history = History(self.log)
        try:
            return [json.loads(history.run_json(r.run_id, 50, 0)) for r in history.runs()]
        finally:
            history.close()

    def test_empty_answers_preserve_usage_and_trigger_escalation(self):
        self.start([reply(text=t) for t in (None, "", " \t\n")], [reply(text="recovered")])
        for _ in range(3):
            code, stdout, stderr = self.run_task()
            self.assertEqual((code, stdout), (1, ""))
            self.assertIn("empty model response", stderr)
        self.assertEqual(self.run_task(), (0, "recovered\n", ""))
        self.assertEqual((len(self.local.requests), len(self.remote.requests)), (3, 1))
        records = self.records()
        for record in records[:3]:
            self.assertEqual(record["status"], "incomplete")
            self.assertEqual(record["steps"][0]["kind"], "model_failed")
            for item in (record, record["steps"][0]):
                self.assertEqual((item["prompt_tokens"], item["completion_tokens"]), (10, 3))
        route = records[3]["steps"][0]["route"]
        self.assertEqual(route["reason"], "local_below_target")
        self.assertEqual((route["local_samples"], route["local_successes"]), (3, 0))

    def test_blank_content_with_valid_calls_is_a_success(self):
        (self.root / "a").write_text("ok")
        responses = []
        for content in (None, "", " \n"):
            responses.extend([reply(("read", {"path": "a"}), text=content, reason="tool_calls"), reply()])
        self.start(responses + [reply(text="local")], [])
        for _ in range(3):
            self.assertEqual(self.run_task()[0], 0)
        self.assertEqual(self.run_task()[1], "local\n")
        route = self.records()[-1]["steps"][0]["route"]
        self.assertEqual((route["reason"], route["local_successes"]), ("local_on_target", 3))
        self.assertFalse(self.remote.requests)

    def test_legacy_blank_turns_do_not_inflate_local_success(self):
        from minion.history import Route
        from minion.routing import Adaptive, Router, RoutingPolicy

        config = Adaptive(object(), object(), "small", "large", 1)
        history = History(self.root / "legacy.sqlite")
        self.addCleanup(history.close)
        route = Route("llama", "small", "general", "start", "local_first", 1, 0, 0, 0, 0)
        for answer in ("", " ", "\t"):
            run_id = history.start("task", "small / large", "adaptive", routing_scope=config.scope(self.root))
            history.model_turn(run_id, 1, None, answer, (), route=route)
            history.finish(run_id, "finished", answer, 1)
        _, choice = Router(config, self.root, history).choose(RoutingPolicy())
        self.assertEqual((choice.source, choice.local_successes), ("frontier", 0))

    def test_local_first_escalation_and_cap(self):
        missing = reply(("read", {"path": "missing"}))
        self.start([missing, reply()], [missing], "1")
        self.assertEqual(self.run_task(), (0, "done\n", ""))
        run = self.records()[0]
        attempts = [s for s in run["steps"] if s["kind"] == "model"]
        self.assertEqual([s["route"]["model"] for s in attempts], ["small", "large", "small"])
        self.assertEqual(attempts[-1]["route"]["reason"], "frontier_limit")
        self.assertEqual(run["source"], "adaptive")
        self.assertEqual(run["prompt_tokens"], 30)
        self.assertEqual(len(self.remote.requests), 1)
        for _, headers, body in self.local.requests:
            self.assertNotIn("Authorization", headers)
            self.assertEqual(json.loads(body)["model"], "small")
        _, headers, body = self.remote.requests[0]
        self.assertEqual(headers["Authorization"], "Bearer test-private-token")
        self.assertEqual(json.loads(body)["messages"][-1]["role"], "tool")
        self.assertNotIn(b"test-private-token", self.log.read_bytes())

    def test_cross_run_learning_rechecks_local_and_isolates_task_kind(self):
        missing = reply(("read", {"path": "missing"}))
        self.start([missing] * 3 + [reply(text="other"), reply(text="probe")], [reply(text="remote")] * 7)
        for _ in range(3):
            self.assertEqual(self.run_task("--task-kind", "build")[0], 0)
        self.assertEqual(self.run_task("--task-kind", "review")[1], "other\n")
        for _ in range(4):
            self.assertEqual(self.run_task("--task-kind", "build")[1], "remote\n")
        self.assertEqual(self.run_task("--task-kind", "build")[1], "probe\n")
        records = self.records()
        self.assertEqual(records[4]["steps"][0]["route"]["reason"], "local_below_target")
        self.assertEqual(records[-1]["steps"][0]["route"]["reason"], "local_probe")

    def test_transient_failure_retries_once_and_keeps_both_attempts(self):
        self.start([], [reply(text="recovered")])
        self.assertEqual(self.run_task()[1], "recovered\n")
        steps = self.records()[0]["steps"]
        self.assertEqual([s["kind"] for s in steps], ["model_failed", "model"])
        self.assertEqual([s["route"]["source"] for s in steps], ["llama", "frontier"])
        self.assertEqual(json.loads(self.local.requests[0][2])["messages"],
                         json.loads(self.remote.requests[0][2])["messages"])

    def test_no_retry_on_filter_or_exhausted_steps(self):
        self.start([reply(reason="content_filter")], [])
        self.assertEqual(self.run_task()[0], 1)
        self.assertEqual(self.run_task("--max-steps", "1")[0], 1)
        self.assertFalse(self.remote.requests)

    def test_adaptive_requires_explicit_configuration_and_key(self):
        self.start([], [])
        for argv in (self.args[:-2], self.args + ["--model", "x"], self.args[0:2] + self.args[3:],
                     self.args + ["--script", "turns"], self.args[:-1] + ["-1"]):
            self.assertEqual(_run(main, argv + ["task"])[0], 2)
        with patch.dict(os.environ, MINION_API_KEY=""):
            self.assertEqual(self.run_task()[0], 2)
        self.assertFalse(self.log.exists())
        self.assertFalse(self.local.requests or self.remote.requests)

    def test_zero_budget_never_requires_or_sends_credentials(self):
        self.start([reply(("read", {"path": "missing"})), reply()], [], "0")
        with patch.dict(os.environ, MINION_API_KEY=""):
            self.assertEqual(self.run_task()[0], 0)
        self.assertFalse(self.remote.requests)
        self.assertEqual(len(self.local.requests), 2)
        self.assertTrue(all("Authorization" not in headers for _, headers, _ in self.local.requests))

    def test_failed_frontier_attempt_consumes_budget_before_retry(self):
        missing = reply(("read", {"path": "missing"}))
        self.start([missing, missing, reply()], [], "1")
        self.assertEqual(self.run_task()[0], 0)
        steps = self.records()[0]["steps"]
        attempts = [s for s in steps if "route" in s]
        self.assertEqual([s["route"]["source"] for s in attempts], ["llama", "frontier", "llama", "llama"])
        self.assertEqual([s["route"]["frontier_remaining"] for s in attempts], [1, 0, 0, 0])
        self.assertEqual(attempts[1]["kind"], "model_failed")
        self.assertEqual(attempts[2]["route"]["reason"], "transient_retry")
        self.assertEqual(attempts[3]["route"]["reason"], "frontier_limit")
        self.assertEqual(len(self.remote.requests), 1)

    def test_two_unavailable_endpoints_stop_after_one_retry(self):
        self.start([], [])
        self.assertEqual(self.run_task()[0], 1)
        self.assertEqual(len(self.remote.requests), 1)
        self.assertEqual(len(self.local.requests), 1)
        self.assertEqual(self.records()[0]["status"], "incomplete")

    def test_harness_policy_can_adjust_learning_but_cannot_raise_limit(self):
        from minion.harness import HarnessCall, Policy
        from minion.routing import RoutingPolicy

        policy = Policy(routing=RoutingPolicy(min_samples=1, success_target=95, probe_interval=2))
        proposal = HarnessCall("test", policy).arguments()
        activate = HarnessCall("activate", revision=policy.revision).arguments()
        self.start([reply(("harness-policy", proposal), ("harness-policy", activate),
                          ("read", {"path": "missing"})), reply(text="local only")],
                   [reply(text="fixed"), reply(text="learned")])
        self.assertEqual(self.run_task("--self-modify")[1], "fixed\n")
        self.assertEqual(self.run_task("--self-modify")[1], "learned\n")
        self.assertEqual(self.run_task("--self-modify", "--max-frontier-calls", "0")[1], "local only\n")
        records = self.records()
        self.assertEqual(records[1]["steps"][0]["route"]["local_samples"], 1)
        self.assertEqual(records[1]["steps"][0]["policy_revision"], policy.revision)
        self.assertEqual(records[2]["steps"][0]["route"]["reason"], "frontier_limit")
        proposal["policy"]["routing"]["max_frontier_calls"] = 50
        with self.assertRaises(ValueError):
            HarnessCall.parse(proposal)

    def test_same_model_names_do_not_mix_workspaces_or_endpoint_pairs(self):
        missing = reply(("read", {"path": "missing"}))
        self.start([missing] * 3 + [reply(text="other")], [reply()] * 3)
        shared = str(self.root / "logs" / "shared.db")
        for _ in range(3):
            self.assertEqual(self.run_task("--history", shared)[0], 0)
        other = self.root / "other"
        other.mkdir()
        self.assertEqual(self.run_task("--root", str(other), "--history", shared)[1], "other\n")
        self.start([reply(text="new pair")], [])
        self.assertEqual(self.run_task("--history", shared)[1], "new pair\n")
        self.assertFalse(self.remote.requests)

    def test_step_limit_is_not_a_success_and_equal_performance_prefers_local(self):
        (self.root / "exists").write_text("data")
        read = reply(("read", {"path": "exists"}))
        self.start([read] * 3 + [reply(text="local")], [read] * 3)
        for _ in range(6):
            self.assertEqual(self.run_task("--max-steps", "1")[0], 1)
        self.assertEqual(self.run_task()[1], "local\n")
        route = self.records()[-1]["steps"][0]["route"]
        self.assertEqual(route["reason"], "local_competitive")
        self.assertEqual(route["local_successes"], 0)
        self.assertEqual(route["frontier_successes"], 0)

    def test_invalid_threshold_is_recoverable(self):
        invalid = {"action": "test", "policy": {"instructions": "", "recent_turns": 0, "tool_chars": 0,
                   "routing": {"min_samples": 0, "success_target": 80, "probe_interval": 4}}}
        self.start([reply(("harness-policy", invalid)), reply()], [], "0")
        self.assertEqual(self.run_task("--self-modify")[0], 0)
        feedback = json.loads(self.local.requests[-1][2])["messages"][-1]["content"]
        self.assertIn("min_samples must be", feedback)
        self.assertFalse((self.root / ".minion/harness.json").exists())
