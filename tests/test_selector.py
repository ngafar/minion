import json
import tempfile
import unittest
from pathlib import Path

from minion.boundary import Boundary
from minion.chat import ChatModel, LlamaCpp
from minion.harness import HarnessCall, Policy
from minion.history import History
from minion.loop import Exec, HistoryRead, Message, ModelTurn, Read, run

SELECTOR = """\
if failed:
    keep()
for call in calls:
    if call.tool == "read" and not seen(call.path):
        remember(call.path)
        keep()
    elif call.tool == "exec":
        brief()
"""


class SelectorTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.boundary = Boundary.create(self.root)
        self.opening = (Message("system", "rules"), Message("user", "task"))

    def test_program_can_retain_failures_and_latest_read_per_path(self):
        policy = Policy(selector=SELECTOR)
        old = (Message("assistant", "old", (Read("a"),)), Message("tool", "ok read\nold"))
        failed = (Message("assistant", "fail", (Read("b"), Read("a"))),
                  Message("tool", "error read\nmissing"), Message("tool", "ok read\nvalue"))
        execute = (Message("assistant", "run", (Exec("true"),)), Message("tool", "ok exec\nexit 0\n" + "x" * 800))
        new = (Message("assistant", "new", (Read("a"),)), Message("tool", "ok read\nnew"))
        original = self.opening + old + failed + execute + new
        view = policy.project(original)
        self.assertEqual(view[:5], self.opening + failed)
        self.assertEqual(view[5], execute[0])
        self.assertIn("exit 0", view[6].content)
        self.assertLess(len(view[6].content), 100)
        self.assertEqual(view[-2:], new)
        self.assertEqual(policy.project(original), view)
        self.assertEqual(Policy().project(original), original)

    def test_protected_context_and_structured_results(self):
        data = (Message("assistant", "q", (HistoryRead(), HarnessCall("inspect"))),
                Message("tool", 'ok history\n{"runs":[]}'), Message("tool", 'ok harness-policy\n{"active":{}}'))
        newest = (Message("assistant", "new", (Read("file"),)), Message("tool", "ok read\nhello"))
        original = self.opening + data + newest
        self.assertEqual(Policy(selector="brief()").project(original), original)
        self.assertEqual(Policy(selector="if age == 0:\n    keep()").project(original), self.opening + newest)

    def test_old_revision_unchanged(self):
        self.assertEqual(Policy("Check assumptions.", 1, 256).revision,
                         "5fd0bb30cee4c2bd89fe0a19db51be6c3ecdd83183fe72bb3dc829f0a6228aa2")
        self.assertNotEqual(Policy(selector="keep()").revision, Policy().revision)

    def test_chat_program_lifecycle_and_history(self):
        policy = Policy(selector=SELECTOR)
        requests = []

        class Transport:
            def post(self, url, headers, body, timeout):
                request = json.loads(body)
                requests.append(request)
                match len(requests):
                    case 1:
                        args = HarnessCall("test", policy).arguments()
                    case 2:
                        report = json.loads(request["messages"][-1]["content"].split("\n", 1)[1])
                        args = {"action": "activate", "revision": report["revision"]}
                    case 3 | 4:
                        args = {"path": "a"}
                    case 5:
                        args = {"action": "rollback"}
                    case _:
                        return 200, b'{"choices":[{"message":{"content":"done"}}]}'
                name = "read" if "path" in args else "harness-policy"
                call = {"function": {"name": name, "arguments": args}}
                return 200, json.dumps({"choices": [{"message": {"tool_calls": [call]}}]}).encode()

        (self.root / "a").write_text("data")
        model = ChatModel(LlamaCpp("http://localhost", "m"), Transport(), self_modify=True)
        log = History(self.root / "history.db")
        self.addCleanup(log.close)
        result = run(model, self.boundary, "task", history=log, source="llama", self_modify=True)
        self.assertEqual(result.final, "done")
        self.assertIn("selector", json.dumps(requests[0]["tools"]))
        self.assertEqual(len(requests[4]["messages"]), 4)
        self.assertEqual(len(requests[5]["messages"]), 12)
        self.assertEqual(json.loads(requests[5]["messages"][2]["tool_calls"][0]["function"]["arguments"])
                         ["policy"]["selector"], SELECTOR)
        record = log.runs()[0]
        self.assertEqual(record.final_policy_revision, Policy().revision)
        self.assertIn(policy.revision, [getattr(step, "policy_revision", None) for step in record.steps])

    def play(self, *turns, log=None, enabled=True):
        actions = iter(turns)
        seen = []

        class Model:
            def complete(self, messages):
                seen.append(messages)
                return ModelTurn("", next(actions, ()))

        outcome = run(Model(), self.boundary, "task", history=log, source="script", self_modify=enabled)
        self.assertEqual(outcome.status, "finished")
        return seen, outcome.messages

    def test_reject_unsupported_code_even_in_dead_branches(self):
        policy = Policy(selector=SELECTOR)
        for source in ("import os", "while True:\n    keep()", "if False:\n    open('x')",
                       "if age > 99:\n    keep(1)", "if call.path:\n    keep()", "if :", " ",
                       "for call in calls:\n    for call in calls:\n        keep()", "keep()\n" * 100,
                       "if age.__class__:\n    keep()", "x" * 4097):
            with self.subTest(source=source[:40]):
                _, full = self.play((HarnessCall("test", policy), HarnessCall("test", Policy(selector=source)),
                                     HarnessCall("activate", revision=policy.revision)))
                self.assertTrue(full[-3].content.startswith("error harness-policy"))
                self.assertIn("test this revision first", full[-2].content)
        self.assertFalse((self.root / ".minion/harness.json").exists())

    def test_persistence_rollback_and_opt_out(self):
        policy = Policy(selector="if failed:\n    keep()")
        self.play((HarnessCall("test", policy), HarnessCall("activate", revision=policy.revision)))
        (self.root / "a").write_text("hello")
        turns = ((Read("a"),), (Read("a"),))
        seen, _ = self.play(*turns, (HarnessCall("rollback"),))
        self.assertEqual(len(seen[2]), 4)
        self.assertEqual(len(seen[3]), 8)
        self.play((HarnessCall("rollback"),))
        self.assertEqual(len(self.play(*turns, enabled=False)[0][-1]), 6)
        self.assertEqual(len(self.play(*turns)[0][-1]), 4)

    def test_data_dependent_failure_recovers_and_records_actual_revision(self):
        log = History(self.root / "log.db")
        self.addCleanup(log.close)
        prior = Policy("Use tests.", selector="keep()")
        policy = Policy(selector='if age > 2 and chars < "unknown":\n    keep()')
        for p in (prior, policy):
            self.play((HarnessCall("test", p), HarnessCall("activate", revision=p.revision)))
        seen, _ = self.play(*[(Read("missing"),)] * 5, log=log)
        self.assertIn("Use tests.", seen[-1][0].content)
        self.assertIn("incompatible", seen[-1][0].content)
        result = log.runs()[0]
        transitions = [s for s in result.steps if getattr(s, "action", None) == "fallback"]
        self.assertEqual(len(transitions), 1)
        self.assertEqual(transitions[0].previous_revision, policy.revision)
        self.assertEqual(transitions[0].policy_revision, prior.revision)
        self.assertEqual(result.steps[-1].policy_revision, prior.revision)

    def test_work_limit_and_ambiguous_policy(self):
        from minion.selector import SelectorError
        turn = (Message("assistant", "", (Read("a"),)), Message("tool", "ok read\nbody"))
        with self.assertRaisesRegex(SelectorError, "work limit"):
            Policy(selector=SELECTOR).project(self.opening + turn * 2000)
        _, full = self.play((HarnessCall("test", Policy(recent_turns=2, selector="keep()")),))
        self.assertIn("recent_turns=0", full[-2].content)

    def test_selector_startup_rejects_unsupported_persisted_program(self):
        valid = Policy(selector=SELECTOR)
        self.play((HarnessCall("test", valid), HarnessCall("activate", revision=valid.revision)))
        bad = Policy(selector="while True:\n    keep()")
        path = self.root / ".minion/harness.alt.json"
        path.write_text(json.dumps({"generation": 2, "revision": bad.revision, "policy": bad.fields()}))
        _, full = self.play((HarnessCall("inspect"),))
        report = json.loads(full[-2].content.split("\n", 1)[1])
        self.assertTrue(report["recovered"])
        self.assertEqual(report["revision"], valid.revision)
        self.assertEqual(report["active"]["selector"], SELECTOR)

    def test_selector_budget_counts_retained_results(self):
        turn = (Message("assistant", "", (Read("a"),)), Message("tool", "ok read\nabc"))
        policy = Policy(selector="if kept < 3 and kept_chars < 20:\n    keep()")
        self.assertEqual(policy.project(self.opening + turn * 5), self.opening + turn * 2)

    def test_double_fallback_then_replacement_rolls_back_to_defaults_after_restart(self):
        from minion.harness import Guardian

        for name in ("A", "B"):
            bad = Policy(name, selector='if age > 2 and chars < "unknown":\n    keep()')
            self.play((HarnessCall("test", bad), HarnessCall("activate", revision=bad.revision)))
        guardian = Guardian(self.boundary)
        before = [path.read_bytes() for path in guardian.paths]
        turn = (Message("assistant", "", (Read("a"),)), Message("tool", "ok read\nvalue"))
        conversation = self.opening + turn * 4
        self.assertEqual(guardian.project(conversation), conversation)
        self.assertEqual(guardian.active, Policy())
        self.assertEqual([path.read_bytes() for path in guardian.paths], before)

        corrected = Policy("C", selector="keep()")
        guardian.handle(HarnessCall("test", corrected))
        guardian.handle(HarnessCall("activate", revision=corrected.revision))
        self.assertEqual(guardian.previous, Policy())
        restarted = Guardian(self.boundary)
        self.assertEqual(restarted.active, corrected)
        restarted.handle(HarnessCall("rollback"))
        self.assertEqual(restarted.active, Policy())
        self.assertEqual(Guardian(self.boundary).active, Policy())

    def test_boolean_operators_return_operands_and_short_circuit(self):
        turn = (Message("assistant", "", (Read("a"),)), Message("tool", "ok read\nvalue"))
        original = self.opening + turn * 4
        for condition in ('(call.path or "none") == "a"', '(call.path and "other") == "other"',
                          '(call.path or age < "invalid") == "a"', '("" and age < "invalid") == ""',
                          '("" or 0 or call.path) == "a"', '(call.path and 3 and 7) == 7'):
            with self.subTest(condition=condition):
                source = f"for call in calls:\n    if {condition}:\n        keep()"
                self.assertEqual(Policy(selector=source).project(original), original)

    def test_legacy_slots_without_parent_revision_still_roll_back(self):
        directory = self.root / ".minion"
        directory.mkdir()
        for generation, filename in enumerate(("harness.json", "harness.alt.json"), 1):
            policy = Policy(f"generation {generation}")
            (directory / filename).write_text(json.dumps({
                "generation": generation, "revision": policy.revision, "policy": policy.fields(),
            }))
        seen, _ = self.play((HarnessCall("rollback"),))
        self.assertIn("generation 2", seen[0][0].content)
        self.assertIn("generation 1", seen[1][0].content)
        self.assertIn("generation 1", self.play()[0][0][0].content)

    def test_oversized_unicode_policy_is_rejected_before_activation(self):
        prefix = "keep() #"
        oversized = Policy("🙂" * 4096, selector=prefix + "🙂" * (4096 - len(prefix)))
        _, full = self.play((HarnessCall("test", oversized), HarnessCall("activate", revision=oversized.revision)))
        self.assertTrue(full[-3].content.startswith("error harness-policy"))
        self.assertIn("32768 bytes", full[-3].content)
        self.assertIn("test this revision first", full[-2].content)
        self.assertFalse((self.root / ".minion/harness.json").exists())
        fits = Policy("🙂" * 4096, selector=prefix + "🙂" * 3800)
        _, full = self.play((HarnessCall("test", fits), HarnessCall("activate", revision=fits.revision)))
        self.assertIn(fits.revision, full[-2].content)
