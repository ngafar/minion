"""Editable prompt and context policy. The guardian and its probes stay in the runtime."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

from minion.boundary import Boundary, BoundaryError
from minion.selector import SelectorError, select

if TYPE_CHECKING:
    from minion.loop import Message

FILES = ("harness.json", "harness.alt.json")
GUIDE = (
    " harness-policy controls the workspace prompt and context. Inspect before changing it. "
    "Use action test with a complete policy, then activate with the returned revision if useful. "
    "Changes apply on the next turn. Use rollback to restore the previous policy or reset for defaults. "
    "For a custom context algorithm, use recent_turns=0 and a selector. "
    "Read source selector.py for the supported Python subset."
)


@dataclass(frozen=True)
class Policy:
    instructions: str = ""
    recent_turns: int = 0
    tool_chars: int = 0
    selector: str = ""

    def __post_init__(self):
        if not isinstance(self.instructions, str) or type(self.recent_turns) is not int or type(self.tool_chars) is not int:
            raise ValueError("expected string instructions and integer limits")
        if not isinstance(self.selector, str):
            raise ValueError("selector must be a string")

    def fields(self) -> dict[str, object]:
        # Preserve the revision and wire format of pre-selector policies.
        data = asdict(self)
        if not self.selector:
            del data["selector"]
        return data

    def validate(self) -> None:
        if self.selector and self.recent_turns:
            raise ValueError("use recent_turns=0 with a selector")
        if len(self.instructions) > 4096 or "\0" in self.instructions:
            raise ValueError("instructions must be at most 4096 characters and contain no NUL")
        self.instructions.encode("utf-8")
        if not 0 <= self.recent_turns <= 128:
            raise ValueError("recent_turns must be 0 to 128")
        if self.tool_chars != 0 and not 256 <= self.tool_chars <= 65536:
            raise ValueError("tool_chars must be 0 or 256 to 65536")

    @property
    def revision(self) -> str:
        return hashlib.sha256(json.dumps(self.fields(), sort_keys=True).encode()).hexdigest()

    def project(self, messages: tuple[Message, ...]) -> tuple[Message, ...]:
        system, task = messages[:2]
        if self.instructions:
            system = replace(system, content=system.content + "\nWorkspace policy:\n" + self.instructions)
        start = 2
        if self.recent_turns:
            turns = [i for i, m in enumerate(messages) if m.role == "assistant"]
            if len(turns) > self.recent_turns:
                start = turns[-self.recent_turns]
        context = messages[start:]
        if self.selector:
            context = select(self.selector, context)
        view = [system, task]
        marker = "\n[truncated]"
        for message in context:
            if (self.tool_chars and message.role == "tool" and len(message.content) > self.tool_chars
                    and not message.content.startswith(("ok harness-policy\n", "ok history\n"))):
                message = replace(message, content=message.content[:self.tool_chars - len(marker)] + marker)
            view.append(message)
        return tuple(view)


@dataclass(frozen=True)
class HarnessCall:
    action: str
    policy: Policy | None = None
    revision: str = ""

    def arguments(self) -> dict[str, object]:
        args: dict[str, object] = {"action": self.action}
        if self.policy is not None:
            args["policy"] = self.policy.fields()
        if self.revision:
            args["revision"] = self.revision
        return args

    @classmethod
    def parse(cls, args: dict) -> HarnessCall:
        action = args.get("action")
        if action in ("inspect", "rollback", "reset") and args.keys() == {"action"}:
            return cls(action)
        if action == "activate" and args.keys() == {"action", "revision"} and isinstance(args["revision"], str):
            return cls(action, revision=args["revision"])
        if action == "test" and args.keys() == {"action", "policy"}:
            return cls(action, policy=_policy(args["policy"]))
        raise ValueError("invalid harness-policy arguments")


def _policy(data: object) -> Policy:
    required = {"instructions", "recent_turns", "tool_chars"}
    if not isinstance(data, dict) or data.keys() - {"selector"} != required:
        raise ValueError("expected instructions, recent_turns and tool_chars")
    return Policy(**data)


def _probe(policy: Policy) -> dict:
    from minion.loop import Exec, Message, Read

    policy.validate()
    opening = (Message("system", "runtime"), Message("user", "task"))
    turn = (Message("assistant", "", (Read("a"), Read("b"))),
            Message("tool", "ok read\n" + "x" * 1000), Message("tool", "error read\nmissing"))
    turns = (turn, turn, turn)
    if policy.selector:
        # Exercise a duplicate read, a successful command, and a multi-call failure.
        turns = (
            (Message("assistant", "old read", (Read("a"),)), turn[1]),
            (Message("assistant", "command", (Exec("true"),)), Message("tool", "ok exec\nexit 0\n" + "y" * 800)),
            turn,
        )
    view = policy.project(opening + tuple(m for group in turns for m in group))
    if (len(view) < 5 or view[0].role != "system" or not view[0].content.startswith("runtime")
            or view[1] != opening[1] or view[-3] != turn[0] or view[-1] != turn[2]
            or policy.project(opening) != view[:2]):
        raise ValueError("policy failed conversation checks")
    index = 2
    kept = []
    for group in turns:
        assistant = group[0]
        if index < len(view) and view[index] == assistant:
            kept.append(assistant.content or "multi-call")
            index += 1
            for _ in assistant.calls:
                if index >= len(view) or view[index].role != "tool":
                    raise ValueError("policy lost a tool result")
                index += 1
    if index != len(view) or (not policy.selector and len(kept) != min(policy.recent_turns or 3, 3)):
        raise ValueError("policy failed turn checks")
    return {"revision": policy.revision, "sample_turns": len(kept), "sample_kept": kept,
            "sample_tool_chars": len(view[-2].content), "original_tool_chars": len(turn[1].content)}


def _load(path: Path) -> tuple[int, Policy]:
    with path.open("rb") as f:
        raw = f.read(32769)
    if len(raw) > 32768:
        raise ValueError("oversized policy")
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict) or data.keys() != {"generation", "revision", "policy"}:
        raise ValueError("invalid policy file")
    generation = data["generation"]
    if type(generation) is not int or not 1 <= generation < 2**63:
        raise ValueError("invalid generation")
    policy = _policy(data["policy"])
    if data["revision"] != policy.revision:
        raise ValueError("policy revision mismatch")
    _probe(policy)
    return generation, policy


def _write(path: Path, generation: int, policy: Policy) -> None:
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8",
                                     delete_on_close=False) as handle:
        json.dump({"generation": generation, "revision": policy.revision, "policy": policy.fields()},
                  handle, ensure_ascii=False)
        handle.flush()
        os.fsync(handle.fileno())
        handle.close()
        if _load(Path(handle.name)) != (generation, policy):
            raise ValueError("policy did not round-trip")
        os.replace(handle.name, path)


class Guardian:
    def __init__(self, boundary: Boundary):
        self.boundary = boundary
        directory = boundary.root / ".minion"
        self.paths = tuple(directory / name for name in FILES)
        self.candidate: Policy | None = None
        self.recovered = False
        self.fallback_reason = ""
        versions = []
        for index, path in enumerate(self.paths):
            if path.resolve() != path or (path.exists() and not path.is_file()):
                raise BoundaryError(f"invalid harness path {path}")
            try:
                generation, policy = _load(path)
            except FileNotFoundError:
                continue
            except (ValueError, RecursionError):
                self.recovered = True
                continue
            versions.append((generation, index, policy))

        # Replace only the inactive slot. A failed save leaves both generations usable.
        versions.sort(reverse=True)
        self.generation, current, self.active = versions[0] if versions else (0, 1, Policy())
        self.next_slot = 1 - current
        self.previous = versions[1][2] if len(versions) == 2 else None
        if self.previous is None and self.active != Policy():
            self.previous = Policy()

    def project(self, messages: tuple[Message, ...]) -> tuple[Message, ...]:
        try:
            return self.active.project(messages)
        except SelectorError as exc:
            # A real conversation can exceed the probe's work limit. Do not
            # write state during inference or keep retrying a failed selector.
            self.active = self.previous or Policy()
            # Keep the working slot intact if the model saves a replacement.
            self.next_slot = 1 - self.next_slot
            self.previous = None
            self.candidate = None
            self.recovered = True
            self.fallback_reason = str(exc)
            try:
                return self.active.project(messages)
            except SelectorError:
                self.active = Policy()
                return messages

    def handle(self, call: HarnessCall) -> str:
        if call.action == "inspect":
            return json.dumps({"active": self.active.fields(), "revision": self.active.revision,
                               "previous": self.previous.revision if self.previous else None,
                               "tested": self.candidate.revision if self.candidate else None,
                               "recovered": self.recovered, "fallback_reason": self.fallback_reason})
        if call.action == "test" and call.policy is not None:
            self.candidate = None
            report = _probe(call.policy)
            self.candidate = call.policy
            return json.dumps(report)
        if call.action == "activate":
            if self.candidate is None or call.revision != self.candidate.revision:
                raise ValueError("test this revision first")
            target = self.candidate
        elif call.action == "rollback" and self.previous is not None:
            target = self.previous
        elif call.action == "reset":
            target = Policy()
        else:
            raise ValueError("no previous policy")
        _probe(target)
        if target != self.active or self.recovered:
            for path in self.paths:
                self.boundary.check_runtime_write(path)
            _write(self.paths[self.next_slot], self.generation + 1, target)
            self.generation += 1
            self.next_slot = 1 - self.next_slot
            self.previous, self.active = self.active, target
            self.recovered = False
            self.fallback_reason = ""
        self.candidate = None
        return json.dumps({"active": self.active.revision})
