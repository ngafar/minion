"""Local-first routing. Configuration and call limits belong to the runtime."""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import TYPE_CHECKING

from minion.history import History, ModelFailure, ModelStep, RecordedRun, Route, ToolStep

if TYPE_CHECKING:
    from pathlib import Path
    from minion.loop import Model


@dataclass(frozen=True)
class RoutingPolicy:
    min_samples: int = 3
    success_target: int = 80
    probe_interval: int = 4

    def validate(self) -> None:
        for key, value, maximum in (("min_samples", self.min_samples, 16),
                                    ("success_target", self.success_target, 100),
                                    ("probe_interval", self.probe_interval, 16)):
            if type(value) is not int or not 1 <= value <= maximum:
                raise ValueError(f"{key} must be an integer from 1 to {maximum}")


@dataclass(frozen=True)
class Adaptive:
    local: Model
    frontier: Model | None
    local_model: str
    frontier_model: str
    max_frontier_calls: int
    task_kind: str = "general"
    endpoints: tuple[str, str] = ("", "")

    def __post_init__(self):
        if type(self.max_frontier_calls) is not int or self.max_frontier_calls < 0:
            raise ValueError("max-frontier-calls must be nonnegative")
        if self.max_frontier_calls and self.frontier is None:
            raise ValueError("missing frontier model")
        if not self.task_kind.strip() or len(self.task_kind) > 64:
            raise ValueError("task-kind must be 1 to 64 characters")

    def scope(self, root: Path) -> str:
        key = [str(root), self.local_model, self.frontier_model, self.endpoints, self.task_kind]
        return hashlib.sha256(json.dumps(key).encode()).hexdigest()


class Router:
    def __init__(self, config: Adaptive, root: Path, history: History):
        self.config = config
        self.remaining = config.max_frontier_calls
        self.scope = config.scope(root)
        self.samples = defaultdict(lambda: deque(maxlen=32))
        self.context = "start"
        self.last_source = ""
        self.retry = ""
        for record in history.routing_runs(self.scope):
            self._learn(record)

    def _learn(self, record: RecordedRun) -> None:
        # Ignore unfinished groups and policy-transition events between calls.
        last_model = next((s for s in reversed(record.steps) if isinstance(s, (ModelStep, ModelFailure))), None)
        pending = None
        for step in record.steps:
            if isinstance(step, (ModelStep, ModelFailure)):
                pending = step.route
                count = len(step.calls) if isinstance(step, ModelStep) else 0
                # Older logs can contain blank terminal turns marked finished.
                ok = (
                    isinstance(step, ModelStep)
                    and bool(step.calls or step.text.strip())
                    and not (step is last_model and record.status == "max_steps")
                )
            elif isinstance(step, ToolStep) and pending:
                count -= 1
                ok = ok and step.ok
            else:
                continue
            if pending and count == 0:
                self.samples[pending.context].append((pending.source, ok))
                pending = None

    def observe(self, route: Route, ok: bool) -> None:
        self.samples[route.context].append((route.source, ok))
        self.last_source = route.source
        self.context = "after_tools" if ok else "after_error"

    def retry_failure(self, route: Route) -> bool:
        self.samples[route.context].append((route.source, False))
        if route.reason == "transient_retry" or (route.source == "llama" and not self.remaining):
            return False
        self.retry = "frontier" if route.source == "llama" else "llama"
        return True

    def choose(self, policy: RoutingPolicy) -> tuple[Model, Route]:
        recent = self.samples[self.context]
        local = [ok for source, ok in recent if source == "llama"]
        remote = [ok for source, ok in recent if source == "frontier"]
        streak = 0
        for source, _ in reversed(recent):
            if source == "llama":
                break
            streak += 1

        source = "llama"
        if self.retry:
            source, self.retry = self.retry, ""
            reason = "transient_retry"
        elif not self.remaining:
            reason = "frontier_limit"
        elif self.context == "after_error" and self.last_source == "frontier":
            reason = "frontier_tool_error"
        elif streak >= policy.probe_interval:
            reason = "local_probe"
        elif (len(remote) >= policy.min_samples and len(local) >= policy.min_samples
              and sum(remote) * len(local) <= sum(local) * len(remote)):
            reason = "local_competitive"
        elif self.context == "after_error":
            source, reason = "frontier", "local_tool_error"
        elif len(local) < policy.min_samples:
            reason = "local_first"
        elif 100 * sum(local) < policy.success_target * len(local):
            source, reason = "frontier", "local_below_target"
        else:
            reason = "local_on_target"

        if source == "frontier":
            if self.remaining <= 0 or self.config.frontier is None:
                raise ValueError("frontier call limit reached")
            self.remaining -= 1
            model, name = self.config.frontier, self.config.frontier_model
        else:
            model, name = self.config.local, self.config.local_model
        return model, Route(source, name, self.config.task_kind, self.context, reason, self.remaining,
                            len(local), sum(local), len(remote), sum(remote))
