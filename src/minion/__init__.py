from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from pathlib import Path


class _Script:
    def __init__(self, turns: tuple[ModelTurn, ...]) -> None:
        self._turns = turns
        self._index = 0

    def complete(self, _messages: tuple[object, ...]) -> ModelTurn:
        from minion.loop import ModelStopped, ModelTurn

        if self._index >= len(self._turns):
            raise ModelStopped("script ended before a terminal turn")
        turn = self._turns[self._index]
        self._index += 1
        return turn


def main(argv: list[str] | None = None) -> int:
    from minion.boundary import Boundary, BoundaryError
    from minion.catalog import Catalog
    from minion.chat import ChatModel, Frontier, LlamaCpp
    from minion.harness import FILES
    from minion.history import History
    from minion.loop import run
    from minion.routing import Adaptive

    parser = argparse.ArgumentParser(prog="minion")
    parser.add_argument("--root", type=Path)
    parser.add_argument("--protected", type=Path, action="append", default=[])
    parser.add_argument("--max-steps", type=int, default=16)
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--script", type=Path)
    parser.add_argument("--llama")
    parser.add_argument("--frontier")
    parser.add_argument("--model")
    parser.add_argument("--adaptive", action="store_true", help="route turns between llama.cpp and frontier")
    parser.add_argument("--local-model")
    parser.add_argument("--frontier-model")
    parser.add_argument("--max-frontier-calls", type=int, help="hard per-run attempt limit in adaptive mode")
    parser.add_argument("--task-kind", help="group similar adaptive tasks for routing history")
    parser.add_argument("--history", type=Path)
    parser.add_argument("--self-modify", action="store_true", help="enable workspace harness policies")
    parser.add_argument("task", nargs="?")
    args = parser.parse_args(argv)
    if args.root is None or args.task is None or _mode_rejected(args):
        parser.print_usage(sys.stderr)
        return 2
    api_key = ""
    if args.frontier is not None and args.max_frontier_calls != 0:
        found = os.environ.get("MINION_API_KEY")
        if not found:
            print("MINION_API_KEY is unset or empty", file=sys.stderr)
            return 2
        api_key = found
    protected: list[Path] = []
    for path in args.protected:
        protected.append(path if path.is_absolute() else args.root / path)
    history = None
    try:
        if not args.root.resolve().is_dir():
            Boundary.create(args.root)
        history_path = _history_file(args.root, args.history)
        boundary = Boundary.create(args.root, tuple(protected))
        catalog_path = boundary.root / ".minion" / "catalog.json"
        if history_path.is_relative_to(catalog_path):
            raise ValueError("history and catalog paths conflict")
        if any(history_path.is_relative_to(catalog_path.parent / name) for name in FILES):
            raise ValueError("history and harness paths conflict")
        catalog = Catalog(catalog_path)
        if args.script is not None:
            model = _load_script(args.script, catalog)
            model_name = ""
            source = "script"
        elif args.adaptive:
            settings = {"catalog": catalog, "self_modify": args.self_modify}
            local = ChatModel(LlamaCpp(args.llama, args.local_model), **settings)
            remote = None
            if args.max_frontier_calls:
                remote = ChatModel(Frontier(args.frontier, args.frontier_model, api_key), **settings)
            model = Adaptive(local, remote, args.local_model, args.frontier_model, args.max_frontier_calls,
                             args.task_kind if args.task_kind is not None else "general",
                             (args.llama.rstrip("/"), args.frontier.rstrip("/")))
            model_name = ""
            source = "adaptive"
        elif args.llama is not None:
            model = ChatModel(LlamaCpp(args.llama, args.model), catalog=catalog, self_modify=args.self_modify)
            model_name = args.model
            source = "llama"
        else:
            model = ChatModel(Frontier(args.frontier, args.model, api_key), catalog=catalog, self_modify=args.self_modify)
            model_name = args.model
            source = "frontier"
        history_path.parent.mkdir(parents=True, exist_ok=True)
        if history_path.parent.is_relative_to(boundary.root):
            boundary = boundary.protect_runtime_directory(history_path.parent)
        history = History(history_path)
        result = run(
            model,
            boundary,
            args.task,
            max_steps=args.max_steps,
            timeout=args.timeout,
            history=history,
            model_name=model_name,
            source=source,
            catalog=catalog,
            self_modify=args.self_modify,
        )
    except (BoundaryError, ValueError, OSError, sqlite3.Error) as exc:
        print(exc, file=sys.stderr)
        return 2
    finally:
        if history is not None:
            history.close()
    if result.status == "finished":
        print(result.final)
        return 0
    if result.final:
        print(result.final, file=sys.stderr)
    return 1


def _history_file(root: Path, given: Path | None) -> Path:
    resolved_root = root.resolve()
    if given is not None and given.is_absolute():
        history_path = given.resolve()
        supplied_absolute = True
    else:
        relative = Path(".minion") / "history.sqlite" if given is None else given
        history_path = (root / relative).resolve()
        supplied_absolute = False
    inside = history_path.is_relative_to(resolved_root) and history_path != resolved_root
    if not inside:
        if supplied_absolute:
            return history_path
        raise ValueError("history file must stay inside the workspace")
    if history_path.parent == resolved_root:
        raise ValueError("history file must be in a subdirectory of the workspace")
    return history_path


def _mode_rejected(args: argparse.Namespace) -> bool:
    if args.adaptive:
        return not (
            args.script is None and args.model is None and args.llama and args.frontier
            and args.local_model and args.frontier_model
            and args.max_frontier_calls is not None and args.max_frontier_calls >= 0
        )
    if any(value is not None for value in (args.local_model, args.frontier_model, args.max_frontier_calls, args.task_kind)):
        return True
    count = (args.script is not None) + (args.llama is not None) + (args.frontier is not None)
    if count != 1:
        return True
    if args.script is not None:
        return args.model is not None
    return not args.model


def _load_script(path: Path, catalog: Catalog) -> _Script:
    turns: list[ModelTurn] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"line {line_number} is not valid JSON") from exc
        turns.append(_parse_turn(payload, catalog))
    return _Script(tuple(turns))


def _parse_turn(payload: object, catalog: Catalog) -> ModelTurn:
    from minion.loop import ModelTurn

    if not isinstance(payload, dict):
        raise ValueError("a turn must be a JSON object")
    text = payload.get("text", "")
    calls = payload.get("calls", [])
    if not isinstance(text, str) or not isinstance(calls, list):
        raise ValueError("a turn needs text and calls")
    from minion.loop import parse_call

    parsed = []
    for item in calls:
        if not isinstance(item, dict):
            raise ValueError("a call must be a JSON object")
        tool = item.pop("tool", None)
        parsed.append(parse_call(tool, item, catalog))
    return ModelTurn(text, tuple(parsed))
