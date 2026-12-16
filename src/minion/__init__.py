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
    from minion.chat import ChatModel, Frontier, LlamaCpp
    from minion.history import History
    from minion.loop import run

    parser = argparse.ArgumentParser(prog="minion")
    parser.add_argument("--root", type=Path)
    parser.add_argument("--protected", type=Path, action="append", default=[])
    parser.add_argument("--max-steps", type=int, default=16)
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--script", type=Path)
    parser.add_argument("--llama")
    parser.add_argument("--frontier")
    parser.add_argument("--model")
    parser.add_argument("--history", type=Path)
    parser.add_argument("task", nargs="?")
    args = parser.parse_args(argv)
    if args.root is None or args.task is None or _mode_rejected(args):
        parser.print_usage(sys.stderr)
        return 2
    api_key = ""
    if args.frontier is not None:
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
        if args.script is not None:
            model = _load_script(args.script)
            model_name = ""
            source = "script"
        elif args.llama is not None:
            model = ChatModel(LlamaCpp(args.llama, args.model))
            model_name = args.model
            source = "llama"
        else:
            model = ChatModel(Frontier(args.frontier, args.model, api_key))
            model_name = args.model
            source = "frontier"
        if _protect_history(args.root, history_path, protected):
            boundary = Boundary.create(args.root, tuple(protected))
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


def _protect_history(root: Path, history_path: Path, protected: list[Path]) -> bool:
    parent = history_path.parent
    parent.mkdir(parents=True, exist_ok=True)
    if not parent.is_relative_to(root.resolve()):
        return False
    protected.append(parent)
    return True


def _mode_rejected(args: argparse.Namespace) -> bool:
    count = (args.script is not None) + (args.llama is not None) + (args.frontier is not None)
    if count != 1:
        return True
    if args.script is not None:
        return args.model is not None
    return not args.model


def _load_script(path: Path) -> _Script:
    turns: list[ModelTurn] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"line {line_number} is not valid JSON") from exc
        turns.append(_parse_turn(payload))
    return _Script(tuple(turns))


def _parse_turn(payload: object) -> ModelTurn:
    from minion.loop import ModelTurn

    if not isinstance(payload, dict):
        raise ValueError("a turn must be a JSON object")
    text = payload.get("text", "")
    calls = payload.get("calls", [])
    if not isinstance(text, str) or not isinstance(calls, list):
        raise ValueError("a turn needs text and calls")
    return ModelTurn(text, tuple(_parse_call(item) for item in calls))


def _parse_call(item: object) -> Read | Edit | Exec | Source | HistoryRead:
    from minion.history import PAGE_DEFAULT
    from minion.loop import Edit, Exec, HistoryRead, Read, Source

    if not isinstance(item, dict):
        raise ValueError("a call must be a JSON object")
    tool = item.get("tool")
    if tool == "read" and isinstance(item.get("path"), str):
        return Read(item["path"])
    if tool == "edit" and all(isinstance(item.get(key), str) for key in ("path", "old", "new")):
        return Edit(item["path"], item["old"], item["new"])
    if tool == "exec" and isinstance(item.get("command"), str):
        return Exec(item["command"])
    if tool == "source" and isinstance(item.get("path"), str):
        return Source(item["path"])
    if tool == "history":
        run_id = item.get("run_id", "")
        limit = item.get("limit", PAGE_DEFAULT)
        offset = item.get("offset", 0)
        if isinstance(run_id, str) and type(limit) is int and type(offset) is int:
            return HistoryRead(run_id, limit, offset)
    raise ValueError(f"unknown tool {tool}")
