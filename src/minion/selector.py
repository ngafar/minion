"""Bounded interpreter for model-written context selectors.

Only the runtime handles messages. Programs see scalar metadata and choose
whole turns. The parsed tree is never passed to Python's execution machinery.
"""
from __future__ import annotations

import ast
import operator
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from minion.loop import Message


class SelectorError(ValueError):
    pass


DROP, BRIEF, KEEP = range(3)


@dataclass
class _State:
    seen: set[str] = field(default_factory=set)
    kept: int = 0
    kept_chars: int = 0
    mode: int = DROP
    turn: dict = field(default_factory=dict)
    calls: list[dict] = field(default_factory=list)
    call: dict = field(default_factory=dict)


_COMPARE = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
            ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge}


def _expression(node: ast.expr, in_loop: bool):
    """Build only known operations, including for branches the probes won't visit."""
    match node:
        case ast.Constant(value=value) if type(value) in (str, int, bool):
            return lambda state: value
        case ast.Name(id=name) if name in ("age", "failed", "chars"):
            return lambda state: state.turn[name]
        case ast.Name(id="kept"):
            return lambda state: state.kept
        case ast.Name(id="kept_chars"):
            return lambda state: state.kept_chars
        case ast.Attribute(value=ast.Name(id="call"), attr=name) if in_loop and name in ("tool", "path", "failed", "chars"):
            return lambda state: state.call[name]
        case ast.Call(func=ast.Name(id="seen"), args=[ast.Attribute(value=ast.Name(id="call"), attr="path")],
                      keywords=[]) if in_loop:
            return lambda state: state.call["path"] in state.seen
        case ast.UnaryOp(op=ast.Not(), operand=value):
            operand = _expression(value, in_loop)
            return lambda state: not operand(state)
        case ast.BoolOp(op=op, values=values):
            stop_when = isinstance(op, ast.Or)
            parts = [_expression(value, in_loop) for value in values]

            def boolean(state):
                result = parts[0](state)
                for part in parts[1:]:
                    if bool(result) == stop_when:
                        break
                    result = part(state)
                return result

            return boolean
        case ast.Compare(left=a, ops=[op], comparators=[b]) if type(op) in _COMPARE:
            compare = _COMPARE[type(op)]
            left, right = _expression(a, in_loop), _expression(b, in_loop)
            return lambda state: compare(left(state), right(state))
    raise SelectorError(f"unsupported selector expression on line {node.lineno}")


def _statement(node: ast.stmt, in_loop: bool):
    match node:
        case ast.If(test=test, body=body, orelse=other):
            condition = _expression(test, in_loop)
            yes = _block(body, in_loop)
            no = _block(other, in_loop)

            def branch(state):
                (yes if condition(state) else no)(state)

            return branch
        case ast.For(target=ast.Name(id="call"), iter=ast.Name(id="calls"), body=body, orelse=[]) if not in_loop:
            visit = _block(body, True)

            def each(state):
                for state.call in state.calls:
                    visit(state)

            return each
        case ast.Expr(value=ast.Call(func=ast.Name(id=name), args=[], keywords=[])) if name in ("keep", "brief"):
            def choose(state):
                state.mode = max(state.mode, KEEP if name == "keep" else BRIEF)

            return choose
        case ast.Expr(value=ast.Call(func=ast.Name(id="remember"),
                                    args=[ast.Attribute(value=ast.Name(id="call"), attr="path")],
                                    keywords=[])) if in_loop:
            return lambda state: state.seen.add(state.call["path"])
    raise SelectorError(f"unsupported selector statement on line {node.lineno}")


def _block(nodes: list[ast.stmt], in_loop: bool):
    steps = [_statement(node, in_loop) for node in nodes]

    def execute(state):
        for step in steps:
            step(state)

    return execute


def _program(source: str):
    if len(source) > 4096 or "\0" in source:
        raise SelectorError("selector must be at most 4096 characters without NUL")
    try:
        tree = ast.parse(source, mode="exec")
    except (SyntaxError, ValueError, RecursionError, OverflowError) as exc:
        raise SelectorError("invalid selector syntax") from exc
    size = sum(1 for _ in ast.walk(tree))
    if not tree.body or size > 256:
        raise SelectorError("selector must contain code and at most 256 syntax nodes")
    return _block(tree.body, False), size


def _brief(result: Message, command: bool) -> Message:
    if not result.content.startswith("ok ") or result.content.startswith(("ok history\n", "ok harness-policy\n")):
        return result
    header, _, body = result.content.partition("\n")
    if command:
        header += "\n" + body.partition("\n")[0]
    return replace(result, content=header + "\n[omitted by selector]")


def select(source: str, messages: tuple[Message, ...]) -> tuple[Message, ...]:
    from minion.loop import Exec, Saved, tool_name

    execute, size = _program(source)
    # One outer pass and only non-nested loops over the calls of a single turn.
    if size * len(messages) > 100_000:
        raise SelectorError("selector work limit exceeded")
    state = _State()
    selected = []
    end = len(messages)
    starts = [i for i, m in enumerate(messages) if m.role == "assistant"]
    for age, start in enumerate(reversed(starts)):
        assistant, *results = messages[start:end]
        end = start
        state.calls = [
            {"tool": tool_name(call), "path": getattr(call, "path", ""),
             "failed": result.content.startswith("error "), "chars": len(result.content)}
            for call, result in zip(assistant.calls, results, strict=True)
        ]
        state.turn = {"age": age, "failed": any(c["failed"] for c in state.calls),
                      "chars": sum(c["chars"] for c in state.calls)}
        state.mode = KEEP if age == 0 else DROP
        try:
            execute(state)
        except TypeError as exc:
            raise SelectorError("selector compared incompatible values") from exc
        if state.mode:
            if state.mode == BRIEF:
                results = [_brief(result, isinstance(call, (Exec, Saved)))
                           for call, result in zip(assistant.calls, results, strict=True)]
            state.kept += 1
            state.kept_chars += sum(len(result.content) for result in results)
            selected.append((assistant, *results))
    return tuple(message for turn in reversed(selected) for message in turn)
