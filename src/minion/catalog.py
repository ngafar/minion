"""Workspace-local tools and skills. A single process owns catalog writes."""

import json
import os
import re
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

_RESERVED = {"read", "edit", "exec", "source", "history", "save_tool", "save_skill", "skill"}


def _name(value: str) -> None:
    if not isinstance(value, str) or not re.fullmatch("[a-z][a-z0-9_]{0,31}", value):
        raise ValueError("name is invalid")
    if value in _RESERVED:
        raise ValueError("name is reserved")


def _text(label: str, value: str, limit: int) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} is empty")
    if len(value) > limit:
        raise ValueError(f"{label} is too long")
    value.encode("utf-8")


@dataclass(frozen=True)
class ToolRecord:
    name: str
    description: str
    command: str

    def __post_init__(self):
        _name(self.name)
        _text("description", self.description, 1024)
        _text("command", self.command, 4096)
        if "\0" in self.command:
            raise ValueError("command is invalid")


@dataclass(frozen=True)
class SkillRecord:
    name: str
    body: str

    def __post_init__(self):
        _name(self.name)
        _text("body", self.body, 32768)


def _records[T: (ToolRecord, SkillRecord)](rows: object, kind: type[T]) -> dict[str, T]:
    if not isinstance(rows, list) or len(rows) > 32:
        raise ValueError("invalid list")
    result = {}
    for row in rows:
        record = kind(**row)
        if record.name in result:
            raise ValueError("duplicate name")
        result[record.name] = record
    return result


class Catalog:
    def __init__(self, path: Path) -> None:
        self.path = path.absolute()
        self._tools: dict[str, ToolRecord] = {}
        self._skills: dict[str, SkillRecord] = {}
        if self.path.resolve() != self.path:
            raise ValueError("catalog is invalid")
        try:
            raw = self.path.read_bytes()
        except FileNotFoundError:
            return
        try:
            data = json.loads(raw.decode("utf-8"))
        except (ValueError, RecursionError):
            raise ValueError("catalog is not valid JSON") from None
        try:
            if not isinstance(data, dict) or data.keys() != {"tools", "skills"}:
                raise ValueError("unexpected keys")
            self._tools = _records(data["tools"], ToolRecord)
            self._skills = _records(data["skills"], SkillRecord)
        except (TypeError, ValueError):
            raise ValueError("catalog is invalid") from None

    def tools(self) -> tuple[ToolRecord, ...]:
        return tuple(self._tools.values())

    def skills(self) -> tuple[SkillRecord, ...]:
        return tuple(self._skills.values())

    def tool(self, name: str) -> ToolRecord | None:
        return self._tools.get(name)

    def skill(self, name: str) -> SkillRecord | None:
        return self._skills.get(name)

    def save_tool(self, name: str, description: str, command: str) -> None:
        tools = self._tools | {name: ToolRecord(name, description, command)}
        self._write(tools, self._skills)
        self._tools = tools

    def save_skill(self, name: str, body: str) -> None:
        skills = self._skills | {name: SkillRecord(name, body)}
        self._write(self._tools, skills)
        self._skills = skills

    def _write(self, tools: dict[str, ToolRecord], skills: dict[str, SkillRecord]) -> None:
        if len(tools) > 32:
            raise ValueError("too many tools")
        if len(skills) > 32:
            raise ValueError("too many skills")
        data = {"tools": [asdict(t) for t in tools.values()], "skills": [asdict(s) for s in skills.values()]}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", dir=self.path.parent, encoding="utf-8",
                                         delete_on_close=False) as handle:
            json.dump(data, handle, ensure_ascii=False, separators=(",", ":"))
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
            os.replace(handle.name, self.path)
