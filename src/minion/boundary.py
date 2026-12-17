from __future__ import annotations

import os
import stat
from dataclasses import dataclass
from pathlib import Path


class BoundaryError(Exception):
    pass


def _runtime_dir() -> Path:
    return Path(__file__).resolve().parent


def resolve_package_read(raw: str, root: Path | None = None) -> Path:
    try:
        base = _runtime_dir() if root is None else root.resolve()
        candidate = Path(raw)
        full = candidate if candidate.is_absolute() else base / candidate
        resolved = full.resolve(strict=False)
    except ValueError as exc:
        raise BoundaryError(str(exc)) from exc
    if not resolved.is_relative_to(base):
        raise BoundaryError(f"{raw} is outside the package")
    return resolved


@dataclass(frozen=True)
class Boundary:
    root: Path
    protected: tuple[Path, ...]
    _runtime_only: tuple[Path, ...] = ()

    def protect_runtime_directory(self, directory: Path) -> Boundary:
        """Add a sandbox restriction without granting exceptions to user protections."""
        path = directory.resolve()
        if not path.is_relative_to(self.root) or not path.is_dir():
            raise BoundaryError(f"{path} is not a workspace directory")
        if path in self.protected:
            return self
        return Boundary(self.root, (*self.protected, path), (*self._runtime_only, path))

    def check_runtime_write(self, path: Path) -> None:
        for protected in self.protected:
            if protected not in self._runtime_only and path.is_relative_to(protected):
                raise BoundaryError(f"{path} is protected")

    @staticmethod
    def create(root: Path, protected: tuple[Path, ...] = ()) -> Boundary:
        resolved_root = root.resolve()
        if not resolved_root.is_dir():
            raise BoundaryError(f"{resolved_root} is not a directory")
        paths: list[Path] = []
        runtime = _runtime_dir()
        if runtime.is_relative_to(resolved_root):
            paths.append(runtime)
        for raw in protected:
            path = raw.resolve()
            if not path.exists():
                raise BoundaryError(f"{path} does not exist")
            if not path.is_relative_to(resolved_root):
                raise BoundaryError(f"{path} is outside the workspace")
            if path not in paths:
                paths.append(path)
        return Boundary(resolved_root, tuple(paths))

    def resolve_read(self, raw: str) -> Path:
        return self._resolve_inside(raw)

    def resolve_write(self, raw: str) -> Path:
        path = self._resolve_inside(raw)
        self._refuse_protected(path)
        if path.is_file():
            info = path.stat()
            if stat.S_ISREG(info.st_mode) and info.st_nlink > 1:
                raise BoundaryError(f"{path} has another hard link")
            if (info.st_dev, info.st_ino) in self._protected_inodes():
                raise BoundaryError(f"{path} is a protected file")
        return path

    def assert_exec_safe(self) -> None:
        for dirpath, _dirnames, filenames in os.walk(self.root, followlinks=False):
            for name in filenames:
                path = Path(dirpath) / name
                try:
                    info = path.lstat()
                except OSError:
                    continue
                if stat.S_ISREG(info.st_mode) and info.st_nlink > 1:
                    raise BoundaryError(f"refusing exec, hard link at {path}")

    def _resolve_inside(self, raw: str) -> Path:
        try:
            candidate = Path(raw)
            full = candidate if candidate.is_absolute() else self.root / candidate
            resolved = full.resolve(strict=False)
        except ValueError as exc:
            raise BoundaryError(str(exc)) from exc
        if not resolved.is_relative_to(self.root):
            raise BoundaryError(f"{raw} is outside the workspace")
        return resolved

    def _refuse_protected(self, path: Path) -> None:
        for protected in self.protected:
            if path == protected or path.is_relative_to(protected):
                raise BoundaryError(f"{path} is protected")

    def _protected_inodes(self) -> set[tuple[int, int]]:
        found: set[tuple[int, int]] = set()
        for protected in self.protected:
            if protected.is_file():
                info = protected.stat()
                if stat.S_ISREG(info.st_mode):
                    found.add((info.st_dev, info.st_ino))
                continue
            if not protected.is_dir():
                continue
            for dirpath, _dirnames, filenames in os.walk(protected, followlinks=False):
                for name in filenames:
                    file_path = Path(dirpath) / name
                    try:
                        info = file_path.lstat()
                    except OSError:
                        continue
                    if stat.S_ISREG(info.st_mode):
                        found.add((info.st_dev, info.st_ino))
        return found
