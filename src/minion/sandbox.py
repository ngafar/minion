from __future__ import annotations

import ctypes
import json
import os
import re
import select
import shutil
import signal
import subprocess
import sys
import time
from typing import TYPE_CHECKING

from minion.boundary import BoundaryError

if TYPE_CHECKING:
    from minion.boundary import Boundary

_CREATE = 444
_ADD = 445
_RESTRICT = 446
_VERSION = 1
_RULE_PATH = 1
_OUTPUT_CAP = 65536
_ESCAPE = re.compile(r"\\([0-7]{3})")


def run_command(boundary: Boundary, command: str, timeout: float, input: str | None = None) -> tuple[int, str]:
    boundary.assert_exec_safe()
    if shutil.which("unshare") is None:
        raise BoundaryError("unshare is not available")
    proc = subprocess.Popen(
        [
            "unshare",
            "--user",
            "--map-root-user",
            "--mount",
            "--",
            sys.executable,
            "-I",
            "-m",
            "minion.sandbox",
        ],
        cwd=_launch_cwd(str(boundary.root)),
        env=_child_env(boundary, command, input),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    code, output, truncated, timed_out = _capture(proc, timeout)
    text = output.decode("utf-8", errors="replace")
    if truncated:
        text += "\ntruncated"
    if timed_out:
        text += "\ntimeout"
    return code, text


def main() -> None:
    try:
        _confine_and_exec()
    except Exception as exc:
        print(exc, file=sys.stderr)
        raise SystemExit(1) from None


def _confine_and_exec() -> None:
    root = os.environ["MINION_ROOT"]
    protected = _protected_paths()
    command = os.environ["MINION_COMMAND"]
    _private_tmp(root)
    for path in protected:
        _mount_readonly(path)
    _landlock(root)
    os.chdir(root)
    os.environ["TMPDIR"] = "/tmp"
    os.execvpe("bash", ["bash", "-c", command], os.environ)


def _private_tmp(root: str) -> None:
    root_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        before = os.fstat(root_fd)
        subprocess.check_call(["mount", "-t", "tmpfs", "tmpfs", "/tmp"])
        if _same_inode(root, before):
            return
        os.makedirs(os.path.dirname(root.rstrip("/")), exist_ok=True)
        if not os.path.isdir(root):
            os.mkdir(root)
        source = f"/proc/{os.getpid()}/fd/{root_fd}"
        subprocess.check_call(["mount", "--no-canonicalize", "--bind", source, root])
        if not _same_inode(root, before):
            raise BoundaryError(f"{root} is not the workspace after mounting private tmp")
    finally:
        os.close(root_fd)


def _same_inode(path: str, before: os.stat_result) -> bool:
    try:
        now = os.stat(path)
    except OSError:
        return False
    return (now.st_dev, now.st_ino) == (before.st_dev, before.st_ino)


def _mount_readonly(path: str) -> None:
    subprocess.check_call(["mount", "--bind", path, path])
    subprocess.check_call(["mount", "-o", "remount,bind,ro", path])
    if not _mounted_readonly(path):
        raise BoundaryError(f"{path} is not read-only")


def _mounted_readonly(path: str) -> bool:
    target = os.path.realpath(path)
    last = False
    found = False
    with open("/proc/self/mountinfo", encoding="utf-8") as handle:
        for line in handle:
            parts = line.split()
            if len(parts) < 6:
                continue
            mount_point = os.path.realpath(_unescape(parts[4]))
            if mount_point != target:
                continue
            found = True
            options = parts[5].split(",")
            last = "ro" in options
    return found and last


def _unescape(value: str) -> str:
    return _ESCAPE.sub(lambda match: chr(int(match.group(1), 8)), value)


def _landlock(root: str) -> None:
    abi = _syscall(_CREATE, 0, 0, _VERSION)
    handled = (1 << 13) - 1
    if abi >= 2:
        handled |= 1 << 13
    if abi >= 3:
        handled |= 1 << 14
    attr = _RulesetAttr(handled)
    fd = _syscall(_CREATE, ctypes.byref(attr), ctypes.sizeof(attr), 0)
    read_exec = (1 << 0) | (1 << 2) | (1 << 3)
    _add_rule(fd, "/", read_exec)
    _add_rule(fd, root, handled)
    _add_rule(fd, "/tmp", handled)
    _syscall(_RESTRICT, fd, 0)
    os.close(fd)


def _add_rule(ruleset: int, path: str, access: int) -> None:
    flags = os.O_PATH | os.O_CLOEXEC
    if os.path.isdir(path):
        flags |= os.O_DIRECTORY
    parent = os.open(path, flags)
    try:
        attr = _PathBeneath(access, parent)
        _syscall(_ADD, ruleset, _RULE_PATH, ctypes.byref(attr), 0)
    finally:
        os.close(parent)


def _syscall(number: int, *args: object) -> int:
    libc = ctypes.CDLL(None, use_errno=True)
    rest = list(args) + [0] * (6 - len(args))
    result = libc.syscall(number, *rest)
    if result < 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    return result


class _RulesetAttr(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64)]


class _PathBeneath(ctypes.Structure):
    _layout_ = "ms"
    _pack_ = 1
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]


def _child_env(boundary: Boundary, command: str, input: str | None = None) -> dict[str, str]:
    kept = ("PATH", "HOME", "LANG", "LC_ALL", "TERM", "USER", "LOGNAME")
    env = {key: os.environ[key] for key in kept if key in os.environ}
    if "PATH" not in env:
        env["PATH"] = "/usr/bin:/bin"
    env["MINION_ROOT"] = str(boundary.root)
    env["MINION_PROTECTED"] = json.dumps([str(path) for path in boundary.protected])
    env["MINION_COMMAND"] = command
    if input is not None:
        env["MINION_INPUT"] = input
    return env


def _protected_paths() -> list[str]:
    parsed = json.loads(os.environ.get("MINION_PROTECTED", "[]"))
    if not isinstance(parsed, list) or not all(isinstance(item, str) for item in parsed):
        raise BoundaryError("protected paths are invalid")
    return parsed


def _launch_cwd(root: str) -> str:
    candidate = os.path.realpath(os.path.dirname(sys.executable))
    root_real = os.path.realpath(root)
    if candidate == root_real or candidate.startswith(root_real + os.sep):
        return "/"
    return candidate


def _capture(proc: subprocess.Popen[bytes], timeout: float) -> tuple[int, bytes, bool, bool]:
    pipes = [pipe for pipe in (proc.stdout, proc.stderr) if pipe is not None]
    for pipe in pipes:
        os.set_blocking(pipe.fileno(), False)
    kept = bytearray()
    truncated = False
    timed_out = False
    deadline = time.monotonic() + timeout
    while pipes:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            if timed_out:
                break
            _kill_group(proc.pid)
            timed_out = True
            deadline = time.monotonic() + 2
            continue
        readable, _, _ = select.select(pipes, [], [], remaining)
        if not readable:
            continue
        for pipe in readable:
            try:
                data = os.read(pipe.fileno(), 65536)
            except BlockingIOError:
                continue
            if data == b"":
                pipes.remove(pipe)
                continue
            room = _OUTPUT_CAP - len(kept)
            if room > 0:
                kept.extend(data[:room])
            if len(data) > max(room, 0):
                truncated = True
    try:
        code, timed_out = _wait_for_exit(proc, deadline, timed_out)
    finally:
        for pipe in (proc.stdout, proc.stderr):
            if pipe is not None:
                pipe.close()
    if timed_out:
        code = 124
    return code if code is not None else 1, bytes(kept), truncated, timed_out


def _wait_for_exit(proc: subprocess.Popen[bytes], deadline: float, timed_out: bool) -> tuple[int, bool]:
    if not timed_out:
        remaining = deadline - time.monotonic()
        if remaining > 0:
            try:
                code = proc.wait(timeout=remaining)
                return (code if code is not None else 1), False
            except subprocess.TimeoutExpired:
                pass
        _kill_group(proc.pid)
        timed_out = True
    return _reap(proc), True


def _reap(proc: subprocess.Popen[bytes]) -> int:
    try:
        code = proc.wait(timeout=2)
    except subprocess.TimeoutExpired:
        _kill_group(proc.pid)
        try:
            code = proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            return 1
    return code if code is not None else 1


def _kill_group(pid: int) -> None:
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


if __name__ == "__main__":
    main()
