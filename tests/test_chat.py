from __future__ import annotations

import json
import os
import socket
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Mapping

from minion.boundary import Boundary
from minion.chat import ChatModel, Frontier, LlamaCpp
from minion.history import History, ModelFailure, RecordedRun, Usage
from minion.loop import Edit, Exec, HistoryRead, Message, ModelError, ModelTurn, Read, RunResult, Source, run


class _Queue:
    def __init__(self, responses: list[tuple[int, bytes]]) -> None:
        self._responses = list(responses)
        self.seen: list[tuple[str, Mapping[str, str], bytes, float]] = []

    def post(self, url: str, headers: Mapping[str, str], body: bytes, timeout: float) -> tuple[int, bytes]:
        self.seen.append((url, dict(headers), body, timeout))
        return self._responses.pop(0)


class _Raise:
    def post(self, url: str, headers: Mapping[str, str], body: bytes, timeout: float) -> tuple[int, bytes]:
        raise OSError("raw-body-marker")


class _Unused:
    def post(self, url: str, headers: Mapping[str, str], body: bytes, timeout: float) -> tuple[int, bytes]:
        raise AssertionError(url)


class _HeaderLeak:
    def post(self, url: str, headers: Mapping[str, str], body: bytes, timeout: float) -> tuple[int, bytes]:
        raise ValueError("Invalid header value b'Bearer dummy-value\\n'")


class ChatTests(unittest.TestCase):
    def test_llama_sends_the_model_and_replays_tool_results(self) -> None:
        first = _response(
            None,
            [{"name": "read", "arguments": json.dumps({"path": "a.txt"})}],
        )
        second = _response("done", None)
        transport = _Queue([(200, first), (200, second)])
        previous = os.environ.get("MINION_API_KEY")
        os.environ["MINION_API_KEY"] = "env-secret"
        try:
            model = ChatModel(LlamaCpp("http://127.0.0.1:8080", "llama-model"), transport)
            opening = model.complete((Message("system", "sys"), Message("user", "task")))
            replayed = model.complete(
                (
                    Message("system", "sys"),
                    Message("user", "task"),
                    Message("assistant", "note", (Read("a.txt"),)),
                    Message("tool", "ok read\nalpha"),
                    Message("assistant", "", (Edit("a.txt", "one", "two"),)),
                    Message("tool", "ok edit\nreplaced 1"),
                )
            )
        finally:
            if previous is None:
                os.environ.pop("MINION_API_KEY", None)
            else:
                os.environ["MINION_API_KEY"] = previous
        self.assertEqual(opening, ModelTurn("", (Read("a.txt"),)))
        self.assertEqual(replayed, ModelTurn("done", ()))
        self.assertEqual(len(transport.seen), 2)
        for url, headers, body, timeout in transport.seen:
            payload = json.loads(body)
            self.assertEqual(url, "http://127.0.0.1:8080/v1/chat/completions")
            self.assertEqual(timeout, 120)
            self.assertEqual(payload["model"], "llama-model")
            self.assertEqual(payload["tool_choice"], "auto")
            self.assertNotIn("temperature", payload)
            self.assertNotIn("stream", payload)
            self.assertNotIn("max_tokens", payload)
            self.assertNotIn("max_completion_tokens", payload)
            self.assertEqual(headers["Content-Type"], "application/json")
            self.assertEqual(headers["Accept"], "application/json")
            self.assertFalse(any(key.lower() == "authorization" for key in headers))
            self.assertNotIn("env-secret", body.decode())
            _assert_tools(self, payload)
        sent = json.loads(transport.seen[1][2])
        self.assertEqual([item["role"] for item in sent["messages"]], ["system", "user", "assistant", "tool", "assistant", "tool"])
        note, read_result, blank, edit_result = sent["messages"][2:]
        self.assertEqual(note["content"], "note")
        self.assertEqual(read_result["content"], "ok read\nalpha")
        self.assertIsNone(blank["content"])
        self.assertEqual(edit_result["content"], "ok edit\nreplaced 1")
        self.assertEqual(read_result["tool_call_id"], note["tool_calls"][0]["id"])
        self.assertEqual(edit_result["tool_call_id"], blank["tool_calls"][0]["id"])
        self.assertNotEqual(read_result["tool_call_id"], edit_result["tool_call_id"])
        self.assertEqual(note["tool_calls"][0]["function"]["name"], "read")
        self.assertEqual(json.loads(note["tool_calls"][0]["function"]["arguments"]), {"path": "a.txt"})
        self.assertEqual(blank["tool_calls"][0]["function"]["name"], "edit")
        self.assertEqual(
            json.loads(blank["tool_calls"][0]["function"]["arguments"]),
            {"path": "a.txt", "old": "one", "new": "two"},
        )

    def test_frontier_sends_the_constructor_key_and_model(self) -> None:
        transport = _Queue([(200, _response("ok", None))])
        previous = os.environ.get("MINION_API_KEY")
        os.environ["MINION_API_KEY"] = "env-secret"
        try:
            model = ChatModel(
                Frontier("https://api.openai.com/", "frontier-model", "sk-constructor"),
                transport,
            )
            turn = model.complete((Message("user", "task"),))
        finally:
            if previous is None:
                os.environ.pop("MINION_API_KEY", None)
            else:
                os.environ["MINION_API_KEY"] = previous
        self.assertEqual(turn, ModelTurn("ok", ()))
        url, headers, body, timeout = transport.seen[0]
        payload = json.loads(body)
        self.assertEqual(url, "https://api.openai.com/v1/chat/completions")
        self.assertEqual(timeout, 120)
        self.assertEqual(payload["model"], "frontier-model")
        self.assertEqual(headers["Authorization"], "Bearer sk-constructor")
        self.assertNotIn("env-secret", body.decode())
        self.assertNotIn("sk-constructor", body.decode())
        self.assertNotIn("sk-constructor", url)
        _assert_tools(self, payload)

    def test_response_maps_calls_and_ignores_later_choices(self) -> None:
        calls = [
            {"name": "read", "arguments": json.dumps({"path": "a.py"})},
            {"name": "edit", "arguments": {"path": "a.py", "old": "1", "new": "2"}},
            {"name": "exec", "arguments": json.dumps({"command": "echo hi"})},
        ]
        payload = {
            "choices": [
                {"message": {"content": "{\"tool\": \"edit\"}", "tool_calls": [_function(item) for item in calls]}},
                {
                    "message": {
                        "content": "second",
                        "tool_calls": [_function({"name": "exec", "arguments": {"command": "rm"}})],
                    }
                },
            ]
        }
        empty = {"choices": [{"message": {"content": "used"}}, {"message": {"content": None, "tool_calls": [_function({"name": "exec", "arguments": {"command": "rm"}})]}}]}
        blank = {"choices": [{"message": {}}, {"message": {"content": "ignored"}}]}
        transport = _Queue([(200, json.dumps(payload).encode()), (200, json.dumps(empty).encode()), (200, json.dumps(blank).encode())])
        model = ChatModel(LlamaCpp("http://127.0.0.1:9", "m"), transport)
        turn = model.complete((Message("user", "task"),))
        self.assertEqual(
            turn,
            ModelTurn(
                "{\"tool\": \"edit\"}",
                (Read("a.py"), Edit("a.py", "1", "2"), Exec("echo hi")),
            ),
        )
        self.assertEqual(model.complete((Message("user", "task"),)), ModelTurn("used", ()))
        with self.assertRaisesRegex(ModelError, "empty model response"):
            model.complete((Message("user", "task"),))

    def test_source_and_history_round_trip(self) -> None:
        calls = [
            {"name": "source", "arguments": json.dumps({"path": "loop.py"})},
            {"name": "history", "arguments": json.dumps({"run_id": "abc"})},
            {"name": "history", "arguments": "{}"},
        ]
        transport = _Queue([(200, _response(None, calls)), (200, _response("done", None))])
        model = ChatModel(LlamaCpp("http://127.0.0.1:9", "m"), transport)
        opening = model.complete((Message("user", "task"),))
        self.assertEqual(opening, ModelTurn("", (Source("loop.py"), HistoryRead("abc"), HistoryRead(""))))
        model.complete(
            (
                Message("user", "task"),
                Message("assistant", opening.text, opening.calls),
                Message("tool", "ok source\nfile\n"),
                Message("tool", "ok history\n{}"),
                Message("tool", "ok history\n{}"),
            )
        )
        sent = json.loads(transport.seen[1][2])
        _assert_tools(self, sent)
        replayed = sent["messages"][1]["tool_calls"]
        self.assertEqual(replayed[0]["function"]["name"], "source")
        self.assertEqual(json.loads(replayed[0]["function"]["arguments"]), {"path": "loop.py"})
        self.assertEqual(replayed[1]["function"]["name"], "history")
        self.assertEqual(
            json.loads(replayed[1]["function"]["arguments"]),
            {"run_id": "abc", "limit": 10, "offset": 0},
        )
        self.assertEqual(replayed[2]["function"]["name"], "history")
        self.assertEqual(
            json.loads(replayed[2]["function"]["arguments"]),
            {"run_id": "", "limit": 10, "offset": 0},
        )

    def test_boolean_history_limit_is_invalid(self) -> None:
        body = _response(None, [{"name": "history", "arguments": json.dumps({"limit": True})}])
        model = ChatModel(LlamaCpp("http://127.0.0.1:9", "m"), _Queue([(200, body)]))
        with self.assertRaises(ModelError) as caught:
            model.complete((Message("user", "task"),))
        self.assertEqual(str(caught.exception), "invalid tool call")

    def test_non_string_history_run_id_is_invalid(self) -> None:
        body = _response(None, [{"name": "history", "arguments": json.dumps({"run_id": 1})}])
        model = ChatModel(LlamaCpp("http://127.0.0.1:9", "m"), _Queue([(200, body)]))
        with self.assertRaises(ModelError) as caught:
            model.complete((Message("user", "task"),))
        self.assertEqual(str(caught.exception), "invalid tool call")

    def test_unknown_replay_call_is_not_posted(self) -> None:
        model = ChatModel(LlamaCpp("http://127.0.0.1:9", "m"), _Unused())
        with self.assertRaises(TypeError):
            model.complete((Message("assistant", "x", (object(),)),))

    def test_rejected_responses_leave_the_file_unchanged(self) -> None:
        marker = "raw-body-marker"
        edit = _function({"name": "edit", "arguments": {"path": "a.txt", "old": "keep", "new": "changed"}})
        cases: list[tuple[object, tuple[int, bytes] | None]] = [
            (
                "http",
                (
                    500,
                    json.dumps(
                        {"marker": marker, "choices": [{"message": {"content": None, "tool_calls": [edit]}}]}
                    ).encode(),
                ),
            ),
            ("body", (200, marker.encode())),
            (
                "tool",
                (
                    200,
                    json.dumps(
                        {
                            "marker": marker,
                            "choices": [
                                {
                                    "message": {
                                        "content": None,
                                        "tool_calls": [edit, _function({"name": "write", "arguments": {"path": "a.txt"}})],
                                    }
                                }
                            ],
                        }
                    ).encode(),
                ),
            ),
            (
                "field",
                (
                    200,
                    json.dumps(
                        {
                            "marker": marker,
                            "choices": [{"message": {"tool_calls": [_function({"name": "read", "arguments": "{}"})]}}],
                        }
                    ).encode(),
                ),
            ),
            (
                "type",
                (
                    200,
                    json.dumps(
                        {
                            "marker": marker,
                            "choices": [
                                {"message": {"tool_calls": [_function({"name": "exec", "arguments": {"command": 1}})]}}
                            ],
                        }
                    ).encode(),
                ),
            ),
            ("transport", None),
        ]
        for name, response in cases:
            with self.subTest(name=name):
                with tempfile.TemporaryDirectory() as raw:
                    root = Path(raw)
                    target = root / "a.txt"
                    target.write_text("keep")
                    transport: _Queue | _Raise
                    if response is None:
                        transport = _Raise()
                    else:
                        transport = _Queue([response, response])
                    model = ChatModel(Frontier("http://127.0.0.1:9", "m", "sk-test-key"), transport)
                    with self.assertRaises(ModelError) as caught:
                        model.complete((Message("user", "task"),))
                    self.assertNotIn("sk-test-key", str(caught.exception))
                    self.assertNotIn(marker, str(caught.exception))
                    result = run(model, Boundary.create(root), "edit it")
                    self.assertEqual(result.status, "incomplete")
                    self.assertNotIn("sk-test-key", result.final)
                    self.assertNotIn(marker, result.final)
                    self.assertEqual(target.read_text(), "keep")

    def test_cut_off_and_refused_turns_leave_the_file_unchanged(self) -> None:
        cases = {
            "length": {"finish_reason": "length", "message": {"content": "half"}},
            "filter": {"finish_reason": "content_filter", "message": {"content": None}},
            "refusal": {"message": {"content": None, "refusal": "no"}},
        }
        for name, choice in cases.items():
            with self.subTest(name=name):
                with tempfile.TemporaryDirectory() as raw:
                    root = Path(raw)
                    target = root / "a.txt"
                    target.write_text("keep")
                    body = json.dumps({"choices": [choice]}).encode()
                    transport = _Queue([(200, body), (200, body)])
                    model = ChatModel(Frontier("http://127.0.0.1:9", "m", "sk-test-key"), transport)
                    with self.assertRaises(ModelError) as caught:
                        model.complete((Message("user", "task"),))
                    self.assertNotIn("sk-test-key", str(caught.exception))
                    self.assertNotIn("half", str(caught.exception))
                    result = run(model, Boundary.create(root), "edit it")
                    self.assertEqual(result.status, "incomplete")
                    self.assertNotIn("sk-test-key", result.final)
                    self.assertEqual(target.read_text(), "keep")

    def test_stop_with_a_null_refusal_is_a_finished_turn(self) -> None:
        payload = {
            "choices": [
                {"finish_reason": "stop", "message": {"content": "done", "refusal": None}},
            ]
        }
        transport = _Queue([(200, json.dumps(payload).encode())])
        model = ChatModel(LlamaCpp("http://127.0.0.1:9", "m"), transport)
        self.assertEqual(model.complete((Message("user", "task"),)), ModelTurn("done", ()))

    def test_transport_value_error_hides_the_key(self) -> None:
        model = ChatModel(Frontier("http://127.0.0.1:9", "m", "dummy-value"), _HeaderLeak())
        with self.assertRaises(ModelError) as caught:
            model.complete((Message("user", "task"),))
        self.assertNotIn("dummy-value", str(caught.exception))

    def test_short_http_body_is_incomplete_and_hides_the_key(self) -> None:
        key = "dummy-value"
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            target = root / "a.txt"
            target.write_text("keep")
            with _short_body_server() as url:
                model = ChatModel(Frontier(url, "m", key))
                result = run(model, Boundary.create(root), "task")
            self.assertEqual(result.status, "incomplete")
            self.assertNotIn(key, result.final)
            self.assertNotIn("IncompleteRead", result.final)
            self.assertEqual(target.read_text(), "keep")

    def test_newline_in_the_api_key_is_rejected_without_echoing_it(self) -> None:
        with self.assertRaises(ValueError) as caught:
            Frontier("http://127.0.0.1:9", "m", "dummy-value\n")
        self.assertNotIn("dummy-value", str(caught.exception))

    def test_response_usage_is_recorded(self) -> None:
        payload = {
            "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 99},
            "choices": [{"message": {"content": "done"}}],
        }
        result, recorded = _record_usage(payload)
        self.assertEqual(result.status, "finished")
        self.assertEqual(result.final, "done")
        self.assertEqual(recorded.prompt_tokens, 3)
        self.assertEqual(recorded.completion_tokens, 4)
        self.assertIsNone(recorded.cached_tokens)
        self.assertNotEqual(recorded.prompt_tokens, 99)
        self.assertEqual(recorded.steps[0].usage, Usage(3, 4, None))

    def test_absent_or_bad_usage_still_finishes_with_null_tokens(self) -> None:
        cases: dict[str, dict[str, object]] = {
            "absent": {},
            "null": {"usage": None},
            "string": {"usage": "3"},
            "list": {"usage": []},
            "bool": {"usage": {"prompt_tokens": True, "completion_tokens": 4}},
            "both bool": {"usage": {"prompt_tokens": False, "completion_tokens": True}},
            "float": {"usage": {"prompt_tokens": 1.5, "completion_tokens": 4}},
            "text": {"usage": {"prompt_tokens": "3", "completion_tokens": 4}},
            "negative": {"usage": {"prompt_tokens": -1, "completion_tokens": 4}},
            "missing prompt": {"usage": {"completion_tokens": 4}},
            "missing completion": {"usage": {"prompt_tokens": 3}},
        }
        for name, extra in cases.items():
            with self.subTest(name=name):
                payload = {"choices": [{"message": {"content": "done"}}]}
                payload.update(extra)
                result, recorded = _record_usage(payload)
                self.assertEqual(result.status, "finished")
                self.assertEqual(result.final, "done")
                self.assertIsNone(recorded.prompt_tokens)
                self.assertIsNone(recorded.completion_tokens)
                self.assertIsNone(recorded.cached_tokens)
                self.assertIsNone(recorded.steps[0].usage)

    def test_cache_metadata_present_absent_and_malformed(self) -> None:
        base = {"prompt_tokens": 10, "completion_tokens": 2}
        present, recorded = _record_usage(
            {
                "usage": {**base, "prompt_tokens_details": {"cached_tokens": 4}},
                "choices": [{"message": {"content": "done"}}],
            }
        )
        self.assertEqual(present.status, "finished")
        self.assertEqual(recorded.prompt_tokens, 10)
        self.assertEqual(recorded.cached_tokens, 4)
        self.assertEqual(recorded.steps[0].usage, Usage(10, 2, 4))
        zero, recorded = _record_usage(
            {
                "usage": {**base, "prompt_tokens_details": {"cached_tokens": 0, "audio_tokens": 1}},
                "choices": [{"message": {"content": "done"}}],
            }
        )
        self.assertEqual(zero.status, "finished")
        self.assertEqual(recorded.cached_tokens, 0)
        self.assertEqual(recorded.steps[0].usage, Usage(10, 2, 0))
        malformed: dict[str, object] = {
            "no details": base,
            "null details": {**base, "prompt_tokens_details": None},
            "list details": {**base, "prompt_tokens_details": []},
            "text details": {**base, "prompt_tokens_details": "4"},
            "missing cached": {**base, "prompt_tokens_details": {"audio_tokens": 1}},
            "null cached": {**base, "prompt_tokens_details": {"cached_tokens": None}},
            "bool cached": {**base, "prompt_tokens_details": {"cached_tokens": True}},
            "negative cached": {**base, "prompt_tokens_details": {"cached_tokens": -1}},
            "text cached": {**base, "prompt_tokens_details": {"cached_tokens": "4"}},
            "float cached": {**base, "prompt_tokens_details": {"cached_tokens": 1.0}},
        }
        for name, usage in malformed.items():
            with self.subTest(name=name):
                result, recorded = _record_usage(
                    {"usage": usage, "choices": [{"message": {"content": "done"}}]}
                )
                self.assertEqual(result.status, "finished")
                self.assertEqual(recorded.prompt_tokens, 10)
                self.assertEqual(recorded.completion_tokens, 2)
                self.assertIsNone(recorded.cached_tokens)
                self.assertEqual(recorded.steps[0].usage, Usage(10, 2, None))

    def test_terminated_responses_keep_usage_and_skip_tools(self) -> None:
        edit = _function({"name": "edit", "arguments": {"path": "a.txt", "old": "keep", "new": "changed"}})
        usage = {"prompt_tokens": 6, "completion_tokens": 1, "prompt_tokens_details": {"cached_tokens": 0}}
        cases = {
            "length": {"finish_reason": "length", "message": {"content": "half", "tool_calls": [edit]}},
            "filter": {"finish_reason": "content_filter", "message": {"content": None, "tool_calls": [edit]}},
            "refusal": {"message": {"content": None, "refusal": "no", "tool_calls": [edit]}},
            "length without usage": {"finish_reason": "length", "message": {"content": "half", "tool_calls": [edit]}},
        }
        for name, choice in cases.items():
            with self.subTest(name=name):
                payload: dict[str, object] = {"choices": [choice]}
                if name != "length without usage":
                    payload["usage"] = usage
                with tempfile.TemporaryDirectory() as raw:
                    root = Path(raw)
                    target = root / "a.txt"
                    target.write_text("keep")
                    body = json.dumps(payload).encode()
                    model = ChatModel(
                        Frontier("http://127.0.0.1:9", "m", "sk-test-key"),
                        _Queue([(200, body), (200, body)]),
                    )
                    with self.assertRaises(ModelError) as caught:
                        model.complete((Message("user", "task"),))
                    self.assertNotIn("sk-test-key", str(caught.exception))
                    self.assertNotIn("half", str(caught.exception))
                    self.assertNotIn("changed", str(caught.exception))
                    if name == "length without usage":
                        self.assertIsNone(caught.exception.usage)
                    else:
                        self.assertEqual(caught.exception.usage, Usage(6, 1, 0))
                    path = root / "history.sqlite"
                    history = History(path)
                    try:
                        result = run(
                            model,
                            Boundary.create(root),
                            "edit it",
                            history=history,
                            model_name="m",
                            source="frontier",
                        )
                    finally:
                        history.close()
                    self.assertEqual(result.status, "incomplete")
                    self.assertEqual(target.read_text(), "keep")
                    recorded = History(path)
                    try:
                        found = recorded.runs()[0]
                    finally:
                        recorded.close()
                    self.assertEqual(found.status, "incomplete")
                    self.assertEqual(len(found.steps), 1)
                    self.assertIsInstance(found.steps[0], ModelFailure)
                    if name == "length without usage":
                        self.assertIsNone(found.prompt_tokens)
                        self.assertIsNone(found.cached_tokens)
                        assert isinstance(found.steps[0], ModelFailure)
                        self.assertIsNone(found.steps[0].usage)
                    else:
                        self.assertEqual(found.prompt_tokens, 6)
                        self.assertEqual(found.completion_tokens, 1)
                        self.assertEqual(found.cached_tokens, 0)
                        assert isinstance(found.steps[0], ModelFailure)
                        self.assertEqual(found.steps[0].usage, Usage(6, 1, 0))

    def test_empty_endpoint_fields_raise(self) -> None:
        with self.assertRaises(ValueError):
            LlamaCpp("", "m")
        with self.assertRaises(ValueError):
            LlamaCpp("http://127.0.0.1:9", "")
        with self.assertRaises(ValueError):
            Frontier("", "m", "k")
        with self.assertRaises(ValueError):
            Frontier("http://127.0.0.1:9", "", "k")
        with self.assertRaises(ValueError):
            Frontier("http://127.0.0.1:9", "m", "")


class _ShortBody:
    def __init__(self) -> None:
        self._socket = socket.socket()
        self._socket.bind(("127.0.0.1", 0))
        self._socket.listen(1)
        self.port = self._socket.getsockname()[1]
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        try:
            conn, _ = self._socket.accept()
        except OSError:
            return
        try:
            _read_http(conn)
            conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 40\r\nConnection: close\r\n\r\n{")
            conn.shutdown(socket.SHUT_WR)
            while conn.recv(4096):
                pass
        except OSError:
            pass
        finally:
            conn.close()

    def close(self) -> None:
        self._socket.close()
        self._thread.join(timeout=2)


class _short_body_server:
    def __enter__(self) -> str:
        self._server = _ShortBody()
        return f"http://127.0.0.1:{self._server.port}"

    def __exit__(self, *args: object) -> None:
        self._server.close()


def _read_http(conn: socket.socket) -> None:
    data = b""
    while b"\r\n\r\n" not in data:
        chunk = conn.recv(4096)
        if not chunk:
            return
        data += chunk
    head, rest = data.split(b"\r\n\r\n", 1)
    length = 0
    for line in head.split(b"\r\n"):
        if line.lower().startswith(b"content-length:"):
            length = int(line.split(b":", 1)[1].strip())
    while len(rest) < length:
        chunk = conn.recv(4096)
        if not chunk:
            return
        rest += chunk


def _record_usage(payload: dict[str, object]) -> tuple[RunResult, RecordedRun]:
    with tempfile.TemporaryDirectory() as raw:
        root = Path(raw)
        path = root / "history.sqlite"
        transport = _Queue([(200, json.dumps(payload).encode())])
        model = ChatModel(LlamaCpp("http://127.0.0.1:9", "m"), transport)
        history = History(path)
        try:
            result = run(
                model,
                Boundary.create(root),
                "task",
                history=history,
                model_name="m",
                source="llama",
            )
        finally:
            history.close()
        recorded = History(path)
        try:
            found = recorded.runs()
        finally:
            recorded.close()
        return result, found[0]


def _response(content: str | None, calls: list[dict[str, object]] | None) -> bytes:
    message: dict[str, object] = {"content": content}
    if calls is not None:
        message["tool_calls"] = [_function(item) for item in calls]
    return json.dumps({"choices": [{"message": message}]}).encode()


def _function(item: dict[str, object]) -> dict[str, object]:
    return {"type": "function", "function": {"name": item["name"], "arguments": item["arguments"]}}


def _assert_tools(test: unittest.TestCase, payload: dict[str, object]) -> None:
    tools = payload["tools"]
    assert isinstance(tools, list)
    names = [tool["function"]["name"] for tool in tools]
    test.assertEqual(names, ["read", "edit", "exec", "source", "history", "save_tool", "save_skill", "skill"])
    parameters = {tool["function"]["name"]: tool["function"]["parameters"] for tool in tools}
    test.assertEqual(parameters["read"]["required"], ["path"])
    test.assertEqual(parameters["read"]["properties"]["path"]["type"], "string")
    test.assertEqual(parameters["edit"]["required"], ["path", "old", "new"])
    test.assertEqual(parameters["exec"]["required"], ["command"])
    test.assertEqual(parameters["history"]["required"], [])
    test.assertEqual(parameters["history"]["properties"]["limit"]["type"], "integer")
    test.assertEqual(parameters["history"]["properties"]["offset"]["type"], "integer")
    test.assertEqual(parameters["exec"]["properties"]["command"]["type"], "string")
    for field in parameters["edit"]["properties"].values():
        test.assertEqual(field["type"], "string")
    test.assertEqual(parameters["source"]["required"], ["path"])
    test.assertEqual(parameters["source"]["properties"]["path"]["type"], "string")
    test.assertEqual(parameters["history"]["required"], [])
    test.assertEqual(parameters["history"]["properties"]["run_id"]["type"], "string")
