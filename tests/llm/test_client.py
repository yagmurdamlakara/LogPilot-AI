"""Unit tests for Ollama response metadata and transport error classification."""
import io
import json
import urllib.error

import pytest

from src.llm.client import (
    EXPLANATION_JSON_SCHEMA,
    OllamaClient,
    OllamaConnectionError,
    OllamaHTTPError,
    OllamaProtocolError,
    OllamaTimeoutError,
)


class FakeHTTPResponse:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self, size=-1):
        return self.payload if size < 0 else self.payload[:size]


def envelope(**updates):
    payload = {
        "model": "qwen3:4b",
        "done_reason": "stop",
        "prompt_eval_count": 321,
        "eval_count": 77,
        "total_duration": 5_000_000_000,
        "load_duration": 1_000_000_000,
        "prompt_eval_duration": 2_000_000_000,
        "eval_duration": 2_000_000_000,
        "message": {"role": "assistant", "content": '{"summary":"ok"}'},
    }
    payload.update(updates)
    return payload


def test_valid_ollama_envelope_returns_content_and_generation_metadata(monkeypatch):
    captured = {}

    def fake_urlopen(request, timeout):
        captured["request"] = request
        captured["timeout"] = timeout
        return FakeHTTPResponse(json.dumps(envelope()).encode("utf-8"))

    monkeypatch.setattr("src.llm.client._open_local", fake_urlopen)
    client = OllamaClient(timeout=19)
    response = client.generate_json_with_metadata(
        system_prompt="system",
        user_prompt="user",
        attempt_id="attempt-123",
        block_id="blk_123",
    )

    body = json.loads(captured["request"].data)
    assert response.content == '{"summary":"ok"}'
    assert response.attempt_id == "attempt-123"
    assert response.block_id == "blk_123"
    assert response.model == "qwen3:4b"
    assert response.done_reason == "stop"
    assert response.prompt_eval_count == 321
    assert response.eval_count == 77
    assert response.total_duration_ns == 5_000_000_000
    assert response.generation_duration_seconds == 2.0
    assert response.request_duration_seconds >= 0
    assert captured["timeout"] == 19
    assert body["stream"] is False
    assert body["format"] == EXPLANATION_JSON_SCHEMA
    assert body["options"] == {"temperature": 0.1, "num_predict": 512, "num_ctx": 4096}


def test_done_reason_length_is_preserved(monkeypatch):
    monkeypatch.setattr(
        "src.llm.client._open_local",
        lambda *_args, **_kwargs: FakeHTTPResponse(
            json.dumps(envelope(done_reason="length")).encode("utf-8")
        ),
    )
    response = OllamaClient().generate_json_with_metadata(
        system_prompt="s", user_prompt="u", attempt_id="attempt-length", block_id="blk-length"
    )
    assert response.done_reason == "length"


def test_untrusted_response_model_and_done_reason_are_bounded_in_diagnostics(monkeypatch):
    secret = "PRIVATE PROMPT OR LOG CONTENT"
    monkeypatch.setattr(
        "src.llm.client._open_local",
        lambda *_args, **_kwargs: FakeHTTPResponse(
            json.dumps(envelope(model=secret, done_reason=secret)).encode("utf-8")
        ),
    )
    response = OllamaClient(model="qwen3:4b").generate_json_with_metadata(
        system_prompt="s", user_prompt="u"
    )
    record = response.to_diagnostic_record()
    assert response.model == "qwen3:4b"
    assert response.done_reason == "unknown"
    assert record["model"] == "qwen3:4b"
    assert record["done_reason"] == "unknown"
    assert secret not in repr(record)


def test_model_metadata_grammar_and_done_reason_allowlist():
    client = OllamaClient()
    assert client._response_metadata({"model": "hf.co/org/model:tag", "done_reason": "stop"})[
        "model"
    ] == "hf.co/org/model:tag"
    assert client._response_metadata({"model": "bad model\nsecret", "done_reason": "secret"})[
        "model"
    ] == "qwen3:4b"
    assert client._response_metadata({"model": "C:/private/model", "done_reason": None})[
        "model"
    ] == "qwen3:4b"
    assert client._response_metadata({"model": "qwen3:4b", "done_reason": "secret"})[
        "done_reason"
    ] == "unknown"


def test_num_predict_can_be_overridden_per_client_without_changing_default(monkeypatch):
    bodies = []

    def fake_urlopen(request, timeout):
        bodies.append(json.loads(request.data))
        return FakeHTTPResponse(json.dumps(envelope()).encode("utf-8"))

    monkeypatch.setattr("src.llm.client._open_local", fake_urlopen)
    default_client = OllamaClient()
    experiment_client = OllamaClient(num_predict=1024)
    default_client.generate_json_with_metadata(system_prompt="s", user_prompt="u")
    experiment_client.generate_json_with_metadata(system_prompt="s", user_prompt="u")
    assert bodies[0]["options"] == {"temperature": 0.1, "num_predict": 512, "num_ctx": 4096}
    assert bodies[1]["options"] == {"temperature": 0.1, "num_predict": 1024, "num_ctx": 4096}
    assert default_client.num_predict == 512


@pytest.mark.parametrize("value", [0, -1, True, 1.5, "1024"])
def test_num_predict_override_requires_positive_plain_integer(value):
    with pytest.raises(ValueError, match="positive integer"):
        OllamaClient(num_predict=value)


def test_legacy_generate_json_still_returns_only_content(monkeypatch):
    monkeypatch.setattr(
        "src.llm.client._open_local",
        lambda *_args, **_kwargs: FakeHTTPResponse(json.dumps(envelope()).encode("utf-8")),
    )
    content = OllamaClient().generate_json(system_prompt="s", user_prompt="u")
    assert content == '{"summary":"ok"}'
    assert isinstance(content, str)


def test_http_timeout_and_connection_failures_are_distinct(monkeypatch):
    class TrackingBody(io.BytesIO):
        read_calls = 0

        def read(self, *args, **kwargs):
            self.read_calls += 1
            return super().read(*args, **kwargs)

    body = TrackingBody(b"server echoed private prompt and raw log evidence")
    def raise_http(*_args, **_kwargs):
        raise urllib.error.HTTPError(
            "http://localhost/api/chat", 503, "unavailable", {},
            body,
        )

    monkeypatch.setattr("src.llm.client._open_local", raise_http)
    with pytest.raises(OllamaHTTPError) as http_error:
        OllamaClient().generate_json_with_metadata(system_prompt="s", user_prompt="u")
    assert http_error.value.error_kind == "http"
    assert http_error.value.http_status == 503
    assert "503" in str(http_error.value)
    assert "private prompt" not in str(http_error.value)
    assert "raw log evidence" not in str(http_error.value)
    assert http_error.value.original_error is None
    assert body.read_calls == 0
    assert body.closed
    http_diagnostic = http_error.value.to_diagnostic_record()
    assert http_diagnostic["http_status"] == 503
    assert http_diagnostic["error_kind"] == "http"
    assert "raw_response" not in http_diagnostic
    assert "original_error" not in http_diagnostic
    assert http_error.value.__cause__ is None
    assert http_error.value.__context__ is None

    monkeypatch.setattr(
        "src.llm.client._open_local",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(TimeoutError("slow response")),
    )
    with pytest.raises(OllamaTimeoutError) as timeout_error:
        OllamaClient().generate_json_with_metadata(system_prompt="s", user_prompt="u")
    assert timeout_error.value.error_kind == "timeout"
    assert timeout_error.value.original_error is None
    assert "slow response" not in str(timeout_error.value)

    monkeypatch.setattr(
        "src.llm.client._open_local",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            urllib.error.URLError(ConnectionRefusedError("connection refused"))
        ),
    )
    with pytest.raises(OllamaConnectionError) as connection_error:
        OllamaClient().generate_json_with_metadata(system_prompt="s", user_prompt="u")
    assert connection_error.value.error_kind == "connection"
    assert connection_error.value.original_error is None
    assert "connection refused" not in str(connection_error.value)
    assert connection_error.value.attempt_id


def test_invalid_outer_json_envelope_retains_parse_location(monkeypatch):
    monkeypatch.setattr(
        "src.llm.client._open_local",
        lambda *_args, **_kwargs: FakeHTTPResponse(b'{"message":{"content":"PRIVATE RESPONSE"}}\ntrailing'),
    )
    with pytest.raises(OllamaProtocolError) as error:
        OllamaClient().generate_json_with_metadata(system_prompt="s", user_prompt="u")
    assert error.value.error_kind == "protocol"
    assert error.value.json_error_type == "JSONDecodeError"
    assert error.value.json_error_line == 2
    assert error.value.json_error_column is not None
    assert error.value.json_error_position is not None
    assert error.value.__cause__ is None and error.value.__context__ is None
    assert "PRIVATE RESPONSE" not in str(error.value)
    diagnostic = error.value.to_diagnostic_record()
    assert "raw_response" not in diagnostic and "original_error" not in diagnostic
    tb = error.value.__traceback__
    while tb is not None:
        if tb.tb_frame.f_code.co_name != "test_invalid_outer_json_envelope_retains_parse_location":
            assert "envelope_bytes" not in tb.tb_frame.f_locals
            assert "PRIVATE RESPONSE" not in repr(tb.tb_frame.f_locals)
        tb = tb.tb_next


def test_large_http_error_body_is_never_read(monkeypatch):
    class TrackingBody(io.BytesIO):
        read_calls = 0

        def read(self, *args, **kwargs):
            self.read_calls += 1
            return super().read(*args, **kwargs)

    body = TrackingBody(b"x" * (8 * 1024 * 1024))
    monkeypatch.setattr(
        "src.llm.client._open_local",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            urllib.error.HTTPError("http://localhost/api/chat", 500, "error", {}, body)
        ),
    )
    with pytest.raises(OllamaHTTPError):
        OllamaClient().generate_json_with_metadata(system_prompt="s", user_prompt="u")
    assert body.read_calls == 0
    assert body.closed


def test_oversized_ollama_response_is_rejected_without_retaining_body(monkeypatch):
    from src.llm.client import MAX_OLLAMA_RESPONSE_BYTES

    private_marker = b"PRIVATE_RESPONSE_MARKER"
    oversized = private_marker + (b"x" * MAX_OLLAMA_RESPONSE_BYTES)
    response = FakeHTTPResponse(oversized)
    monkeypatch.setattr("src.llm.client._open_local", lambda *_args, **_kwargs: response)

    with pytest.raises(OllamaProtocolError, match="size limit") as error:
        OllamaClient().generate_json_with_metadata(
            system_prompt="s", user_prompt="u", attempt_id="bounded-response"
        )

    assert response.payload.startswith(private_marker)
    assert error.value.attempt_id == "bounded-response"
    assert error.value.raw_response is None
    assert private_marker.decode() not in str(error.value)
    diagnostic = error.value.to_diagnostic_record()
    assert diagnostic["error_kind"] == "protocol"
    assert "raw_response" not in diagnostic


# --- prompts stay on this machine -------------------------------------------

def test_request_ignores_proxy_settings(monkeypatch):
    import http.server
    import threading

    received = []

    class Proxy(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            received.append(self.path)
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *_args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Proxy)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        for name in ("no_proxy", "NO_PROXY"):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv("HTTP_PROXY", f"http://127.0.0.1:{server.server_port}")
        # Port 9 (discard): no Ollama is contacted whatever the outcome.
        client = OllamaClient(base_url="http://localhost:9", timeout=10)
        with pytest.raises((OllamaConnectionError, OllamaTimeoutError)) as error:
            client.generate_json(system_prompt="s", user_prompt="SYNTHETIC-EVIDENCE")
    finally:
        server.shutdown()
        server.server_close()
    assert error.value.error_kind in {"connection", "timeout"}
    assert received == []


@pytest.mark.parametrize("base_url", [
    "http://ollama.example:11434", "http://10.0.0.5:11434", "http://localhost.example:11434",
    "http://user:secret@localhost:11434", "file:///C:/synthetic", "localhost:11434",
])
def test_client_rejects_a_base_url_off_this_machine(base_url):
    with pytest.raises(ValueError, match="base_url"):
        OllamaClient(base_url=base_url)


@pytest.mark.parametrize("base_url", ["http://localhost:11434/", "http://127.0.0.1:11434", "http://[::1]:11434"])
def test_client_accepts_loopback_base_urls(base_url):
    assert OllamaClient(base_url=base_url).base_url == base_url.rstrip("/")


def test_client_does_not_follow_redirects():
    from src.llm import client as client_module

    handler = client_module._NoRedirect()
    assert handler.redirect_request(None, None, 302, "Found", {}, "http://elsewhere.example/") is None
