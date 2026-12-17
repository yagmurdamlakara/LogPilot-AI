"""Minimal standard-library client for the local Ollama chat API."""
from __future__ import annotations

import json
import re
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import asdict, dataclass
from typing import Any


_MODEL_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/+-]{0,127}$")
_DONE_REASONS = frozenset({"stop", "length"})
MAX_OLLAMA_RESPONSE_BYTES = 8 * 1024 * 1024
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *_args, **_kwargs):
        return None


# Prompts carry log evidence: never hand them to a proxy from the environment
# or the system settings, and never follow a redirect away from this machine.
_LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect)


def _open_local(request: urllib.request.Request, *, timeout: float):
    return _LOCAL_OPENER.open(request, timeout=timeout)


def _require_loopback_url(base_url: str) -> str:
    parts = urllib.parse.urlsplit(base_url)
    if (
        parts.scheme not in {"http", "https"}
        or parts.hostname not in _LOOPBACK_HOSTS
        or parts.username is not None
        or parts.password is not None
    ):
        raise ValueError("base_url must be an HTTP URL on this machine.")
    return base_url.rstrip("/")


def _safe_model_name(value: Any, fallback: Any = None) -> str | None:
    for candidate in (value, fallback):
        if (
            isinstance(candidate, str)
            and _MODEL_NAME.fullmatch(candidate)
            and not re.match(r"^[A-Za-z]:/", candidate)
        ):
            return candidate
    return "unknown" if value is not None or fallback is not None else None


def _safe_done_reason(value: Any) -> str | None:
    return value if isinstance(value, str) and value in _DONE_REASONS else (
        "unknown" if value is not None else None
    )


class OllamaError(RuntimeError):
    """Base error with request identity and a serializable diagnostic record."""

    error_kind = "ollama_error"

    def __init__(
        self,
        message: str,
        *,
        attempt_id: str | None = None,
        block_id: str | None = None,
        model: str | None = None,
        original_error: str | None = None,
        http_status: int | None = None,
        request_duration_seconds: float | None = None,
        raw_response: str | None = None,
        response_metadata: dict[str, Any] | None = None,
        json_error_type: str | None = None,
        json_error_line: int | None = None,
        json_error_column: int | None = None,
        json_error_position: int | None = None,
    ) -> None:
        super().__init__(message)
        self.attempt_id = attempt_id
        self.block_id = None
        self.model = model
        # Retain the keyword for constructor compatibility, but never attach
        # response bodies or arbitrary underlying exception strings to errors.
        self.original_error = None
        self.http_status = http_status
        self.request_duration_seconds = request_duration_seconds
        self.raw_response = None
        self.response_metadata = response_metadata or {}
        self.json_error_type = json_error_type
        self.json_error_line = json_error_line
        self.json_error_column = json_error_column
        self.json_error_position = json_error_position
        self.diagnostic_record: dict[str, Any] | None = None

    def to_diagnostic_record(self) -> dict[str, Any]:
        safe_metadata = {
            key: (
                _safe_done_reason(value) if key == "done_reason"
                else value
            )
            for key, value in self.response_metadata.items()
            if key in {
                "done_reason", "prompt_eval_count", "eval_count", "total_duration_ns",
                "load_duration_ns", "prompt_eval_duration_ns", "eval_duration_ns",
            }
            and (value is None or type(value) in (str, int, float, bool))
        }
        return {
            "attempt_id": self.attempt_id,
            "model": _safe_model_name(self.model),
            "status": "error",
            "error_kind": self.error_kind,
            "error_type": type(self).__name__,
            "error_message": _safe_error_message(self.error_kind, self.http_status),
            "http_status": self.http_status,
            "request_duration_seconds": self.request_duration_seconds,
            **safe_metadata,
            "json_error_type": self.json_error_type,
            "json_error_line": self.json_error_line,
            "json_error_column": self.json_error_column,
            "json_error_position": self.json_error_position,
        }


def _safe_error_message(error_kind: str, http_status: int | None = None) -> str:
    if error_kind == "http":
        return f"Ollama HTTP request failed ({http_status})."
    if error_kind == "timeout":
        return "Ollama request timed out."
    if error_kind == "connection":
        return "Ollama connection failed."
    if error_kind == "protocol":
        return "Ollama returned an invalid response."
    return "Ollama request failed."


class OllamaHTTPError(OllamaError):
    error_kind = "http"


class OllamaTimeoutError(OllamaError):
    error_kind = "timeout"


class OllamaConnectionError(OllamaError):
    error_kind = "connection"


class OllamaProtocolError(OllamaError):
    error_kind = "protocol"


@dataclass(frozen=True)
class OllamaResponse:
    """Model content plus response metadata; raw content is intentionally opt-in."""

    content: str
    attempt_id: str
    block_id: str | None
    model: str | None
    done_reason: str | None
    prompt_eval_count: int | None
    eval_count: int | None
    total_duration_ns: int | None
    load_duration_ns: int | None
    prompt_eval_duration_ns: int | None
    eval_duration_ns: int | None
    request_duration_seconds: float

    @property
    def generation_duration_seconds(self) -> float | None:
        if self.eval_duration_ns is None:
            return None
        return self.eval_duration_ns / 1_000_000_000

    def to_diagnostic_record(self) -> dict[str, Any]:
        record = asdict(self)
        record.pop("content", None)
        record.pop("block_id", None)
        record["status"] = "response_received"
        record["model"] = _safe_model_name(self.model)
        record["done_reason"] = _safe_done_reason(self.done_reason)
        record["generation_duration_seconds"] = self.generation_duration_seconds
        return record


EXPLANATION_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "evidence": {
            "type": "array",
            "items": {"type": "integer", "minimum": 1},
        },
        "possible_causes": {"type": "array", "items": {"type": "string"}},
        "recommendations": {"type": "array", "items": {"type": "string"}},
        "limitations": {"type": "array", "items": {"type": "string"}},
        "confidence": {"type": "string", "enum": ["düşük", "orta", "yüksek"]},
    },
    "required": [
        "summary",
        "evidence",
        "possible_causes",
        "recommendations",
        "limitations",
        "confidence",
    ],
    "additionalProperties": False,
}


def _decode_envelope(data: bytes) -> tuple[Any, dict[str, Any] | None]:
    """Decode JSON while returning only parse location, never the source document."""
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        return None, {"json_error_type": type(exc).__name__}
    try:
        return json.loads(text), None
    except json.JSONDecodeError as exc:
        return None, {
            "json_error_type": type(exc).__name__,
            "json_error_line": exc.lineno,
            "json_error_column": exc.colno,
            "json_error_position": exc.pos,
        }


def _optional_int(value: Any) -> int | None:
    return value if type(value) is int else None


class OllamaClient:
    def __init__(
        self,
        *,
        base_url: str = "http://localhost:11434",
        model: str = "qwen3:4b",
        timeout: int = 300,
        num_predict: int = 512,
    ) -> None:
        if type(num_predict) is not int or num_predict < 1:
            raise ValueError("num_predict must be a positive integer.")
        self.base_url = _require_loopback_url(base_url)
        self.model = model
        self.timeout = timeout
        self.num_predict = num_predict

    def generate_json(self, *, system_prompt: str, user_prompt: str) -> str:
        """Backward-compatible content-only API."""
        return self.generate_json_with_metadata(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        ).content

    def generate_json_with_metadata(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        attempt_id: str | None = None,
        block_id: str | None = None,
    ) -> OllamaResponse:
        """Return response content and Ollama generation metadata without persisting it."""
        attempt_id = attempt_id or str(uuid.uuid4())
        body = {
            "model": self.model,
            "stream": False,
            "format": EXPLANATION_JSON_SCHEMA,
            "think": False,
            "options": {
                "temperature": 0.1,
                "num_predict": self.num_predict,
                "num_ctx": 4096,
            },
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        request = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        started = time.perf_counter()

        failure_kind: str | None = None
        http_status: int | None = None
        try:
            with _open_local(request, timeout=self.timeout) as response:
                envelope_bytes = response.read(MAX_OLLAMA_RESPONSE_BYTES + 1)
                if len(envelope_bytes) > MAX_OLLAMA_RESPONSE_BYTES:
                    raise OllamaProtocolError(
                        "Ollama response exceeded the configured size limit.",
                        attempt_id=attempt_id,
                        block_id=block_id,
                        model=self.model,
                        request_duration_seconds=time.perf_counter() - started,
                    )
        except urllib.error.HTTPError as exc:
            http_status = int(exc.code)
            exc.close()
            failure_kind = "http"
        except (TimeoutError, socket.timeout):
            failure_kind = "timeout"
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                failure_kind = "timeout"
            else:
                failure_kind = "connection"
        except OSError:
            failure_kind = "connection"

        if failure_kind is not None:
            del request, body
            error_class = {
                "http": OllamaHTTPError,
                "timeout": OllamaTimeoutError,
                "connection": OllamaConnectionError,
            }[failure_kind]
            raise error_class(
                _safe_error_message(failure_kind, http_status),
                attempt_id=attempt_id,
                block_id=block_id,
                model=self.model,
                http_status=http_status,
                request_duration_seconds=time.perf_counter() - started,
            )

        request_duration = time.perf_counter() - started
        del request, body
        result, parse_error = _decode_envelope(envelope_bytes)
        if parse_error is not None:
            del envelope_bytes
            raise OllamaProtocolError(
                "Ollama geçerli bir API response envelope döndürmedi.",
                attempt_id=attempt_id,
                block_id=block_id,
                model=self.model,
                request_duration_seconds=request_duration,
                **parse_error,
            )

        if not isinstance(result, dict):
            del result, envelope_bytes
            raise OllamaProtocolError(
                "Ollama response envelope JSON object olmalıdır.",
                attempt_id=attempt_id,
                block_id=block_id,
                model=self.model,
                request_duration_seconds=request_duration,
            )
        message = result.get("message")
        if not isinstance(message, dict):
            metadata = self._response_metadata(result)
            del result, message, envelope_bytes
            raise OllamaProtocolError(
                "Ollama response envelope içinde message object bulunamadı.",
                attempt_id=attempt_id,
                block_id=block_id,
                model=self.model,
                request_duration_seconds=request_duration,
                response_metadata=metadata,
            )
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            metadata = self._response_metadata(result)
            del result, message, content, envelope_bytes
            raise OllamaProtocolError(
                "Ollama boş veya metin olmayan message.content döndürdü.",
                attempt_id=attempt_id,
                block_id=block_id,
                model=self.model,
                request_duration_seconds=request_duration,
                response_metadata=metadata,
            )

        metadata = self._response_metadata(result)
        return OllamaResponse(
            content=content,
            attempt_id=attempt_id,
            block_id=block_id,
            model=metadata["model"],
            done_reason=metadata["done_reason"],
            prompt_eval_count=metadata["prompt_eval_count"],
            eval_count=metadata["eval_count"],
            total_duration_ns=metadata["total_duration_ns"],
            load_duration_ns=metadata["load_duration_ns"],
            prompt_eval_duration_ns=metadata["prompt_eval_duration_ns"],
            eval_duration_ns=metadata["eval_duration_ns"],
            request_duration_seconds=request_duration,
        )

    def _response_metadata(self, result: dict[str, Any]) -> dict[str, Any]:
        return {
            "model": _safe_model_name(result.get("model"), self.model),
            "done_reason": _safe_done_reason(result.get("done_reason")),
            "prompt_eval_count": _optional_int(result.get("prompt_eval_count")),
            "eval_count": _optional_int(result.get("eval_count")),
            "total_duration_ns": _optional_int(result.get("total_duration")),
            "load_duration_ns": _optional_int(result.get("load_duration")),
            "prompt_eval_duration_ns": _optional_int(result.get("prompt_eval_duration")),
            "eval_duration_ns": _optional_int(result.get("eval_duration")),
        }
