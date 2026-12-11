"""Create structured explanations for existing LogPilot predictions."""
from __future__ import annotations

import time
import uuid
from typing import Any, cast
from collections.abc import Callable

from src.llm.client import OllamaClient, OllamaError, OllamaResponse
from src.llm.prompts import (
    BLIND_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    build_blind_user_prompt,
    build_user_prompt,
)
from src.llm.schemas import (
    BlindExplanation,
    ExplanationValidationError,
    parse_explanation,
)
from src.privacy import RedactedBlockEvidence, _is_trusted_redacted_evidence


class HDFSLogAnalyzer:
    """Explain a fixed classifier result using bounded raw log evidence."""

    def __init__(
        self,
        client: OllamaClient | None = None,
        *,
        diagnostics_sink: Callable[[dict[str, Any]], None] | None = None,
        raw_response_sink: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.client = client or OllamaClient()
        # Ordinary diagnostics are always metadata-only. Raw model content has a
        # distinct, explicit sink so callers can route it to a restricted archive.
        self.diagnostics_sink = diagnostics_sink
        self.raw_response_sink = raw_response_sink

    _DIAGNOSTIC_FIELDS = frozenset({
        "attempt_id", "model", "status", "error_kind", "error_type",
        "error_message", "http_status", "request_duration_seconds",
        "done_reason", "prompt_eval_count", "eval_count", "total_duration_ns",
        "load_duration_ns", "prompt_eval_duration_ns", "eval_duration_ns",
        "generation_duration_seconds", "json_error_type", "json_error_line",
        "json_error_column", "json_error_position",
    })

    def _emit_diagnostic(self, record: dict[str, Any]) -> None:
        if self.diagnostics_sink is not None:
            safe_record = {
                key: value for key, value in record.items()
                if key in self._DIAGNOSTIC_FIELDS
            }
            self.diagnostics_sink(safe_record)

    def _emit_raw_response(
        self, raw_response: str, diagnostic: dict[str, Any]
    ) -> None:
        if self.raw_response_sink is not None:
            archive_record = {
                key: value for key, value in diagnostic.items()
                if key in self._DIAGNOSTIC_FIELDS
            }
            archive_record["raw_response"] = raw_response
            try:
                self.raw_response_sink(archive_record)
            except Exception:
                archive_record.clear()
                del archive_record, raw_response
                raise

    def explain_redacted_block(
        self,
        *,
        evidence: RedactedBlockEvidence,
        prediction: int,
        anomaly_score: float,
    ) -> dict[str, Any]:
        """Explain an already-redacted value; this API accepts no raw ID or lines."""
        if not _is_trusted_redacted_evidence(evidence):
            raise TypeError("evidence must be issued by EvidenceRedactor")
        return self.explain_block(
            block_id=evidence.public_block_id,
            prediction=prediction,
            anomaly_score=anomaly_score,
            log_lines=list(evidence.lines),
        )

    def explain_blind_evidence(
        self,
        *,
        evidence: RedactedBlockEvidence,
    ) -> BlindExplanation:
        """Explain trusted redacted evidence without classifier or source metadata."""
        if not _is_trusted_redacted_evidence(evidence):
            raise TypeError("evidence must be issued by EvidenceRedactor")

        bounded_lines = [line.strip() for line in evidence.lines[:100] if line.strip()]
        if not bounded_lines:
            raise ValueError("Redacted evidence must contain at least one nonempty line")
        user_prompt = build_blind_user_prompt(log_lines=bounded_lines)
        try:
            explanation = self._request_and_parse(
                system_prompt=BLIND_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                bounded_lines=bounded_lines,
                block_id=None,
            )
        except Exception:
            del bounded_lines, user_prompt
            raise
        return cast(BlindExplanation, explanation)

    def explain_block(
        self,
        *,
        block_id: str,
        prediction: int,
        anomaly_score: float,
        log_lines: list[str],
    ) -> dict[str, Any]:
        if not block_id.strip():
            raise ValueError("block_id boş olamaz.")
        if prediction not in (0, 1):
            raise ValueError("prediction yalnızca 0 veya 1 olabilir.")
        if not 0.0 <= float(anomaly_score) <= 1.0:
            raise ValueError("anomaly_score 0 ile 1 arasında olmalıdır.")
        if not log_lines:
            raise ValueError("Açıklama için en az bir ham log satırı gereklidir.")

        # Bound prompt size to avoid accidentally sending an entire large log.
        bounded_lines = [line.strip() for line in log_lines[:100] if line.strip()]
        if not bounded_lines:
            raise ValueError("Geçerli ham log satırı bulunamadı.")

        user_prompt = build_user_prompt(
            block_id=block_id,
            prediction=prediction,
            anomaly_score=anomaly_score,
            log_lines=bounded_lines,
        )
        try:
            explanation = self._request_and_parse(
                system_prompt=SYSTEM_PROMPT,
                user_prompt=user_prompt,
                bounded_lines=bounded_lines,
                block_id=block_id,
            )
        except Exception:
            del log_lines, bounded_lines, user_prompt, block_id
            raise

        # Preserve classifier output separately so the UI can display it unchanged.
        explanation["classifier_prediction"] = int(prediction)
        explanation["classifier_label"] = "Anomaly" if prediction == 1 else "Normal"
        explanation["classifier_anomaly_score"] = float(anomaly_score)
        explanation["block_id"] = block_id
        return explanation

    def _request_and_parse(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        bounded_lines: list[str],
        block_id: str | None,
    ) -> dict[str, Any]:
        """Share transport and schema validation while keeping prompts separate."""
        attempt_id = str(uuid.uuid4())
        request_started = time.perf_counter()
        try:
            structured_request = getattr(
                self.client, "generate_json_with_metadata", None
            )
            if callable(structured_request):
                response = structured_request(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    attempt_id=attempt_id,
                    block_id=block_id,
                )
            else:
                # Preserve compatibility with existing injected/test clients.
                response = self.client.generate_json(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                )
        except OllamaError as exc:
            diagnostic = exc.to_diagnostic_record()
            diagnostic.update({
                "attempt_id": exc.attempt_id or attempt_id,
                "model": exc.model or getattr(self.client, "model", None),
                "request_duration_seconds": getattr(
                    exc, "request_duration_seconds", time.perf_counter() - request_started
                ),
            })
            exc.original_error = None
            exc.raw_response = None
            exc.args = (diagnostic["error_message"],)
            exc.__cause__ = None
            exc.__context__ = None
            exc.__suppress_context__ = True
            exc.diagnostic_record = diagnostic
            self._emit_diagnostic(diagnostic)
            del bounded_lines, user_prompt, block_id, system_prompt
            raise

        if isinstance(response, OllamaResponse):
            raw_response = response.content
            diagnostic = response.to_diagnostic_record()
        else:
            raw_response = response
            diagnostic = {
                "attempt_id": attempt_id,
                "model": getattr(self.client, "model", None),
                "status": "response_received",
                "request_duration_seconds": time.perf_counter() - request_started,
                "done_reason": None,
                "prompt_eval_count": None,
                "eval_count": None,
                "generation_duration_seconds": None,
            }

        try:
            explanation = parse_explanation(raw_response, bounded_lines)
        except ExplanationValidationError as exc:
            diagnostic.update(exc.to_diagnostic_record())
            diagnostic["status"] = "error"
            exc.diagnostic_record = diagnostic
            self._emit_diagnostic(diagnostic)
            try:
                self._emit_raw_response(raw_response, diagnostic)
            except Exception:
                del raw_response, response, bounded_lines, user_prompt, block_id, system_prompt
                raise
            del raw_response, response, bounded_lines, user_prompt, block_id, system_prompt
            raise

        diagnostic["status"] = "success"
        self._emit_diagnostic(diagnostic)
        try:
            self._emit_raw_response(raw_response, diagnostic)
        except Exception:
            del raw_response, response, bounded_lines, user_prompt, block_id, system_prompt
            raise
        del raw_response, response, system_prompt
        return explanation
