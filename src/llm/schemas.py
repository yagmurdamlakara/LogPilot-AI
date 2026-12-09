"""Validation helpers for structured local-LLM explanations.

The LLM is an explanatory layer only. These helpers validate its output and
never modify or recalculate the classifier prediction.
"""
from __future__ import annotations

import json
from typing import Any, TypedDict


REQUIRED_FIELDS = {
    "summary",
    "evidence",
    "possible_causes",
    "recommendations",
    "limitations",
    "confidence",
}


class BlindExplanation(TypedDict):
    """Classifier-independent explanation returned by the blind API."""

    summary: str
    evidence: list[str]
    possible_causes: list[str]
    recommendations: list[str]
    limitations: list[str]
    confidence: str
    model_confidence: str


class ExplanationValidationError(ValueError):
    """Raised when content fails JSON, schema, or evidence validation."""

    def __init__(
        self,
        message: str,
        *,
        stage: str = "schema_validation",
        error_type: str = "validation_error",
        json_error_line: int | None = None,
        json_error_column: int | None = None,
        json_error_position: int | None = None,
    ) -> None:
        super().__init__(message)
        self.stage = stage
        self.error_type = error_type
        self.json_error_line = json_error_line
        self.json_error_column = json_error_column
        self.json_error_position = json_error_position
        self.diagnostic_record: dict[str, Any] | None = None

    def to_diagnostic_record(self) -> dict[str, Any]:
        return {
            "status": "error",
            "error_kind": self.stage,
            "error_type": self.error_type,
            "error_message": f"LLM explanation validation failed ({self.stage}).",
            "json_error_line": self.json_error_line,
            "json_error_column": self.json_error_column,
            "json_error_position": self.json_error_position,
        }


def calibrate_confidence(model_confidence: str, evidence_count: int) -> str:
    """Apply a conservative evidence-volume ceiling to model confidence.

    One or two selected records cannot support more than low confidence.
    Three records can support at most medium confidence. High confidence is
    left possible only when at least four distinct source records were selected.
    This is a conservative guardrail, not a semantic proof of root cause.
    """
    confidence = model_confidence.strip().lower()
    if evidence_count <= 2:
        return "düşük"
    if evidence_count == 3 and confidence == "yüksek":
        return "orta"
    return confidence


def parse_explanation(raw: str, supplied_log_lines: list[str]) -> dict[str, Any]:
    """Parse output while preventing response payloads surviving in exception chains."""
    diagnostic: dict[str, Any] | None = None
    try:
        return _parse_explanation(raw, supplied_log_lines)
    except ExplanationValidationError as exc:
        diagnostic = exc.to_diagnostic_record()
    del raw, supplied_log_lines
    assert diagnostic is not None
    raise ExplanationValidationError(
        diagnostic["error_message"],
        stage=diagnostic["error_kind"],
        error_type=diagnostic["error_type"],
        json_error_line=diagnostic["json_error_line"],
        json_error_column=diagnostic["json_error_column"],
        json_error_position=diagnostic["json_error_position"],
    )


def _parse_explanation(raw: str, supplied_log_lines: list[str]) -> dict[str, Any]:
    """Parse output and resolve selected 1-based evidence indexes to source lines."""
    parse_error: dict[str, Any] | None = None
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        parse_error = {
            "error_type": type(exc).__name__,
            "json_error_line": exc.lineno,
            "json_error_column": exc.colno,
            "json_error_position": exc.pos,
        }
    if parse_error is not None:
        del raw, supplied_log_lines
        raise ExplanationValidationError(
            "LLM yanıtı geçerli JSON değil.",
            stage="json_parse",
            **parse_error,
        )

    if not isinstance(payload, dict):
        raise ExplanationValidationError(
            "LLM yanıtı JSON nesnesi olmalıdır.",
            stage="schema_validation",
            error_type="top_level_type",
        )

    missing = REQUIRED_FIELDS.difference(payload)
    if missing:
        raise ExplanationValidationError(
            "LLM yanıtında zorunlu alanlar eksik: " + ", ".join(sorted(missing)),
            stage="schema_validation",
            error_type="missing_required_fields",
        )

    for field in ("summary", "confidence"):
        if not isinstance(payload[field], str) or not payload[field].strip():
            raise ExplanationValidationError(
                f"'{field}' alanı boş olmayan metin olmalıdır.",
                stage="schema_validation",
                error_type=f"invalid_{field}_type_or_value",
            )

    evidence_indexes = payload["evidence"]
    if not isinstance(evidence_indexes, list) or not all(
        isinstance(item, int) and not isinstance(item, bool)
        for item in evidence_indexes
    ):
        raise ExplanationValidationError(
            "'evidence' alanı 1'den başlayan tamsayı satır numaralarından oluşmalıdır.",
            stage="evidence_index_validation",
            error_type="invalid_index_type",
        )

    invalid_indexes = [
        item for item in evidence_indexes
        if item < 1 or item > len(supplied_log_lines)
    ]
    if invalid_indexes:
        raise ExplanationValidationError(
            "LLM, verilen log aralığı dışında kanıt satır numarası seçti: "
            + json.dumps(invalid_indexes[:5]),
            stage="evidence_index_validation",
            error_type="out_of_range_index",
        )
    if len(set(evidence_indexes)) != len(evidence_indexes):
        raise ExplanationValidationError(
            "LLM aynı kanıt satırını birden fazla seçti.",
            stage="evidence_index_validation",
            error_type="duplicate_index",
        )

    for field in ("possible_causes", "recommendations", "limitations"):
        value = payload[field]
        if not isinstance(value, list) or not all(
            isinstance(item, str) and item.strip() for item in value
        ):
            raise ExplanationValidationError(
                f"'{field}' alanı boş olmayan metinlerden oluşan bir liste olmalıdır.",
                stage="schema_validation",
                error_type=f"invalid_{field}_type_or_value",
            )

    allowed_confidence = {"düşük", "orta", "yüksek"}
    model_confidence = payload["confidence"].strip().lower()
    if model_confidence not in allowed_confidence:
        raise ExplanationValidationError(
            "'confidence' alanı düşük, orta veya yüksek olmalıdır.",
            stage="schema_validation",
            error_type="invalid_confidence_value",
        )

    normalized = dict(payload)
    normalized["evidence"] = [
        supplied_log_lines[index - 1] for index in evidence_indexes
    ]
    normalized["model_confidence"] = model_confidence
    normalized["confidence"] = calibrate_confidence(
        model_confidence,
        len(evidence_indexes),
    )
    return {
        **{field: normalized[field] for field in REQUIRED_FIELDS},
        "model_confidence": normalized["model_confidence"],
    }
