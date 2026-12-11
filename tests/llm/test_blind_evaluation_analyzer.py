"""Blind evaluation analyzer tests using only fake local clients."""
from __future__ import annotations

import inspect
import json
from typing import get_type_hints

import pytest

from src.llm.analyzer import HDFSLogAnalyzer
from src.llm.prompts import BLIND_SYSTEM_PROMPT, build_blind_user_prompt
from src.llm.schemas import ExplanationValidationError
from src.privacy import EvidenceRedactor, RedactedBlockEvidence


def payload(*, evidence: list[int] | None = None) -> dict[str, object]:
    return {
        "summary": "Kanıt satırlarında bir dosya bloğu işlemi görülüyor.",
        "evidence": [1] if evidence is None else evidence,
        "possible_causes": ["Olası neden kanıtla doğrulanamıyor."],
        "recommendations": ["İlgili olay çevresindeki logları inceleyin."],
        "limitations": ["Sunulan satırlar kök nedeni doğrulamıyor."],
        "confidence": "düşük",
    }


class FakeClient:
    model = "qwen3:4b"

    def __init__(self, response: dict[str, object]):
        self.response = json.dumps(response, ensure_ascii=False)
        self.calls: list[dict[str, object]] = []

    def generate_json_with_metadata(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        attempt_id: str,
        block_id: str | None,
    ) -> str:
        self.calls.append({
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "attempt_id": attempt_id,
            "block_id": block_id,
        })
        return self.response


def redacted_evidence() -> RedactedBlockEvidence:
    return EvidenceRedactor().redact_batch(
        {
            "blk_private_eval_1": [
                "event start BLOCK_001",
                "event complete IP_001 PATHSEG_001",
            ]
        },
        source_order=("blk_private_eval_1",),
    )[0]


def test_blind_api_signature_accepts_only_trusted_evidence():
    signature = inspect.signature(HDFSLogAnalyzer.explain_blind_evidence)
    assert list(signature.parameters) == ["self", "evidence"]
    assert (
        get_type_hints(HDFSLogAnalyzer.explain_blind_evidence)["evidence"]
        is RedactedBlockEvidence
    )


def test_blind_prompt_contains_only_ordered_redacted_evidence():
    lines = ("first redacted event", "second redacted event")
    prompt = build_blind_user_prompt(log_lines=lines)
    payload_text = prompt.split("\n", 1)[1]
    user_data = json.loads(payload_text)

    assert list(user_data) == ["log_evidence"]
    assert user_data["log_evidence"] == [
        {"line_number": 1, "text": lines[0]},
        {"line_number": 2, "text": lines[1]},
    ]
    assert "classifier" not in prompt.lower()
    assert "prediction" not in prompt.lower()
    assert "anomaly_score" not in prompt.lower()
    assert "threshold" not in prompt.lower()
    assert "seed" not in prompt.lower()
    for forbidden in (
        "tp", "fp", "actual_label", "ground_truth", "experiment_id",
        "split", "model_performance", "f1",
    ):
        assert forbidden not in prompt.lower()


def test_blind_system_prompt_requires_evidence_limited_uncertain_explanations():
    prompt = BLIND_SYSTEM_PROMPT.lower()
    assert "yalnızca kullanıcı girdisindeki" in prompt
    assert "gerçekmiş gibi sunma" in prompt
    assert "kesin kök neden" in prompt
    assert "kanıt yetersizse" in prompt
    assert "uydurma" in prompt
    assert "1'den başlayan tamsayı numaralarını" in prompt
    assert "gözlemleri, olası yorumları ve önerileri birbirinden ayır" in prompt
    assert "kök nedeni doğruladığını iddia etme" in prompt
    assert "classifier" not in prompt and "prediction" not in prompt
    assert "anomaly_score" not in prompt and "threshold" not in prompt


def test_blind_analyzer_sends_redacted_lines_in_order_and_returns_no_classifier_metadata():
    evidence = redacted_evidence()
    client = FakeClient(payload(evidence=[2, 1]))
    result = HDFSLogAnalyzer(client=client).explain_blind_evidence(evidence=evidence)

    call = client.calls[0]
    assert call["system_prompt"] == BLIND_SYSTEM_PROMPT
    assert call["block_id"] is None
    prompt_data = json.loads(str(call["user_prompt"]).split("\n", 1)[1])
    assert [row["text"] for row in prompt_data["log_evidence"]] == list(evidence.lines)
    assert all(
        raw not in str(call["user_prompt"])
        for raw in (
            "blk_private_eval_1", "prediction", "anomaly_score", "threshold",
        )
    )
    assert result["evidence"] == [evidence.lines[1], evidence.lines[0]]
    assert set(result) == {
        "summary", "evidence", "possible_causes", "recommendations",
        "limitations", "confidence", "model_confidence",
    }


def test_blind_api_does_not_call_legacy_classifier_method(monkeypatch):
    evidence = redacted_evidence()
    analyzer = HDFSLogAnalyzer(client=FakeClient(payload()))

    def fail_if_called(**_kwargs):
        raise AssertionError("legacy classifier API must not be used")

    monkeypatch.setattr(analyzer, "explain_block", fail_if_called)
    result = analyzer.explain_blind_evidence(evidence=evidence)

    assert "classifier_prediction" not in result
    assert "classifier_anomaly_score" not in result
    assert "block_id" not in result


@pytest.mark.parametrize(
    ("indexes", "error_type"),
    [
        ([0], "out_of_range_index"),
        ([-1], "out_of_range_index"),
        ([3], "out_of_range_index"),
        ([1, 1], "duplicate_index"),
        ([True], "invalid_index_type"),
    ],
)
def test_blind_analyzer_rejects_invalid_evidence_indexes(indexes, error_type):
    client = FakeClient(payload(evidence=indexes))
    with pytest.raises(ExplanationValidationError) as raised:
        HDFSLogAnalyzer(client=client).explain_blind_evidence(
            evidence=redacted_evidence()
        )
    assert raised.value.stage == "evidence_index_validation"
    assert raised.value.error_type == error_type


def test_blind_analyzer_rejects_untrusted_evidence_before_client_call():
    client = FakeClient(payload())
    with pytest.raises(TypeError, match="issued by EvidenceRedactor"):
        HDFSLogAnalyzer(client=client).explain_blind_evidence(
            evidence={"public_block_id": "BLOCK_001", "lines": ("line",)}  # type: ignore[arg-type]
        )
    assert client.calls == []


@pytest.mark.parametrize("lines", [(), ("",), ("one", " ")])
def test_blind_prompt_rejects_empty_evidence(lines):
    with pytest.raises(ValueError):
        build_blind_user_prompt(log_lines=lines)
