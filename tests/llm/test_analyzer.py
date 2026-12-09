"""Automated tests for the LLM explanation layer.

These tests use a fake client and never require a running Ollama service.
"""
import json

import pytest

from src.llm.analyzer import HDFSLogAnalyzer
from src.llm.client import OllamaConnectionError, OllamaResponse
from src.llm.schemas import ExplanationValidationError, parse_explanation
from src.privacy import EvidenceRedactor, RedactedBlockEvidence


LOG_LINES = [
    "081111 085914 27 INFO dfs.FSNamesystem: BLOCK* NameSystem.delete:",
    "blk_-9999999999999999999 is added to invalidSet",
]


def valid_payload(evidence=None, confidence="düşük"):
    return {
        "summary": "Loglarda blok geçersiz kümesine eklenmiş görünüyor.",
        "evidence": evidence if evidence is not None else [2],
        "possible_causes": ["Blok geçersizleştirme işlemi; nedeni mevcut satırlardan kesinleştirilemez."],
        "recommendations": ["İlgili block için önceki ve sonraki log kayıtlarını incele."],
        "limitations": ["Verilen iki satır tek başına kök nedeni göstermiyor."],
        "confidence": confidence,
    }


class FakeLLMClient:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def generate_json(self, *, system_prompt, user_prompt):
        self.calls.append((system_prompt, user_prompt))
        return self.response


class StructuredFakeLLMClient:
    model = "qwen3:4b"

    def __init__(self, content):
        self.content = content
        self.calls = []

    def generate_json_with_metadata(self, *, system_prompt, user_prompt, attempt_id, block_id):
        self.calls.append((system_prompt, user_prompt, attempt_id, block_id))
        return OllamaResponse(
            content=self.content,
            attempt_id=attempt_id,
            block_id=block_id,
            model=self.model,
            done_reason="length",
            prompt_eval_count=81,
            eval_count=512,
            total_duration_ns=2_000_000_000,
            load_duration_ns=100_000_000,
            prompt_eval_duration_ns=300_000_000,
            eval_duration_ns=1_600_000_000,
            request_duration_seconds=1.9,
        )


def test_analyzer_preserves_classifier_result_and_block_id():
    client = FakeLLMClient(json.dumps(valid_payload(), ensure_ascii=False))
    analyzer = HDFSLogAnalyzer(client=client)

    result = analyzer.explain_block(
        block_id="blk_-9999999999999999999",
        prediction=1,
        anomaly_score=0.87,
        log_lines=LOG_LINES,
    )

    assert result["classifier_prediction"] == 1
    assert result["classifier_label"] == "Anomaly"
    assert result["classifier_anomaly_score"] == pytest.approx(0.87)
    assert result["block_id"] == "blk_-9999999999999999999"
    assert result["evidence"] == [LOG_LINES[1]]
    assert "raw_response" not in result
    assert "llm_observability" not in result
    assert len(client.calls) == 1


def test_analyzer_preserves_normal_prediction():
    client = FakeLLMClient(json.dumps(valid_payload(), ensure_ascii=False))
    analyzer = HDFSLogAnalyzer(client=client)

    result = analyzer.explain_block(
        block_id="blk_test",
        prediction=0,
        anomaly_score=0.12,
        log_lines=LOG_LINES,
    )

    assert result["classifier_prediction"] == 0
    assert result["classifier_label"] == "Normal"
    assert result["classifier_anomaly_score"] == pytest.approx(0.12)


def test_analyzer_rejects_out_of_range_evidence_index():
    payload = valid_payload(evidence=[3])
    analyzer = HDFSLogAnalyzer(
        client=FakeLLMClient(json.dumps(payload, ensure_ascii=False))
    )

    with pytest.raises(ExplanationValidationError) as raised:
        analyzer.explain_block(
            block_id="blk_test",
            prediction=1,
            anomaly_score=0.9,
            log_lines=LOG_LINES,
        )
    assert raised.value.stage == "evidence_index_validation"


def test_analyzer_rejects_missing_required_fields():
    payload = valid_payload()
    del payload["possible_causes"]
    analyzer = HDFSLogAnalyzer(
        client=FakeLLMClient(json.dumps(payload, ensure_ascii=False))
    )

    with pytest.raises(ExplanationValidationError) as raised:
        analyzer.explain_block(
            block_id="blk_test",
            prediction=1,
            anomaly_score=0.9,
            log_lines=LOG_LINES,
        )
    assert raised.value.stage == "schema_validation"


def test_invalid_json_keeps_raw_response_only_in_explicit_archive_sink():
    raw = '{\n  "summary": "broken",\n  "evidence": [1,\n  }'
    client = StructuredFakeLLMClient(raw)
    diagnostics = []
    archive = []
    analyzer = HDFSLogAnalyzer(
        client=client,
        diagnostics_sink=diagnostics.append,
        raw_response_sink=archive.append,
    )

    with pytest.raises(ExplanationValidationError) as raised:
        analyzer.explain_block(
            block_id="blk_parse_error",
            prediction=1,
            anomaly_score=0.9,
            log_lines=LOG_LINES,
        )

    error = raised.value
    record = error.diagnostic_record
    assert error.stage == "json_parse"
    assert error.error_type == "JSONDecodeError"
    assert error.json_error_line is not None and error.json_error_line > 1
    assert error.json_error_column is not None
    assert error.json_error_position is not None
    assert "raw_response" not in record
    assert "original_error" not in record
    assert record["done_reason"] == "length"
    assert record["attempt_id"] == client.calls[0][2]
    assert "block_id" not in record
    assert diagnostics == [record]
    assert archive[0]["raw_response"] == raw
    assert archive[0]["attempt_id"] == record["attempt_id"]
    assert "raw_log_lines" not in record
    assert "log_lines" not in record


def test_parse_exception_without_sink_has_only_safe_diagnostic_metadata():
    raw = '{"private":"response content"'
    class EphemeralResponseClient:
        model = "qwen3:4b"

        def generate_json_with_metadata(self, *, system_prompt, user_prompt, attempt_id, block_id):
            from src.llm.client import OllamaResponse
            return OllamaResponse(
                content=raw, attempt_id=attempt_id, block_id=block_id, model=self.model,
                done_reason="stop", prompt_eval_count=1, eval_count=1,
                total_duration_ns=1, load_duration_ns=1, prompt_eval_duration_ns=1,
                eval_duration_ns=1, request_duration_seconds=0.01,
            )
    with pytest.raises(ExplanationValidationError) as raised:
        HDFSLogAnalyzer(client=EphemeralResponseClient()).explain_block(
            block_id="BLOCK_001", prediction=1, anomaly_score=0.9, log_lines=LOG_LINES
        )
    error = raised.value
    assert "raw_response" not in error.diagnostic_record
    assert "original_error" not in error.diagnostic_record
    assert "response content" not in str(error)
    assert error.__cause__ is None and error.__context__ is None
    tb = error.__traceback__
    while tb is not None:
        if tb.tb_frame.f_code.co_name != "test_parse_exception_without_sink_has_only_safe_diagnostic_metadata":
            assert "raw_response" not in tb.tb_frame.f_locals
            assert "response content" not in repr(tb.tb_frame.f_locals)
        tb = tb.tb_next


def test_schema_and_evidence_index_failures_have_separate_stages():
    missing_field = valid_payload()
    del missing_field["possible_causes"]
    schema_client = StructuredFakeLLMClient(json.dumps(missing_field, ensure_ascii=False))
    with pytest.raises(ExplanationValidationError) as schema_error:
        HDFSLogAnalyzer(client=schema_client).explain_block(
            block_id="blk_schema_error", prediction=1, anomaly_score=0.8, log_lines=LOG_LINES
        )
    assert schema_error.value.stage == "schema_validation"
    assert schema_error.value.error_type == "missing_required_fields"
    assert schema_error.value.json_error_position is None

    evidence_client = StructuredFakeLLMClient(json.dumps(valid_payload(evidence=[99])))
    with pytest.raises(ExplanationValidationError) as evidence_error:
        HDFSLogAnalyzer(client=evidence_client).explain_block(
            block_id="blk_evidence_error", prediction=1, anomaly_score=0.8, log_lines=LOG_LINES
        )
    assert evidence_error.value.stage == "evidence_index_validation"
    assert evidence_error.value.error_type == "out_of_range_index"


def test_valid_structured_response_preserves_explanation_contract_and_emits_opt_in_record():
    content = json.dumps(valid_payload(evidence=[2]), ensure_ascii=False)
    client = StructuredFakeLLMClient(content)
    diagnostics = []
    archive = []
    result = HDFSLogAnalyzer(
        client=client,
        diagnostics_sink=diagnostics.append,
        raw_response_sink=archive.append,
    ).explain_block(
        block_id="blk_success",
        prediction=1,
        anomaly_score=0.87,
        log_lines=LOG_LINES,
    )

    assert set(result) == {
        "summary", "evidence", "possible_causes", "recommendations", "limitations",
        "confidence", "model_confidence", "classifier_prediction", "classifier_label",
        "classifier_anomaly_score", "block_id",
    }
    assert result["evidence"] == [LOG_LINES[1]]
    assert result["classifier_prediction"] == 1
    assert result["block_id"] == "blk_success"
    assert len(diagnostics) == 1
    assert diagnostics[0]["status"] == "success"
    assert "raw_response" not in diagnostics[0]
    assert "original_error" not in diagnostics[0]
    assert archive[0]["raw_response"] == content
    assert diagnostics[0]["done_reason"] == "length"
    assert diagnostics[0]["eval_count"] == 512
    assert diagnostics[0]["generation_duration_seconds"] == pytest.approx(1.6)
    assert "raw_log_lines" not in diagnostics[0]


def test_each_analyzer_call_gets_a_distinct_attempt_id():
    client = StructuredFakeLLMClient(json.dumps(valid_payload(), ensure_ascii=False))
    analyzer = HDFSLogAnalyzer(client=client)
    for _ in range(2):
        analyzer.explain_block(
            block_id="blk_attempts", prediction=1, anomaly_score=0.9, log_lines=LOG_LINES
        )
    assert client.calls[0][2] != client.calls[1][2]
    assert all(call[3] == "blk_attempts" for call in client.calls)


def test_redacted_analyzer_api_sends_only_public_id_and_redacted_lines():
    raw_lines = (
        "blk_private connected to 10.20.30.40; resolver.example",
        "blk_private completed a second event",
    )
    evidence = EvidenceRedactor().redact_batch(
        {"blk_private": raw_lines}, source_order=("blk_private",)
    )[0]
    client = StructuredFakeLLMClient(json.dumps(valid_payload(evidence=[1]), ensure_ascii=False))
    result = HDFSLogAnalyzer(client=client).explain_redacted_block(
        evidence=evidence,
        prediction=1,
        anomaly_score=0.87,
    )
    prompt = client.calls[0][1]
    assert "BLOCK_001" in prompt and "IDENTIFIER_001" in prompt and "IP_001" in prompt
    for raw_value in ("blk_private", "10.20.30.40", "resolver.example"):
        assert raw_value not in prompt
    assert '"value": 1' in prompt and '"anomaly_score": 0.87' in prompt
    assert "threshold" not in prompt.lower()
    assert "confidence" not in prompt.lower()
    assert result["block_id"] == "BLOCK_001"
    assert result["evidence"] == [evidence.lines[0]]


def test_redacted_analyzer_api_rejects_untyped_evidence():
    with pytest.raises(TypeError):
        HDFSLogAnalyzer(client=FakeLLMClient("{}" )).explain_redacted_block(
            evidence={"public_block_id": "BLOCK_001", "lines": ("safe",)},
            prediction=1,
            anomaly_score=0.8,
        )


def test_redacted_analyzer_api_rejects_forged_instance_without_issuer_capability():
    forged = object.__new__(RedactedBlockEvidence)
    object.__setattr__(forged, "public_block_id", "BLOCK_001")
    object.__setattr__(forged, "lines", ("raw-sensitive-line",))
    client = FakeLLMClient(json.dumps(valid_payload(), ensure_ascii=False))

    with pytest.raises(TypeError, match="issued by EvidenceRedactor"):
        HDFSLogAnalyzer(client=client).explain_redacted_block(
            evidence=forged, prediction=1, anomaly_score=0.8
        )
    assert client.calls == []


def test_ollama_error_preserves_original_message_and_attempt_context():
    class FailingClient:
        model = "qwen3:4b"

        def generate_json_with_metadata(self, *, system_prompt, user_prompt, attempt_id, block_id):
            raise OllamaConnectionError(
                "connection refused: local endpoint down",
                attempt_id=attempt_id,
                block_id=block_id,
                model=self.model,
                original_error="server echoed response content",
            )

    diagnostics = []
    raw_archive = []
    with pytest.raises(OllamaConnectionError) as raised:
        HDFSLogAnalyzer(
            client=FailingClient(), diagnostics_sink=diagnostics.append,
            raw_response_sink=raw_archive.append,
        ).explain_block(
            block_id="blk_transport", prediction=0, anomaly_score=0.2, log_lines=LOG_LINES
        )
    record = raised.value.diagnostic_record
    assert raised.value.error_kind == "connection"
    assert raised.value.original_error is None
    assert "response content" not in str(raised.value)
    assert record["error_message"] == "Ollama connection failed."
    assert record["attempt_id"]
    assert "block_id" not in record
    assert "raw_response" not in record and "original_error" not in record
    assert diagnostics == [record]
    assert raw_archive == []


@pytest.mark.parametrize(
    ("prediction", "score", "lines"),
    [
        (2, 0.5, LOG_LINES),
        (1, -0.1, LOG_LINES),
        (1, 1.1, LOG_LINES),
        (1, 0.5, []),
    ],
)
def test_analyzer_rejects_invalid_input_before_calling_client(prediction, score, lines):
    client = FakeLLMClient(json.dumps(valid_payload(), ensure_ascii=False))
    analyzer = HDFSLogAnalyzer(client=client)

    with pytest.raises(ValueError):
        analyzer.explain_block(
            block_id="blk_test",
            prediction=prediction,
            anomaly_score=score,
            log_lines=lines,
        )

    assert client.calls == []


def test_parse_explanation_rejects_invalid_json():
    with pytest.raises(ExplanationValidationError) as raised:
        parse_explanation("{not-json", LOG_LINES)
    assert raised.value.stage == "json_parse"


def test_parse_explanation_rejects_invalid_confidence():
    payload = valid_payload(confidence="kesin")

    with pytest.raises(ExplanationValidationError) as raised:
        parse_explanation(json.dumps(payload, ensure_ascii=False), LOG_LINES)
    assert raised.value.stage == "schema_validation"


@pytest.mark.parametrize(
    ("indexes", "model_confidence", "expected"),
    [
        ([1], "yüksek", "düşük"),
        ([1, 2], "yüksek", "düşük"),
        ([1, 2, 3], "yüksek", "orta"),
        ([1, 2, 3], "orta", "orta"),
        ([1, 2, 3, 4], "yüksek", "yüksek"),
    ],
)
def test_confidence_is_capped_by_number_of_selected_evidence_lines(
    indexes, model_confidence, expected
):
    source_lines = [f"synthetic source line {index}" for index in range(1, 5)]
    payload = valid_payload(evidence=indexes, confidence=model_confidence)

    result = parse_explanation(
        json.dumps(payload, ensure_ascii=False),
        source_lines,
    )

    assert result["model_confidence"] == model_confidence
    assert result["confidence"] == expected
    assert result["evidence"] == [source_lines[index - 1] for index in indexes]
