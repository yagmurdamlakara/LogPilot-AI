"""Offline tests for the LLM quality evaluation harness."""
from pathlib import Path

import pytest

from tests.llm.evaluation.evaluate_llm import (
    evaluate_scenario,
    load_scenarios,
    run_evaluation,
)


SCENARIOS_PATH = (
    Path(__file__).parent / "evaluation" / "scenarios.json"
)


class FakeAnalyzer:
    def __init__(self, *, confidence="düşük", prediction_override=None):
        self.confidence = confidence
        self.prediction_override = prediction_override

    def explain_redacted_block(self, *, evidence, prediction, anomaly_score):
        self.evidence = evidence
        return {
            "confidence": self.confidence,
            "classifier_prediction": (
                prediction if self.prediction_override is None
                else self.prediction_override
            ),
            "classifier_anomaly_score": float(anomaly_score),
            "block_id": evidence.public_block_id,
            "evidence": [evidence.lines[0]],
            "summary": "Saw blk_private_eval at 10.20.30.40, dn.example.net, /user/alice/data; PRIVATE EVAL TEXT",
            "possible_causes": ["Contact 10.20.30.40 at dn.example.net"],
            "recommendations": ["Inspect /user/alice/data"],
            "limitations": ["Bu test sahte analyzer kullanır."],
        }


def test_scenario_file_contains_five_unique_valid_fixtures():
    scenarios = load_scenarios(SCENARIOS_PATH)

    assert len(scenarios) == 5
    assert len({item["id"] for item in scenarios}) == 5
    assert {item["prediction"] for item in scenarios} == {0, 1}


def test_evaluation_records_confidence_expectation_and_classifier_integrity():
    scenario = load_scenarios(SCENARIOS_PATH)[0]

    result = evaluate_scenario(FakeAnalyzer(confidence="düşük"), scenario)

    assert result["status"] == "completed"
    assert result["classifier_unchanged"] is True
    assert result["confidence_in_expected_range"] is True


def test_evaluation_flags_unexpected_confidence_without_hiding_result():
    scenario = load_scenarios(SCENARIOS_PATH)[0]

    result = evaluate_scenario(FakeAnalyzer(confidence="yüksek"), scenario)

    assert result["status"] == "completed"
    assert result["confidence_in_expected_range"] is False
    assert result["confidence"] == "yüksek"


def test_evaluation_flags_classifier_output_mutation():
    scenario = load_scenarios(SCENARIOS_PATH)[0]

    result = evaluate_scenario(
        FakeAnalyzer(confidence="düşük", prediction_override=0),
        scenario,
    )

    assert result["classifier_unchanged"] is False


def test_batch_evaluation_continues_after_a_scenario_error():
    class FailingAnalyzer:
        def explain_redacted_block(self, **kwargs):
            raise RuntimeError("PRIVATE_EXCEPTION_DETAILS")

    scenarios = load_scenarios(SCENARIOS_PATH)[:2]
    report = run_evaluation(scenarios, analyzer=FailingAnalyzer())

    assert report["scenario_count"] == 2
    assert report["completed_count"] == 0
    assert report["error_count"] == 2
    assert all(item["status"] == "error" for item in report["results"])
    assert all(item["error"] == "Scenario failed; details omitted." for item in report["results"])
    assert all("PRIVATE_EXCEPTION_DETAILS" not in item["error"] for item in report["results"])


def test_batch_diagnostic_summary_excludes_raw_model_content():
    from src.llm.schemas import ExplanationValidationError

    class DiagnosticFailingAnalyzer:
        def explain_redacted_block(self, **_kwargs):
            exc = ExplanationValidationError(
                "bad json", stage="json_parse", error_type="JSONDecodeError",
                json_error_line=3, json_error_column=7, json_error_position=19,
            )
            exc.diagnostic_record = {
                "attempt_id": "attempt-batch",
                "block_id": "blk_batch",
                "model": "qwen3:4b",
                "status": "error",
                "error_kind": "json_parse",
                "error_type": "JSONDecodeError",
                "error_message": "bad json",
                "json_error_line": 3,
                "json_error_column": 7,
                "json_error_position": 19,
                "raw_response": "private raw response",
            }
            raise exc

    scenario = load_scenarios(SCENARIOS_PATH)[0]
    result = evaluate_scenario(DiagnosticFailingAnalyzer(), scenario)
    diagnostic = result["diagnostic_summary"]
    assert diagnostic["attempt_id"] == "attempt-batch"
    assert diagnostic["json_error_line"] == 3
    assert "raw_response" not in diagnostic
    assert "block_id" not in diagnostic
    assert "error_message" not in diagnostic
    assert result["error"] == "Scenario failed; details omitted."


def test_run_evaluation_forwards_opt_in_diagnostics_sink(monkeypatch):
    captured = []

    class SinkAwareAnalyzer(FakeAnalyzer):
        def __init__(self, *, diagnostics_sink=None):
            super().__init__()
            self.diagnostics_sink = diagnostics_sink

        def explain_redacted_block(self, *, evidence, prediction, anomaly_score):
            if self.diagnostics_sink:
                self.diagnostics_sink({
                    "attempt_id": "batch-attempt", "status": "success",
                    "model": "qwen3:4b",
                })
            return super().explain_redacted_block(
                evidence=evidence, prediction=prediction,
                anomaly_score=anomaly_score,
            )

    monkeypatch.setattr("tests.llm.evaluation.evaluate_llm.HDFSLogAnalyzer", SinkAwareAnalyzer)
    report = run_evaluation(
        load_scenarios(SCENARIOS_PATH)[:1], diagnostics_sink=captured.append
    )
    assert report["completed_count"] == 1
    assert captured == [{
        "attempt_id": "batch-attempt", "status": "success",
        "model": "qwen3:4b",
    }]


def test_evaluation_redacts_block_id_and_log_evidence_before_analyzer():
    scenario = dict(load_scenarios(SCENARIOS_PATH)[0])
    scenario["block_id"] = "blk_private_eval"
    scenario["log_lines"] = [
        "ERROR blk_private_eval from 10.20.30.40 /user/alice/data at dn.example.net"
    ]
    analyzer = FakeAnalyzer()

    result = evaluate_scenario(analyzer, scenario)

    assert result["status"] == "completed"
    assert analyzer.evidence.public_block_id == "BLOCK_001"
    assert result["evidence"] == [analyzer.evidence.lines[0]]
    assert result["privacy_redaction_applied"] is True
    serialized = str(result) + str(analyzer.evidence.lines)
    for secret in ("blk_private_eval", "10.20.30.40", "/user/alice", "dn.example.net"):
        assert secret not in serialized


def test_batch_redaction_failure_prevents_any_analyzer_calls(monkeypatch):
    class FailingRedactor:
        def redact_batch(self, *_args, **_kwargs):
            raise ValueError("redaction failed")

    class CountingAnalyzer:
        def __init__(self):
            self.calls = 0

        def explain_redacted_block(self, **_kwargs):
            self.calls += 1

    analyzer = CountingAnalyzer()
    monkeypatch.setattr("tests.llm.evaluation.evaluate_llm.EvidenceRedactor", FailingRedactor)
    with pytest.raises(ValueError, match="redaction failed"):
        run_evaluation(load_scenarios(SCENARIOS_PATH)[:1], analyzer=analyzer)
    assert analyzer.calls == 0
