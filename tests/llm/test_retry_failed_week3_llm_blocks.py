import csv
import json
import os
from pathlib import Path

import pytest

from scripts import retry_failed_week3_llm_blocks as retry


def _test_acl_setup(path: Path) -> None:
    path.mkdir()


def _make_inputs(tmp_path: Path):
    selected = tmp_path / "selected.csv"
    previous = tmp_path / "previous.json"
    predictions = tmp_path / "predictions.csv"
    ids = [f"blk_{i}" for i in range(10)]
    with selected.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["block_id", "threshold"])
        writer.writeheader()
        writer.writerows({"block_id": block_id, "threshold": "0.5"} for block_id in ids)
    previous.write_text(json.dumps([
        {
            "block_id": block_id,
            "status": "error",
            "model_prediction": 1,
            "anomaly_score": 0.75,
            "ground_truth_label": 1,
            "raw_log_line_count": 1,
            "raw_log_lines": [f"INFO event {block_id}"],
            "error_type": "ExplanationValidationError",
            "error": "PRIVATE PREVIOUS ERROR DETAIL",
            "attempt_history": [{"attempt": 1}, {"attempt": 2}],
        }
        for block_id in ids
    ]), encoding="utf-8")
    with predictions.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["block_id", "model", "prediction", "anomaly_score", "threshold"])
        writer.writeheader()
        writer.writerows({"block_id": block_id, "model": "logistic_regression", "prediction": "1", "anomaly_score": "0.75", "threshold": "0.5"} for block_id in ids)
    return selected, previous, predictions


def test_load_failed_inputs_joins_only_exact_prior_failures(tmp_path):
    selected, previous, predictions = _make_inputs(tmp_path)
    rows = retry.load_failed_inputs(selected, previous, predictions)
    assert len(rows) == 10
    assert [row["block_id"] for row in rows] == [f"blk_{i}" for i in range(10)]
    assert all(row["previous_attempt_count"] == 2 for row in rows)
    assert all(row["previous_error"] is None for row in rows)


def test_load_failed_inputs_rejects_duplicate_or_mismatched_ids(tmp_path):
    selected, previous, predictions = _make_inputs(tmp_path)
    records = json.loads(previous.read_text(encoding="utf-8"))
    records[1]["block_id"] = records[0]["block_id"]
    previous.write_text(json.dumps(records), encoding="utf-8")
    with pytest.raises(ValueError, match="exactly match"):
        retry.load_failed_inputs(selected, previous, predictions)


def test_evidence_is_reextracted_using_existing_extractor_and_compared(tmp_path):
    raw = tmp_path / "HDFS.log"
    raw.write_text("081111 010000 INFO event blk_1\n081111 010001 INFO event blk_2\n", encoding="utf-8")
    rows = [{"block_id": "blk_1", "previous_raw_log_lines": ["081111 010000 INFO event blk_1"]}]
    retry.verify_and_load_evidence(rows, raw)
    assert rows[0]["log_lines"] == ["081111 010000 INFO event blk_1"]
    mismatch = [{"block_id": "blk_1", "previous_raw_log_lines": ["different"]}]
    with pytest.raises(ValueError, match="differs"):
        retry.verify_and_load_evidence(mismatch, raw)


class FakeAnalyzer:
    def __init__(self, diagnostic_sink, raw_response_sink):
        self.diagnostic_sink = diagnostic_sink
        self.raw_response_sink = raw_response_sink
        self.calls = 0

    def explain_redacted_block(self, *, evidence, prediction, anomaly_score):
        self.calls += 1
        assert "blk_1" not in "\n".join(evidence.lines)
        assert "10.20.30.40" not in "\n".join(evidence.lines)
        assert "/user/alice" not in "\n".join(evidence.lines)
        assert "dn.example.net" not in "\n".join(evidence.lines)
        record = {
            "attempt_id": f"attempt-{self.calls}",
            "model": "qwen3:4b",
            "raw_response": '{"summary":"ok"}',
            "done_reason": "stop",
            "prompt_eval_count": 8,
            "eval_count": 4,
            "eval_duration_ns": 100,
            "status": "success",
            "original_error": "server echoed private body",
        }
        self.diagnostic_sink({key: value for key, value in record.items() if key != "raw_response"})
        if self.raw_response_sink:
            self.raw_response_sink(record)
        return {
            "summary": "Saw blk_1 at 10.20.30.40, dn.example.net, /user/alice/data; PRIVATE MODEL TEXT",
            "possible_causes": ["Contact 10.20.30.40 at dn.example.net"],
            "recommendations": ["Inspect /user/alice/data"],
            "limitations": [], "confidence": "düşük", "model_confidence": "düşük",
            "block_id": evidence.public_block_id,
            "evidence": list(evidence.lines[:1]),
        }


def _row():
    return {
        "block_id": "blk_1", "model_prediction": 1, "anomaly_score": 0.9,
        "ground_truth_label": 1, "previous_status": "error",
        "previous_error_type": "ExplanationValidationError", "previous_error": "PRIVATE OLD ERROR",
        "previous_attempt_count": 2, "raw_log_line_count": 1,
        "log_lines": ["INFO evidence blk_1 from 10.20.30.40 /user/alice/data/file at dn.example.net"],
    }


def test_runner_persists_per_attempt_diagnostics_without_copying_evidence(tmp_path):
    output = tmp_path / "retry"
    summary = retry.run_retry_batch(
        [_row()], output,
        analyzer_factory=lambda diagnostic_sink, raw_sink: FakeAnalyzer(diagnostic_sink, raw_sink),
        acl_setup=_test_acl_setup,
        store_raw_responses=True,
    )
    files = sorted((output / "raw_responses").glob("*.json"))
    assert len(files) == 2
    raw = json.loads(files[0].read_text(encoding="utf-8"))
    assert raw["raw_response"] == '{"summary":"ok"}'
    assert "original_error" not in raw
    assert raw["attempt_ordinal"] in (1, 2)
    assert summary["attempt_count"] == 2
    assert all("blk_" not in path.name for path in files)
    result = json.loads((output / "retry_results.json").read_text(encoding="utf-8"))[0]
    assert result["status"] == "success"
    assert result["latest_explanation"]["evidence_count"] == 1
    assert "evidence" not in result["latest_explanation"]
    assert "raw_response" not in result["attempts"][0]
    assert "content" not in result["attempts"][0]
    assert "original_error" not in result["attempts"][0]
    assert result["previous_error"] is None
    assert result["latest_explanation"]["privacy_redaction_applied"] is True
    serialized = json.dumps({"latest": result["latest_explanation"], "attempts": result["attempts"]})
    for secret in ("10.20.30.40", "/user/alice", "dn.example.net", "PRIVATE OLD ERROR"):
        assert secret not in serialized
    csv_result = next(csv.DictReader((output / "retry_results.csv").open(encoding="utf-8", newline="")))
    assert csv_result["previous_error"] == ""
    assert "10.20.30.40" not in csv_result["latest_explanation"]
    assert "10.20.30.40" not in csv_result["latest_explanation"]


def test_raw_archive_is_disabled_by_default_and_summaries_strip_sensitive_fields(tmp_path):
    output = tmp_path / "retry-no-raw"
    retry.run_retry_batch(
        [_row()], output,
        analyzer_factory=lambda diagnostic_sink, raw_sink: FakeAnalyzer(diagnostic_sink, raw_sink),
        acl_setup=lambda _path: pytest.fail("ACL setup must not run when archive is disabled"),
    )
    assert not (output / "raw_responses").exists()
    result = json.loads((output / "retry_results.json").read_text(encoding="utf-8"))[0]
    assert all(not ({"raw_response", "content", "original_error"} & set(item)) for item in result["attempts"])
    assert json.loads((output / "retry_summary.json").read_text(encoding="utf-8"))["raw_response_storage"] == "disabled"


def test_redaction_failure_stops_before_output_or_analyzer_call(tmp_path, monkeypatch):
    class FailingRedactor:
        def redact_batch(self, *_args, **_kwargs):
            raise ValueError("redaction failed")

    created = []
    monkeypatch.setattr(retry, "EvidenceRedactor", FailingRedactor)
    output = tmp_path / "retry-redaction-fail"
    with pytest.raises(ValueError, match="redaction failed"):
        retry.run_retry_batch(
            [_row()], output,
            analyzer_factory=lambda *_args: created.append(True),
        )
    assert created == []
    assert not output.exists()


def test_runner_refuses_existing_output_directory(tmp_path):
    output = tmp_path / "retry"
    output.mkdir()
    with pytest.raises(FileExistsError):
        retry.run_retry_batch([_row()], output, acl_setup=_test_acl_setup)


def test_diagnostic_write_failure_is_not_counted_as_generation_success(tmp_path, monkeypatch):
    output = tmp_path / "retry"
    original = retry._write_json_atomic

    def fail_only_raw(path, value):
        if path.parent.name == "raw_responses":
            raise OSError("disk unavailable")
        original(path, value)

    monkeypatch.setattr(retry, "_write_json_atomic", fail_only_raw)
    with pytest.raises(retry.DiagnosticPersistenceError):
        retry.run_retry_batch(
            [_row()], output,
            analyzer_factory=lambda diagnostic_sink, raw_sink: FakeAnalyzer(diagnostic_sink, raw_sink),
            acl_setup=_test_acl_setup,
            store_raw_responses=True,
        )
    result = json.loads((output / "retry_results.json").read_text(encoding="utf-8"))[0]
    assert result["status"] == "diagnostic_persistence_error"
    assert result["valid_explanation_count"] == 0


def test_finalizer_adds_error_categories_metadata_and_validation_location(tmp_path):
    output = tmp_path / "retry"
    raw_dir = output / "raw_responses"
    raw_dir.mkdir(parents=True)
    record = {
        "attempt_id": "attempt-1", "block_id": "blk_1", "status": "error",
        "error_kind": "json_parse", "error_type": "JSONDecodeError",
        "error_message": "unterminated string", "done_reason": "length",
        "prompt_eval_count": 100, "eval_count": 512,
        "generation_duration_seconds": 12.5, "request_duration_seconds": 15.0,
        "json_error_line": 4, "json_error_column": 9, "json_error_position": 31,
        "raw_response": "partial",
    }
    (raw_dir / "attempt.json").write_text(json.dumps(record), encoding="utf-8")
    (output / "retry_results.json").write_text(json.dumps([{
        "block_id": "blk_1", "model_prediction": 1, "anomaly_score": 0.9,
        "ground_truth_label": 1, "previous_status": "error",
        "previous_error_type": "ExplanationValidationError", "previous_error": "old parse error",
        "previous_attempt_count": 2, "retry_attempt_count": 1,
        "status": "error", "valid_explanation_count": 0, "latest_explanation": None,
        "attempts": [{"attempt_id": "attempt-1", "attempt_ordinal": 1,
                      "generation_status": "error", "error_type": "ExplanationValidationError",
                      "raw_response_file": "raw_responses/attempt.json"}],
    }]), encoding="utf-8")
    (output / "retry_summary.json").write_text(json.dumps({
        "started_at_utc": "2026-01-01T00:00:00+00:00", "elapsed_seconds": 15,
        "target_block_count": 1, "completed_block_count": 1,
        "retry_successful_blocks": 0, "retry_failed_blocks": 1,
        "first_batch_successful_blocks_preserved": 10,
        "updated_unique_successful_blocks_out_of_20": 10,
        "attempt_count": 1, "expected_attempts_per_block": 2,
    }), encoding="utf-8")

    summary = retry.finalize_existing_outputs(output)
    result = json.loads((output / "retry_results.json").read_text(encoding="utf-8"))[0]
    attempt = result["attempts"][0]
    assert summary["error_category_counts"] == {"json_parse:JSONDecodeError": 1}
    assert summary["ollama_done_reason_counts"] == {"length": 1}
    assert summary["total_eval_count"] == 512
    assert attempt["exception_class"] == "ExplanationValidationError"
    assert attempt["error_type"] == "JSONDecodeError"
    assert attempt["error_message"] == "LLM attempt failed; details omitted."
    assert "unterminated string" not in json.dumps(result)
    assert result["previous_error"] is None
    assert attempt["json_error_type"] == "JSONDecodeError"
    assert attempt["json_error_line"] == 4
    assert "satır 4, sütun 9, konum 31" in (output / "retry_evaluation_report.md").read_text(encoding="utf-8")


def _valid_acl_payload(user_sid="S-1-5-21-100-200-300-1001"):
    expected = {user_sid, "S-1-5-18", "S-1-5-32-544"}
    rules = [
        {"sid": sid, "access_type": "Allow", "rights": retry._FULL_CONTROL_MASK,
         "inherited": False, "inheritance_flags": "ContainerInherit, ObjectInherit"}
        for sid in sorted(expected)
    ]
    return {"current_user_sid": user_sid, "full_control_mask": retry._FULL_CONTROL_MASK,
            "items": [{"relative": ".", "is_directory": True, "protected": True,
                       "owner_sid": user_sid, "rules": rules}]}


def test_acl_payload_requires_expected_sids_full_control_and_protected_inheritance():
    retry._validate_raw_response_acl_payload(_valid_acl_payload())

    denied = _valid_acl_payload()
    denied["items"][0]["rules"][0]["access_type"] = "Deny"
    with pytest.raises(RuntimeError, match="ACL verification failed"):
        retry._validate_raw_response_acl_payload(denied)

    weak = _valid_acl_payload()
    weak["items"][0]["rules"][0]["rights"] = 1179817
    with pytest.raises(RuntimeError, match="ACL verification failed"):
        retry._validate_raw_response_acl_payload(weak)

    inherited = _valid_acl_payload()
    inherited["items"][0]["protected"] = False
    with pytest.raises(RuntimeError, match="ACL verification failed"):
        retry._validate_raw_response_acl_payload(inherited)


def test_acl_payload_rejects_unexpected_principal_and_unverified_child():
    unexpected = _valid_acl_payload()
    unexpected["items"][0]["rules"][0]["sid"] = "S-1-5-32-545"
    with pytest.raises(RuntimeError, match="ACL verification failed"):
        retry._validate_raw_response_acl_payload(unexpected)

    child = _valid_acl_payload()
    child_rules = [dict(rule, inherited=True, inheritance_flags="None") for rule in child["items"][0]["rules"]]
    child["items"].append({"relative": "nested.txt", "is_directory": False, "protected": False,
                           "owner_sid": child["current_user_sid"], "rules": child_rules})
    child["items"][1]["rules"][0]["inherited"] = False
    with pytest.raises(RuntimeError, match="ACL verification failed"):
        retry._validate_raw_response_acl_payload(child)


def test_acl_output_decode_failure_fails_closed(monkeypatch, tmp_path):
    class Completed:
        returncode = 0
        stdout = b"\xff"

    monkeypatch.setattr(retry.os, "name", "nt")
    monkeypatch.setattr(retry.subprocess, "run", lambda *_a, **_k: Completed())
    with pytest.raises(RuntimeError, match="could not be read"):
        retry.secure_raw_response_directory(tmp_path / "raw")


def test_acl_command_failure_fails_closed(monkeypatch, tmp_path):
    class Completed:
        returncode = 1
        stdout = b""

    monkeypatch.setattr(retry.subprocess, "run", lambda *_a, **_k: Completed())
    with pytest.raises(RuntimeError, match="operation failed"):
        retry.secure_raw_response_directory(tmp_path / "raw")


def test_non_windows_acl_setup_fails_closed(monkeypatch, tmp_path):
    monkeypatch.setattr(retry.os, "name", "posix")
    with pytest.raises(RuntimeError, match="only for Windows"):
        retry.secure_raw_response_directory(tmp_path / "raw")


@pytest.mark.skipif(os.name != "nt", reason="Requires Windows security descriptor APIs")
def test_real_windows_acl_is_applied_and_inherited_by_descendants(tmp_path):
    raw_dir = tmp_path / "acl verification"
    created = retry.secure_raw_response_directory(raw_dir)
    expected = {created["current_user_sid"], "S-1-5-18", "S-1-5-32-544"}
    assert raw_dir.is_dir()
    assert created["items"][0]["protected"] is True
    assert {rule["sid"] for rule in created["items"][0]["rules"]} == expected

    child_dir = raw_dir / "nested"
    child_dir.mkdir()
    child_file = child_dir / "probe.json"
    child_file.write_text("{}", encoding="utf-8")
    verified = retry.secure_raw_response_directory(raw_dir)
    assert {item["relative"] for item in verified["items"]} == {".", "nested", "nested\\probe.json"}
    for item in verified["items"][1:]:
        assert item["protected"] is False
        assert {rule["sid"] for rule in item["rules"]} == expected
        assert all(rule["inherited"] is True for rule in item["rules"])


def test_acl_setup_failure_precedes_any_raw_response_directory_or_file(tmp_path):
    output = tmp_path / "acl-failure"
    calls = []

    def fail_acl(path):
        calls.append(path)
        raise RuntimeError("ACL unavailable")

    with pytest.raises(RuntimeError, match="ACL unavailable"):
        retry.run_retry_batch(
            [_row()], output,
            analyzer_factory=lambda *_args: pytest.fail("Analyzer must not be created"),
            acl_setup=fail_acl,
            store_raw_responses=True,
        )
    assert calls == [output / "raw_responses"]
    assert not (output / "raw_responses").exists()
