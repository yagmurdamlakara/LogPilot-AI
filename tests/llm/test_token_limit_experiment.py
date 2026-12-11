import json
import csv
import hashlib
import os
import subprocess
from contextlib import contextmanager
from pathlib import Path
from datetime import datetime, timezone

import pytest

from scripts import run_token_limit_experiment as experiment


# The real NTFS DACL policy is exercised against real Windows ACLs in
# test_token_limit_ntfs_acl.py. Unit tests here run on inherited tmp_path ACLs,
# so they replace only the ACL probe and record that the gate invoked it.
_REAL_VERIFY_WINDOWS_PREPARED_ACL = experiment._verify_windows_prepared_acl


@pytest.fixture(autouse=True)
def hermetic_prepared_acl(monkeypatch):
    calls = []
    monkeypatch.setattr(
        experiment, "_verify_windows_prepared_acl",
        lambda root, preparation_id, extra=(): calls.append((root, preparation_id, tuple(extra))),
    )
    return calls


def _test_acl_setup(path: Path) -> None:
    path.mkdir()


def _row():
    return {
        "block_id": "blk_test",
        "model_prediction": 1,
        "anomaly_score": 0.91,
        "ground_truth_label": 1,
        "log_lines": ["INFO test evidence blk_test 10.20.30.40 /user/alice/data at dn.example.net"],
    }


def _baseline():
    return {"blk_test": [
        {"attempt_ordinal": "1", "json_parse_status": "FAIL", "done_reason": "length", "eval_count": "512", "generation_duration_seconds": "10", "request_duration_seconds": "12"},
        {"attempt_ordinal": "2", "json_parse_status": "FAIL", "done_reason": "length", "eval_count": "512", "generation_duration_seconds": "10", "request_duration_seconds": "12"},
    ]}


def _prior_comparison(tmp_path):
    path = tmp_path / "prior_comparison.csv"
    path.write_text(
        "group,done_reason,json_parse_status\nretry_success,length,PASS\n",
        encoding="utf-8",
    )
    return path


def _complete_summary():
    return {
        "target_block_ids": ["blk_synthetic"], "target_block_count": 1,
        "completed_block_count": 1, "attempts_recorded": 2,
        "attempts_expected": 2, "valid_block_count": 1,
    }


def _write_staged_outputs(output_dir, summary=None):
    summary = _complete_summary() if summary is None else summary
    (output_dir / "experiment_results.json").write_text(
        json.dumps([{"block_id": "blk_synthetic", "status": "success"}]),
        encoding="utf-8",
    )
    (output_dir / "experiment_results.csv").write_text("block_id,status\nsynthetic,success\n", encoding="utf-8")
    (output_dir / "comparison_512_vs_1024.csv").write_text("block_id\nsynthetic\n", encoding="utf-8")
    (output_dir / "experiment_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (output_dir / "experiment_report.md").write_text("synthetic report\n", encoding="utf-8")
    return summary


def _prepare_cli_inputs(tmp_path):
    evaluation_root = tmp_path / "evaluation-root"
    restricted = evaluation_root / "Restricted"
    inputs = restricted / "Inputs"
    provenance = restricted / "Provenance"
    inputs.mkdir(parents=True)
    provenance.mkdir()
    block_file = inputs / "block_ids.txt"
    block_file.write_text("blk_101\n", encoding="utf-8")
    sources = experiment._restricted_source_paths(restricted)
    for role, path in sources.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("synthetic source", encoding="utf-8")
    sources["raw_log"].write_text("synthetic log evidence", encoding="utf-8")
    _write_test_preparation_package(restricted, block_file)
    return evaluation_root, restricted, inputs, provenance, block_file


def _write_test_preparation_package(restricted, block_file):
    inputs = restricted / "Inputs"
    sources = experiment._restricted_source_paths(restricted)
    hashed_sources = {
        role: path for role, path in sources.items() if role != "prior_success_failure_comparison"
    }
    input_paths = {"block_ids.txt": block_file, **{path.name: path for path in sources.values()}}
    prep_id = "a" * 32
    manifest = {
        "preparation_id": prep_id,
        "schema_version": 1,
        "status": "READY_TO_COMMIT",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in hashed_sources.values()},
        "source_sizes_bytes": {path.name: path.stat().st_size for path in hashed_sources.values()},
        # The gate compares these with the code that runs, so they are real.
        "code_sha256": experiment.current_code_hashes(),
        "raw_response_archive": {"file_count": 20, "aggregate_sha256": "1" * 64},
        "excluded_original_comparison_sha256": "2" * 64,
        "prepared_input_sha256": {
            name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in input_paths.items()
        },
        "prepared_input_sizes_bytes": {name: path.stat().st_size for name, path in input_paths.items()},
        "derivation": {
            "block_ids_rule": "Final error-status retry targets, preserving source order; UTF-8, one identifier per line.",
            "comparison_columns": ["group", "done_reason", "json_parse_status"],
            "comparison_rows": 13,
            "group_counts": {"retry_success": 7, "retry_failure": 6},
            "done_reason_counts": {"length": 7, "stop": 6},
            "parse_status_counts": {"PASS": 7, "FAIL": 6},
            "runner_filter_count": 1,
            "group_rule": "Retry final status and attempt validation status.",
            "done_reason_rule": "Archived Ollama response metadata cross-checked with retry metadata.",
            "parse_rule": "Current parser/schema/evidence-index validation against stored evidence; failure class is limited to JSON parse failures.",
            "historical_num_predict_512_verified_per_record": False,
        },
        "evidence_validation": {
            "target_count": 3, "line_counts": [30, 30, 31], "total_lines": 91,
            "exact_historical_order_match": True, "max_lines_per_target": 100,
        },
        "raw_response_archive_copied": False,
        "original_comparison_csv_copied": False,
    }
    manifest_bytes = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    manifest_path = inputs / experiment.PREPARATION_MANIFEST_NAME
    manifest_path.write_bytes(manifest_bytes)
    record = {
        "preparation_id": prep_id,
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "status": "READY",
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    record_path = restricted / "Provenance" / f"{experiment.PREPARATION_RECORD_PREFIX}{prep_id}.json"
    record_path.write_text(json.dumps(record), encoding="utf-8")
    return manifest_path, record_path


def _refresh_test_preparation_record(restricted, manifest_path, *, changes=None):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if changes:
        changes(manifest)
    raw = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    manifest_path.write_bytes(raw)
    record_path = (
        restricted / "Provenance"
        / f"{experiment.PREPARATION_RECORD_PREFIX}{manifest['preparation_id']}.json"
    )
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record["manifest_sha256"] = hashlib.sha256(raw).hexdigest()
    record_path.write_text(json.dumps(record), encoding="utf-8")
    return manifest


def _install_fake_inputs(monkeypatch, rows=None, baseline=None):
    rows = [{
        "block_id": "blk_101", "model_prediction": 1, "anomaly_score": 0.5,
        "ground_truth_label": 1, "log_lines": ["synthetic log evidence"],
    }] if rows is None else rows
    baseline = {"blk_101": []} if baseline is None else baseline
    monkeypatch.setattr(
        experiment, "load_experiment_inputs",
        lambda *_args, **_kwargs: ([dict(row) for row in rows], dict(baseline)),
    )
    monkeypatch.setattr(experiment, "_verify_evidence_without_details", lambda *_args: None)


def _install_fake_cli_run(monkeypatch):
    _install_fake_inputs(monkeypatch)

    def fake_execute(_verified, staging_dir, **_kwargs):
        return _write_staged_outputs(staging_dir)

    monkeypatch.setattr(experiment, "_execute_verified", fake_execute)


def _install_fake_analyzer(monkeypatch, created=None):
    def factory(diagnostic_sink, raw_sink):
        analyzer = FakeAnalyzer(diagnostic_sink, raw_sink)
        if created is not None:
            created.append(analyzer)
        return analyzer

    monkeypatch.setattr(experiment, "_create_analyzer", factory)


def _consumption_path(restricted, preparation_id="a" * 32):
    return restricted / "Provenance" / f"{experiment.CONSUMPTION_RECORD_PREFIX}{preparation_id}.json"


@contextmanager
def _verified_run(tmp_path, monkeypatch, rows=None, baseline=None):
    _evaluation, restricted, _inputs, _provenance, block_file = _prepare_cli_inputs(tmp_path)
    _install_fake_inputs(
        monkeypatch,
        rows=[_row()] if rows is None else rows,
        baseline=_baseline() if baseline is None else baseline,
    )
    with experiment._verified_preparation(block_file, restricted, mode="run") as verified:
        yield restricted, verified


def test_preparation_package_manifest_and_ready_record_match_snapshot(tmp_path):
    _evaluation, restricted, _inputs, _provenance, block_file = _prepare_cli_inputs(tmp_path)
    with experiment._snapshot_restricted_inputs(block_file, restricted) as (paths, hashes):
        preparation_id, manifest_hash = experiment._validate_preparation_snapshot(
            paths, hashes, restricted_root=restricted,
        )
        assert preparation_id == "a" * 32
        assert manifest_hash == hashes["preparation_manifest"]
        expected_roles = {
            "block_id_file",
            *experiment._restricted_source_paths(restricted),
            "preparation_manifest",
            "preparation_record",
        }
        assert set(paths) == expected_roles
        expected_input_names = {
            "block_ids.txt",
            *(path.name for path in experiment._restricted_source_paths(restricted).values()),
        }
        assert expected_input_names == experiment.PREPARED_INPUT_NAMES


@pytest.mark.parametrize(
    "mutate",
    [
        lambda manifest: manifest["prepared_input_sha256"].pop("HDFS.log"),
        lambda manifest: manifest["prepared_input_sha256"].update({"unexpected.bin": "0" * 64}),
        lambda manifest: manifest["prepared_input_sha256"].update({"HDFS.log": "bad-hash"}),
        lambda manifest: manifest.update({"schema_version": 2}),
        lambda manifest: manifest.update({"status": "INVALID"}),
        lambda manifest: manifest["derivation"].update({"unlisted": "synthetic"}),
    ],
    ids=["missing-input", "extra-input", "bad-hash", "bad-schema", "invalid-state", "nested-extra"],
)
def test_preparation_manifest_failures_reject_before_runner(tmp_path, mutate):
    _evaluation, restricted, inputs, _provenance, block_file = _prepare_cli_inputs(tmp_path)
    manifest_path = inputs / experiment.PREPARATION_MANIFEST_NAME
    _refresh_test_preparation_record(restricted, manifest_path, changes=mutate)
    with experiment._snapshot_restricted_inputs(block_file, restricted) as (paths, hashes):
        with pytest.raises(ValueError, match="Preparation"):
            experiment._validate_preparation_snapshot(paths, hashes, restricted_root=restricted)


@pytest.mark.parametrize("record_change", ["missing", "invalid", "identity", "hash"])
def test_preparation_ready_record_failures_are_rejected(tmp_path, record_change):
    _evaluation, restricted, inputs, provenance, block_file = _prepare_cli_inputs(tmp_path)
    manifest = json.loads((inputs / experiment.PREPARATION_MANIFEST_NAME).read_text(encoding="utf-8"))
    record_path = provenance / f"{experiment.PREPARATION_RECORD_PREFIX}{manifest['preparation_id']}.json"
    if record_change == "missing":
        record_path.unlink()
    else:
        record = json.loads(record_path.read_text(encoding="utf-8"))
        if record_change == "invalid":
            record["status"] = "INVALID"
        elif record_change == "identity":
            record["preparation_id"] = "b" * 32
        else:
            record["manifest_sha256"] = "0" * 64
        record_path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="Preparation|Restricted path validation failed"):
        with experiment._snapshot_restricted_inputs(block_file, restricted) as (paths, hashes):
            experiment._validate_preparation_snapshot(paths, hashes, restricted_root=restricted)


def test_preparation_cli_requires_package_block_ids_path(tmp_path):
    _evaluation, restricted, inputs, _provenance, _block_file = _prepare_cli_inputs(tmp_path)
    alternate = inputs / "alternate_ids.txt"
    alternate.write_text("blk_101\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Block ID input must be the prepared package"):
        with experiment._snapshot_restricted_inputs(alternate, restricted):
            pytest.fail("An external block ID path must be rejected before snapshotting")


def test_preparation_snapshot_rejects_single_byte_input_tampering(tmp_path):
    _evaluation, restricted, inputs, _provenance, block_file = _prepare_cli_inputs(tmp_path)
    target = inputs / "selected_blocks.csv"
    target.write_bytes(target.read_bytes() + b"x")
    with experiment._snapshot_restricted_inputs(block_file, restricted) as (paths, hashes):
        with pytest.raises(ValueError, match="hash or size"):
            experiment._validate_preparation_snapshot(paths, hashes, restricted_root=restricted)


def test_invalid_preparation_package_stops_cli_before_runner(tmp_path, monkeypatch, capsys):
    _evaluation, restricted, inputs, _provenance, block_file = _prepare_cli_inputs(tmp_path)
    manifest_path = inputs / experiment.PREPARATION_MANIFEST_NAME
    _refresh_test_preparation_record(
        restricted, manifest_path,
        changes=lambda manifest: manifest["prepared_input_sha256"].update({"selected_blocks.csv": "0" * 64}),
    )
    monkeypatch.setattr(experiment, "_execute_verified", lambda *_a, **_k: pytest.fail("runner must not be called"))
    with pytest.raises(ValueError, match="hash or size"):
        with experiment._verified_preparation(block_file, restricted, mode="run"):
            pytest.fail("An invalid package must not be released by the gate")
    status = experiment.main([
        "--evaluation-root", str(_evaluation), "--block-id-file", str(block_file),
    ])
    assert status == 2
    assert "ValueError" in capsys.readouterr().err
    assert not (restricted / "TokenLimitExperiment").exists()
    assert not _consumption_path(restricted).exists()


class FakeAnalyzer:
    def __init__(self, diagnostic_sink, raw_response_sink):
        self.diagnostic_sink = diagnostic_sink
        self.raw_response_sink = raw_response_sink
        self.calls = 0

    def explain_redacted_block(self, *, evidence, prediction, anomaly_score):
        self.calls += 1
        redacted_lines = "\n".join(evidence.lines)
        for secret in ("blk_test", "10.20.30.40", "/user/alice", "dn.example.net"):
            assert secret not in redacted_lines
        record = {
            "attempt_id": f"attempt-{self.calls}",
            "model": "qwen3:4b",
            "status": "success",
            "raw_response": '{"summary":"valid"}',
            "done_reason": "length" if self.calls == 1 else "stop",
            "prompt_eval_count": 100,
            "eval_count": 512 if self.calls == 1 else 300,
            "generation_duration_seconds": 2.0,
            "request_duration_seconds": 3.0,
            "original_error": "server echoed private body",
        }
        self.diagnostic_sink({key: value for key, value in record.items() if key != "raw_response"})
        if self.raw_response_sink:
            self.raw_response_sink(record)
        return {
            "summary": "Saw blk_test at 10.20.30.40, dn.example.net, /user/alice/data; PRIVATE TOKEN TEXT",
            "possible_causes": ["Contact 10.20.30.40 at dn.example.net"],
            "recommendations": ["Inspect /user/alice/data"],
            "limitations": [], "confidence": "düşük", "model_confidence": "düşük",
            "block_id": evidence.public_block_id,
            "evidence": list(evidence.lines),
        }


def test_runner_records_two_attempts_in_temp_output_and_preserves_diagnostics(tmp_path, monkeypatch):
    _install_fake_analyzer(monkeypatch)
    monkeypatch.setattr(experiment, "secure_raw_response_directory", _test_acl_setup)
    with _verified_run(tmp_path, monkeypatch) as (restricted, verified):
        output = restricted / "token_limit"
        summary = experiment._execute_verified(verified, output, store_raw_responses=True)
        row = verified.rows[0]
    raw_files = sorted((output / "raw_responses").glob("*.json"))
    assert len(raw_files) == 2
    raw = [json.loads(path.read_text(encoding="utf-8")) for path in raw_files]
    assert all(record["num_predict"] == 1024 for record in raw)
    assert all("original_error" not in record for record in raw)
    assert {record["done_reason"] for record in raw} == {"length", "stop"}
    assert summary["num_predict_baseline"] == 512
    assert summary["num_predict_experiment"] == 1024
    assert summary["attempts_recorded"] == 2
    assert summary["baseline_512_request_duration_seconds"] == 24.0
    assert summary["experiment_1024_request_duration_seconds"] == 6.0
    assert summary["request_duration_delta_seconds"] == -18.0
    assert summary["experiment_length_response_count"] == 1
    assert summary["experiment_length_valid_response_count"] == 1
    results = json.loads((output / "experiment_results.json").read_text(encoding="utf-8"))
    assert results[0]["status"] == "success"
    assert "log_lines" in row, "the gate-issued rows must not be mutated by a run"
    assert results[0]["explanations"][0]["privacy_redaction_applied"] is True
    result_text = json.dumps(results[0]["explanations"])
    for secret in ("10.20.30.40", "/user/alice", "dn.example.net"):
        assert secret not in result_text
    with (output / "experiment_results.csv").open(encoding="utf-8", newline="") as stream:
        csv_result = next(csv.DictReader(stream))
    assert "10.20.30.40" not in csv_result["explanations"]
    assert len(results[0]["attempts"]) == 2
    assert all(not ({"raw_response", "content", "original_error"} & set(item)) for item in results[0]["attempts"])
    assert "evidence" not in results[0]["explanations"][0]
    comparison = (output / "comparison_512_vs_1024.csv").read_text(encoding="utf-8")
    assert "baseline_num_predict,experiment_num_predict" in comparison
    assert (output / "experiment_report.md").is_file()


def test_token_limit_raw_archive_disabled_by_default(tmp_path, monkeypatch):
    _install_fake_analyzer(monkeypatch)
    monkeypatch.setattr(
        experiment, "secure_raw_response_directory",
        lambda _path: pytest.fail("ACL setup must not run when archive is disabled"),
    )
    with _verified_run(tmp_path, monkeypatch) as (restricted, verified):
        output = restricted / "token-limit-no-raw"
        summary = experiment._execute_verified(verified, output)
    assert not (output / "raw_responses").exists()
    results = json.loads((output / "experiment_results.json").read_text(encoding="utf-8"))
    assert all(not ({"raw_response", "content", "original_error"} & set(item)) for item in results[0]["attempts"])
    assert summary["raw_response_storage"] == "disabled"


def test_token_limit_redaction_failure_stops_before_output_or_analyzer_call(tmp_path, monkeypatch):
    class FailingRedactor:
        def redact_batch(self, *_args, **_kwargs):
            raise ValueError("redaction failed")

    created = []
    monkeypatch.setattr(experiment, "EvidenceRedactor", FailingRedactor)
    _install_fake_analyzer(monkeypatch, created)
    with _verified_run(tmp_path, monkeypatch) as (restricted, verified):
        output = restricted / "token-limit-redaction-fail"
        with pytest.raises(ValueError, match="redaction failed") as error:
            experiment._execute_verified(verified, output)
    assert created == []
    assert not output.exists()


def test_token_limit_acl_failure_stops_before_analyzer_or_raw_file(tmp_path, monkeypatch):
    calls = []

    def fail_acl(path):
        calls.append(path)
        raise RuntimeError("ACL unavailable")

    monkeypatch.setattr(experiment, "secure_raw_response_directory", fail_acl)
    monkeypatch.setattr(
        experiment, "_create_analyzer",
        lambda *_args: pytest.fail("Analyzer must not be created"),
    )
    with _verified_run(tmp_path, monkeypatch) as (restricted, verified):
        output = restricted / "token-limit-acl-fail"
        with pytest.raises(RuntimeError, match="ACL unavailable"):
            experiment._execute_verified(verified, output, store_raw_responses=True)
    assert calls == [output / "raw_responses"]
    assert not (output / "raw_responses").exists()


def test_runner_refuses_to_overwrite_existing_output(tmp_path, monkeypatch):
    monkeypatch.setattr(
        experiment, "_create_analyzer",
        lambda *_args: pytest.fail("Analyzer must not be created"),
    )
    with _verified_run(tmp_path, monkeypatch) as (restricted, verified):
        output = restricted / "token_limit"
        output.mkdir()
        with pytest.raises(FileExistsError):
            experiment._execute_verified(verified, output)


def _synthetic_selection_inputs(block_ids):
    rows = []
    retries = []
    diagnostics = []
    for index, block_id in enumerate(block_ids):
        rows.append({
            "block_id": block_id,
            "model_prediction": index % 2,
            "anomaly_score": 0.25 + index,
            "ground_truth_label": index % 2,
            "raw_log_line_count": 1,
            "previous_raw_log_lines": ["synthetic evidence"],
        })
        retries.append({
            "block_id": block_id,
            "status": "error",
            "model_prediction": index % 2,
            "anomaly_score": 0.25 + index,
        })
        for attempt in range(1, experiment.REQUIRED_ATTEMPTS + 1):
            diagnostics.append({"block_id": block_id, "attempt_ordinal": str(attempt)})
    return rows, retries, diagnostics


def test_block_id_cli_argument_is_required():
    with pytest.raises(SystemExit) as error:
        experiment.main([])
    assert error.value.code == 2


def test_synthetic_block_id_file_selects_matching_records_in_requested_order(tmp_path):
    block_file = tmp_path / "synthetic_ids.txt"
    block_file.write_text("blk_101\nblk_202\n", encoding="utf-8")
    requested = experiment._read_block_ids(block_file)
    rows, retries, diagnostics = _synthetic_selection_inputs(requested)

    selected, baseline = experiment._select_experiment_inputs(
        requested, rows, retries, diagnostics,
    )

    assert [row["block_id"] for row in selected] == requested
    assert set(baseline) == set(requested)
    assert all(len(records) == experiment.REQUIRED_ATTEMPTS for records in baseline.values())


@pytest.mark.parametrize("content", ["", "\n", "blk_101\nblk_101\n"])
def test_block_id_file_rejects_empty_or_duplicate_entries(tmp_path, content):
    block_file = tmp_path / "synthetic_ids.txt"
    block_file.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):
        experiment._read_block_ids(block_file)


def test_requested_id_missing_from_feature_label_sources_is_rejected():
    requested = ["blk_303"]
    rows, retries, diagnostics = _synthetic_selection_inputs(["blk_101"])
    with pytest.raises(ValueError, match="missing or duplicated"):
        experiment._select_experiment_inputs(requested, rows, retries, diagnostics)


def test_restricted_path_guard_rejects_external_input(tmp_path):
    restricted = tmp_path / "Restricted"
    restricted.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("blk_101\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Restricted path validation failed"):
        experiment._resolve_under_root(outside, restricted, must_exist=True)


def test_provenance_hash_and_record_exclude_block_id_values(tmp_path):
    block_file = tmp_path / "synthetic_ids.txt"
    block_file.write_text("blk_101\nblk_202\n", encoding="utf-8")
    expected_hash = hashlib.sha256(block_file.read_bytes()).hexdigest()
    provenance_dir = tmp_path / "Provenance"
    provenance_dir.mkdir()
    hashes = {"block_id_file": expected_hash}
    hashes.update({key: "0" * 64 for key in experiment._restricted_source_paths(tmp_path)})
    hashes.update({"preparation_manifest": "1" * 64, "preparation_record": "2" * 64})
    record = experiment._build_provenance_record(
        "a" * 32,
        hashes,
        status="complete",
        preparation_id="3" * 32,
        preparation_manifest_sha256="1" * 64,
    )
    # A complete record must bind its output artifacts.
    with pytest.raises(ValueError, match="artifact manifest"):
        experiment._write_provenance_record(record, provenance_dir, _test_allowed_root=tmp_path)
    record["artifacts"] = {
        "schema_version": experiment.ARTIFACT_MANIFEST_SCHEMA, "role": "source",
        "directory": "synthetic-run",
        "files": {name: "4" * 64 for name in experiment.OUTPUT_ARTIFACT_FILES},
    }

    path = experiment._write_provenance_record(
        record, provenance_dir, _test_allowed_root=tmp_path,
    )
    serialized = path.read_text(encoding="utf-8")

    assert record["input_sha256"]["block_id_file"] == expected_hash
    assert "blk_101" not in serialized and "blk_202" not in serialized
    assert "model_digest" in serialized and "UNKNOWN" in serialized
    assert "runtime" in record and "experiment_config" in record


def test_provenance_writer_rejects_block_id_fields(tmp_path):
    provenance_dir = tmp_path / "Provenance"
    provenance_dir.mkdir()
    record = experiment._build_provenance_record("b" * 32, {}, status="failed")
    record["target_block_ids"] = ["blk_101"]

    with pytest.raises(ValueError, match="allowlist"):
        experiment._write_provenance_record(
            record, provenance_dir, _test_allowed_root=tmp_path,
        )
    assert list(provenance_dir.iterdir()) == []


def test_provenance_atomic_replace_failure_preserves_previous_record(tmp_path, monkeypatch):
    provenance_dir = tmp_path / "Provenance"
    provenance_dir.mkdir()
    record = experiment._build_provenance_record("d" * 32, {}, status="failed")
    target = experiment._write_provenance_record(
        record, provenance_dir, _test_allowed_root=tmp_path,
    )
    original = target.read_bytes()
    updated = dict(record)
    updated["error_category"] = "experiment_failure"

    def fail_replace(_self, _target):
        raise OSError("synthetic replace failure")

    monkeypatch.setattr(Path, "replace", fail_replace)
    with pytest.raises(OSError):
        experiment._write_provenance_record(
            updated, provenance_dir, _test_allowed_root=tmp_path, record_path=target,
        )
    assert target.read_bytes() == original
    assert list(provenance_dir.glob("*.tmp")) == []


@pytest.mark.parametrize(
    ("container", "field", "value"),
    [
        ("experiment_config", "unexpected", "synthetic-only"),
        ("runtime", "raw_evidence", "synthetic-only"),
        ("input_sha256", "blk_909", "0" * 64),
    ],
)
def test_provenance_nested_allowlists_reject_unexpected_fields(tmp_path, container, field, value):
    provenance_dir = tmp_path / "Provenance"
    provenance_dir.mkdir(exist_ok=True)
    record = experiment._build_provenance_record("c" * 32, {}, status="failed")
    record[container][field] = value

    with pytest.raises(ValueError):
        experiment._write_provenance_record(
            record, provenance_dir, _test_allowed_root=tmp_path,
        )
    assert list(provenance_dir.iterdir()) == []


@pytest.mark.parametrize(
    ("container", "field", "value"),
    [
        ("experiment_config", "temperature", "not-a-number"),
        ("runtime", "platform", ["synthetic"]),
        ("input_sha256", "block_id_file", ["not-a-digest"]),
    ],
)
def test_provenance_nested_allowlists_reject_invalid_value_types(tmp_path, container, field, value):
    provenance_dir = tmp_path / "Provenance"
    provenance_dir.mkdir(exist_ok=True)
    record = experiment._build_provenance_record("e" * 32, {}, status="failed")
    record[container][field] = value

    with pytest.raises(ValueError):
        experiment._write_provenance_record(
            record, provenance_dir, _test_allowed_root=tmp_path,
        )
    assert list(provenance_dir.iterdir()) == []


def test_snapshot_hash_matches_consumed_bytes_and_snapshot_is_stable(tmp_path):
    restricted = tmp_path.resolve() / "Restricted"
    restricted.mkdir()
    source = restricted / "input.bin"
    original = b"synthetic-input-" * 200000
    source.write_bytes(original)
    snapshot_path = None

    with experiment._snapshot_files({"synthetic_input": source}, restricted) as (paths, hashes):
        snapshot_path = paths["synthetic_input"]
        assert hashes["synthetic_input"] == hashlib.sha256(snapshot_path.read_bytes()).hexdigest()
        source.write_bytes(b"changed-after-snapshot")
        assert snapshot_path.read_bytes() == original
        experiment._verify_snapshot_hashes(paths, hashes)
        if os.name == "nt":
            # The consumed snapshot is held with FILE_SHARE_READ only: writers,
            # deleters and renamers are refused for the whole consumption window.
            with pytest.raises(PermissionError):
                snapshot_path.write_bytes(b"tampered-snapshot")
            with pytest.raises(PermissionError):
                snapshot_path.unlink()
            assert snapshot_path.read_bytes() == original
        else:
            snapshot_path.write_bytes(b"tampered-snapshot")
            with pytest.raises(ValueError, match="snapshot changed"):
                experiment._verify_snapshot_hashes(paths, hashes)
    assert snapshot_path is not None and not snapshot_path.exists()
    assert not list(restricted.glob(experiment.SNAPSHOT_DIR_PREFIX + "*"))


def test_snapshot_tampered_between_copy_and_lock_is_rejected_inside_lock(tmp_path, monkeypatch):
    restricted = tmp_path.resolve() / "Restricted"
    restricted.mkdir()
    source = restricted / "input.bin"
    source.write_bytes(b"synthetic-input")
    original_lock = experiment._lock_snapshot_files_read_only

    @contextmanager
    def tamper_then_lock(snapshot_paths):
        # Simulates a writer racing the window after hashing and before locking.
        snapshot_paths["synthetic_input"].write_bytes(b"swapped-bytes!!")
        with original_lock(snapshot_paths):
            yield

    monkeypatch.setattr(experiment, "_lock_snapshot_files_read_only", tamper_then_lock)
    with pytest.raises(ValueError, match="snapshot changed"):
        with experiment._snapshot_files({"synthetic_input": source}, restricted):
            pytest.fail("Tampered snapshot bytes must never be yielded to consumers")
    assert not list(restricted.glob(experiment.SNAPSHOT_DIR_PREFIX + "*"))


def test_snapshot_lock_rejects_hard_linked_snapshot(tmp_path):
    restricted = tmp_path.resolve() / "Restricted"
    restricted.mkdir()
    target = restricted / "snapshot.bin"
    target.write_bytes(b"synthetic")
    try:
        os.link(target, restricted / "alias.bin")
    except (OSError, NotImplementedError):
        pytest.skip("Hard link creation is unavailable in this environment.")
    if os.name != "nt":
        pytest.skip("Snapshot locking is Windows-specific.")
    with pytest.raises(ValueError, match="hard links"):
        with experiment._lock_snapshot_files_read_only({"synthetic": target}):
            pytest.fail("A hard-linked snapshot must not be consumed")


def test_snapshot_lock_does_not_mask_consumer_errors(tmp_path):
    if os.name != "nt":
        pytest.skip("Snapshot locking is Windows-specific.")
    target = tmp_path / "snapshot.bin"
    target.write_bytes(b"synthetic")

    class ConsumerError(OSError):
        pass

    with pytest.raises(ConsumerError):
        with experiment._lock_snapshot_files_read_only({"synthetic": target}):
            raise ConsumerError("consumer failure")
    target.write_bytes(b"lock released")


def test_loader_reads_requested_records_from_snapshot_paths(tmp_path, monkeypatch):
    restricted = tmp_path.resolve() / "Restricted"
    restricted.mkdir()
    paths = {"block_id_file": restricted / "ids.txt"}
    paths["block_id_file"].write_text("blk_101\n", encoding="utf-8")
    names = experiment._restricted_source_paths(restricted)
    for role in names:
        paths[role] = restricted / f"{role}.dat"
        paths[role].write_text("synthetic", encoding="utf-8")
    paths["retry_results"].write_text(json.dumps([{
        "block_id": "blk_101", "status": "error", "model_prediction": 1, "anomaly_score": 0.91,
    }]), encoding="utf-8")
    diagnostics = [
        {"block_id": "blk_101", "attempt_ordinal": "1"},
        {"block_id": "blk_101", "attempt_ordinal": "2"},
    ]
    with paths["baseline_diagnostics"].open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["block_id", "attempt_ordinal"])
        writer.writeheader()
        writer.writerows(diagnostics)
    observed = {}

    def fake_load_failed_inputs(selected, previous, predictions):
        observed["paths"] = (selected, previous, predictions)
        return [{
            "block_id": "blk_101", "model_prediction": 1, "anomaly_score": 0.91,
            "ground_truth_label": 1, "raw_log_line_count": 1,
            "previous_raw_log_lines": ["synthetic evidence"],
        }]

    monkeypatch.setattr(experiment, "load_failed_inputs", fake_load_failed_inputs)
    with experiment._snapshot_files(paths, restricted) as (snapshot_paths, _hashes):
        selected, baseline = experiment.load_experiment_inputs(
            snapshot_paths["block_id_file"], source_paths=snapshot_paths,
            restricted_root=restricted,
        )
        assert observed["paths"] == tuple(
            snapshot_paths[key] for key in ("selected_blocks", "previous_explanations", "predictions")
        )
        assert selected[0]["block_id"] == "blk_101"
        assert len(baseline["blk_101"]) == experiment.REQUIRED_ATTEMPTS


def test_cli_passes_hashed_snapshots_to_loader_evidence_and_runner(tmp_path, monkeypatch, capsys):
    restricted = tmp_path.resolve() / "Restricted"
    provenance = restricted / "Provenance"
    inputs = restricted / "Inputs"
    inputs.mkdir(parents=True)
    provenance.mkdir()
    block_file = inputs / "block_ids.txt"
    block_file.write_text("blk_101\n", encoding="utf-8")
    sources = experiment._restricted_source_paths(restricted)
    for role, source in sources.items():
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text(f"synthetic-{role}", encoding="utf-8")
    synthetic_log_line = "synthetic log evidence only"
    sources["raw_log"].write_text(synthetic_log_line, encoding="utf-8")
    _write_test_preparation_package(restricted, block_file)
    output = restricted / "synthetic-output"
    seen = {}

    def fake_loader(snapshot_id_file, *, source_paths, restricted_root=None):
        seen["loader_root"] = restricted_root
        assert snapshot_id_file == source_paths["block_id_file"]
        seen["loader_paths"] = dict(source_paths)
        row = {
            "block_id": "blk_101", "model_prediction": 1, "anomaly_score": 0.5,
            "ground_truth_label": 1, "log_lines": [],
        }
        return [row], {"blk_101": []}

    def fake_evidence(rows, raw_log):
        seen["raw_snapshot"] = raw_log
        rows[0]["log_lines"] = [raw_log.read_text(encoding="utf-8")]

    def fake_runner(verified, _output, **_kwargs):
        snapshots = verified.snapshot_paths
        seen["runner_root"] = verified.restricted_root
        seen["runner_paths"] = dict(snapshots)
        seen["runner_log_lines"] = list(verified.rows[0]["log_lines"])
        seen["snapshot_hashes"] = {
            key: experiment._sha256_file(path) for key, path in snapshots.items()
        }
        assert dict(verified.input_hashes) == seen["snapshot_hashes"]
        assert json.loads(_consumption_path(restricted).read_text(encoding="utf-8"))["status"] == "CLAIMED"
        return _write_staged_outputs(_output)

    monkeypatch.setattr(experiment, "load_experiment_inputs", fake_loader)
    monkeypatch.setattr(experiment, "verify_and_load_evidence", fake_evidence)
    monkeypatch.setattr(experiment, "_execute_verified", fake_runner)

    status = experiment.main([
        "--evaluation-root", str(tmp_path),
        "--block-id-file", str(block_file),
        "--output", str(output),
    ])

    assert status == 0
    assert seen["loader_paths"] == seen["runner_paths"]
    assert seen["loader_root"] == restricted
    assert seen["runner_root"] == restricted
    assert seen["runner_paths"]["raw_log"] == seen["raw_snapshot"]
    assert seen["runner_log_lines"] == [synthetic_log_line]
    assert seen["snapshot_hashes"]["block_id_file"] == hashlib.sha256(block_file.read_bytes()).hexdigest()
    assert all(not path.exists() for path in seen["runner_paths"].values())
    assert output.is_dir()
    captured = capsys.readouterr()
    assert "blk_101" not in captured.out and "blk_101" not in captured.err
    record_path = next(provenance.glob("token_limit_*.json"))
    assert record_path.parent == provenance
    assert record_path.parent != output
    record = json.loads(record_path.read_text(encoding="utf-8"))
    assert record["status"] == "complete"
    assert record["input_sha256"] == seen["snapshot_hashes"]
    assert record["preparation_id"] == "a" * 32
    assert record["preparation_manifest_sha256"] == seen["snapshot_hashes"]["preparation_manifest"]
    assert record["operation"] == "run" and record["source_attempt_id"] is None
    assert "blk_101" not in record_path.read_text(encoding="utf-8")
    consumption = json.loads(_consumption_path(restricted).read_text(encoding="utf-8"))
    assert consumption["status"] == "CONSUMED"
    assert consumption["attempt_id"] == record["attempt_id"]
    assert consumption["output_name"] == output.name
    assert consumption["manifest_sha256"] == record["preparation_manifest_sha256"]


def test_snapshot_detects_source_change_during_copy_and_cleans_temp_directory(tmp_path, monkeypatch):
    restricted = tmp_path.resolve() / "Restricted"
    restricted.mkdir()
    source = restricted / "input.bin"
    source.write_bytes(b"synthetic-data")
    original_signature = experiment._source_signature(source)
    signatures = iter([original_signature, (*original_signature[:-1], original_signature[-1] + 1)])
    monkeypatch.setattr(experiment, "_source_signature", lambda _path: next(signatures))

    with pytest.raises(ValueError, match="changed while"):
        with experiment._snapshot_files({"synthetic_input": source}, restricted):
            pytest.fail("A changed source must not be yielded to consumers")
    assert not list(restricted.glob(experiment.SNAPSHOT_DIR_PREFIX + "*"))


def test_path_traversal_is_rejected(tmp_path):
    restricted = tmp_path.resolve() / "Restricted"
    restricted.mkdir()
    outside = tmp_path.resolve() / "outside.txt"
    outside.write_text("synthetic", encoding="utf-8")

    with pytest.raises(ValueError, match="Restricted path validation failed"):
        experiment._resolve_under_root(restricted / ".." / outside.name, restricted, must_exist=True)


def test_symlink_escape_is_rejected_or_skipped_when_creation_is_unavailable(tmp_path):
    restricted = tmp_path.resolve() / "Restricted"
    outside = tmp_path.resolve() / "outside"
    restricted.mkdir()
    outside.mkdir()
    link = restricted / "link"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("Directory symlink creation is unavailable without elevated privileges.")

    with pytest.raises(ValueError, match="Restricted path validation failed"):
        experiment._resolve_under_root(link / "input.txt", restricted, must_exist=False)


@pytest.mark.skipif(os.name != "nt", reason="Windows junction behavior only")
def test_junction_escape_is_rejected_or_skipped_when_unavailable(tmp_path):
    restricted = tmp_path.resolve() / "Restricted"
    outside = tmp_path.resolve() / "outside"
    restricted.mkdir()
    outside.mkdir()
    junction = restricted / "junction"
    cmd = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "cmd.exe")
    # A string command line: list quoting escapes the inner quotes for the C
    # runtime, which cmd.exe does not understand.
    command = f'"{cmd}" /c mklink /J "{junction}" "{outside}"'
    result = subprocess.run(command, capture_output=True, check=False)
    if result.returncode != 0 or not junction.exists():
        pytest.skip("Junction creation is unavailable in this test environment.")
    try:
        assert junction.is_junction()
        with pytest.raises(ValueError, match="Restricted path validation failed"):
            experiment._resolve_under_root(junction / "input.txt", restricted, must_exist=False)
    finally:
        junction.rmdir()


def test_loader_wraps_id_bearing_source_errors_without_chaining(tmp_path, monkeypatch):
    restricted = tmp_path.resolve() / "Restricted"
    restricted.mkdir()
    block_file = restricted / "ids.txt"
    block_file.write_text("blk_919\n", encoding="utf-8")
    for name in experiment._restricted_source_paths(restricted):
        source = restricted / f"{name}.txt"
        source.write_text("synthetic", encoding="utf-8")
    monkeypatch.setattr(
        experiment, "load_failed_inputs",
        lambda *_args: (_ for _ in ()).throw(ValueError("blk_919 synthetic failure")),
    )

    with pytest.raises(ValueError) as error:
        experiment.load_experiment_inputs(block_file, restricted_root=restricted)
    assert "blk_919" not in str(error.value)
    assert error.value.__cause__ is None
    assert error.value.__suppress_context__ is True


def test_evidence_loader_wraps_id_bearing_errors_without_chaining(monkeypatch, tmp_path):
    monkeypatch.setattr(
        experiment, "verify_and_load_evidence",
        lambda *_args: (_ for _ in ()).throw(ValueError("blk_929 synthetic failure")),
    )
    with pytest.raises(ValueError) as error:
        experiment._verify_evidence_without_details([], tmp_path / "synthetic.log")
    assert "blk_929" not in str(error.value)
    assert error.value.__cause__ is None
    assert error.value.__suppress_context__ is True


@pytest.mark.parametrize("subdirectory", ["Inputs", "Provenance"])
def test_finalize_rejects_restricted_input_and_provenance_targets(tmp_path, monkeypatch, subdirectory):
    restricted = tmp_path.resolve() / "Restricted"
    (restricted / "Inputs").mkdir(parents=True)
    (restricted / "Provenance").mkdir()
    with pytest.raises(ValueError, match="Token-limit input or validation failed"):
        experiment.finalize_existing_outputs(
            restricted / subdirectory, restricted / "ids.txt", restricted_root=restricted
        )


def test_report_uses_dynamic_block_and_attempt_counts():
    summary = {
        "num_predict_baseline": 512, "num_predict_experiment": 1024,
        "model": "qwen3:4b", "temperature": 0.1, "num_ctx": 4096,
        "target_block_count": 2, "attempts_recorded": 4, "attempts_expected": 4,
        "valid_block_count": 2, "completed_block_count": 2, "elapsed_seconds": 1.0,
        "baseline_512_request_duration_seconds": 2.0,
        "experiment_1024_request_duration_seconds": 1.0,
        "baseline_512_generation_duration_seconds": 1.0,
        "experiment_1024_generation_duration_seconds": 0.5,
        "request_duration_delta_seconds": -1.0, "request_duration_delta_percent": -50.0,
        "generation_duration_delta_seconds": -0.5, "generation_duration_delta_percent": -50.0,
        "experiment_length_response_count": 0, "experiment_length_valid_response_count": 0,
        "prior_512_context_length_valid_success_count": 0,
        "done_reason_counts": {}, "error_category_counts": {},
    }
    report = experiment._render_report(summary, [])
    assert "bu 2 block ve toplam 4 istek" in report
    assert "bu üç block" not in report


def test_cli_rejects_external_id_file_without_creating_experiment_output(tmp_path, monkeypatch, capsys):
    restricted = tmp_path / "Restricted"
    inputs = restricted / "Inputs"
    inputs.mkdir(parents=True)
    provenance = restricted / "Provenance"
    provenance.mkdir(parents=True)
    package_block_file = inputs / "block_ids.txt"
    package_block_file.write_text("blk_101\n", encoding="utf-8")
    sources = experiment._restricted_source_paths(restricted)
    for path in sources.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("synthetic", encoding="utf-8")
    _write_test_preparation_package(restricted, package_block_file)
    outside_file = tmp_path / "outside_ids.txt"
    outside_file.write_text("blk_101\n", encoding="utf-8")
    output = restricted / "TokenLimitExperiment"

    status = experiment.main([
        "--evaluation-root", str(tmp_path),
        "--block-id-file", str(outside_file),
    ])

    captured = capsys.readouterr()
    assert status == 2
    assert "ValueError" in captured.err
    assert not output.exists()
    provenance_files = list(provenance.glob("token_limit_*.json"))
    assert len(provenance_files) == 1
    record = json.loads(provenance_files[0].read_text(encoding="utf-8"))
    assert record["status"] == "failed"
    assert "blk_101" not in provenance_files[0].read_text(encoding="utf-8")


@pytest.mark.parametrize("target_kind", ["Inputs", "Provenance", "outside"])
def test_cli_output_target_matrix_rejects_reserved_and_external_paths(
    tmp_path, capsys, target_kind
):
    evaluation_root = tmp_path / "evaluation"
    restricted = evaluation_root / "Restricted"
    inputs = restricted / "Inputs"
    provenance = restricted / "Provenance"
    inputs.mkdir(parents=True)
    provenance.mkdir()
    block_file = inputs / "block_ids.txt"
    block_file.write_text("blk_101\n", encoding="utf-8")
    output = (
        inputs if target_kind == "Inputs"
        else provenance if target_kind == "Provenance"
        else tmp_path / "outside-output"
    )

    status = experiment.main([
        "--evaluation-root", str(evaluation_root),
        "--block-id-file", str(block_file),
        "--output", str(output),
    ])

    captured = capsys.readouterr()
    assert status == 2
    assert str(tmp_path) not in captured.err
    assert not (restricted / "TokenLimitExperiment").exists()
    assert not list(restricted.glob(experiment.RUN_STAGING_PREFIX + "*"))
    records = list(provenance.glob("token_limit_*.json"))
    assert len(records) == 1
    assert json.loads(records[0].read_text(encoding="utf-8"))["status"] == "failed"


@pytest.mark.parametrize("target_kind", ["Inputs", "Provenance", "outside"])
def test_run_experiment_output_target_matrix_rejects_reserved_and_external_paths(
    tmp_path, target_kind
):
    restricted = tmp_path / "Restricted"
    (restricted / "Inputs").mkdir(parents=True)
    (restricted / "Provenance").mkdir()
    (restricted / "Inputs" / "success_vs_failure_comparison.csv").write_text(
        "group,done_reason,json_parse_status\n", encoding="utf-8"
    )
    output = (
        restricted / target_kind if target_kind != "outside"
        else tmp_path / "outside-output"
    )

    with pytest.raises(experiment.TokenLimitExperimentError) as error:
        experiment.run_experiment(
            restricted / "Inputs" / "block_ids.txt", output, restricted_root=restricted,
        )
    assert error.value.category == "input_or_validation_failure"
    assert str(tmp_path) not in str(error.value)
    assert error.value.__cause__ is None


@pytest.mark.parametrize("target_kind", ["Inputs", "Provenance", "outside"])
def test_finalize_output_target_matrix_rejects_reserved_and_external_paths(
    tmp_path, target_kind
):
    restricted = tmp_path / "Restricted"
    (restricted / "Inputs").mkdir(parents=True)
    (restricted / "Provenance").mkdir()
    output = (
        restricted / target_kind if target_kind != "outside"
        else tmp_path / "outside-output"
    )

    with pytest.raises(ValueError) as error:
        experiment.finalize_existing_outputs(
            output, restricted / "Inputs" / "synthetic_ids.txt",
            restricted_root=restricted,
        )
    assert str(tmp_path) not in str(error.value)
    assert error.value.__cause__ is None


def test_public_run_no_longer_accepts_caller_supplied_rows(tmp_path):
    restricted = tmp_path / "Restricted"
    (restricted / "Inputs").mkdir(parents=True)
    (restricted / "Provenance").mkdir()
    with pytest.raises(TypeError):
        experiment.run_experiment([_row()], _baseline(), restricted / "valid-run")
    with pytest.raises(TypeError):
        experiment.run_experiment(
            restricted / "Inputs" / "block_ids.txt", restricted / "valid-run",
            analyzer_factory=lambda *_args: None,
        )
    assert not (restricted / "valid-run").exists()


def test_execute_rejects_forged_expired_or_wrong_mode_preparations(tmp_path, monkeypatch):
    monkeypatch.setattr(
        experiment, "_create_analyzer", lambda *_args: pytest.fail("Analyzer must not be created"),
    )
    with pytest.raises(TypeError):
        experiment._VerifiedPreparation()

    class Forged:
        mode = "run"
        rows = (_row(),)

    with pytest.raises(ValueError, match="verified, active preparation"):
        experiment._execute_verified(Forged(), tmp_path / "forged")
    with pytest.raises(TypeError):
        experiment._VerifiedPreparation._issue(capability=object(), mode="run")

    with _verified_run(tmp_path, monkeypatch) as (restricted, verified):
        with pytest.raises(ValueError, match="verified, active preparation"):
            experiment._finalize_verified(verified, restricted / "wrong-mode")
        with pytest.raises(ValueError, match="verified, active preparation"):
            experiment._require_verified(verified, "finalize")
    with pytest.raises(ValueError, match="verified, active preparation"):
        experiment._execute_verified(verified, restricted / "expired")
    assert not (restricted / "expired").exists()
    assert not (restricted / "forged").exists()


def test_direct_run_requires_prepared_package_and_cannot_be_replayed(tmp_path, monkeypatch):
    _evaluation, restricted, _inputs, provenance, block_file = _prepare_cli_inputs(tmp_path)
    _install_fake_inputs(monkeypatch, rows=[_row()], baseline=_baseline())
    created = []
    _install_fake_analyzer(monkeypatch, created)
    output = restricted / "valid-run"

    summary = experiment.run_experiment(block_file, output, restricted_root=restricted)
    assert output.is_dir()
    assert summary["valid_block_count"] == 1
    assert len(created) == 1
    consumption = json.loads(_consumption_path(restricted).read_text(encoding="utf-8"))
    assert consumption["status"] == "CONSUMED" and consumption["output_name"] == "valid-run"

    with pytest.raises(experiment.TokenLimitExperimentError) as error:
        experiment.run_experiment(block_file, restricted / "replay-run", restricted_root=restricted)
    assert error.value.category == "preparation_already_consumed"
    assert str(tmp_path) not in str(error.value)
    assert len(created) == 1, "a replay must not reach the model"
    assert not (restricted / "replay-run").exists()
    assert json.loads(_consumption_path(restricted).read_text(encoding="utf-8")) == consumption
    statuses = sorted(
        json.loads(path.read_text(encoding="utf-8"))["status"]
        for path in provenance.glob("token_limit_*.json")
    )
    assert statuses == ["complete", "failed"]


def test_existing_output_is_rejected_without_consuming_the_package(tmp_path, monkeypatch):
    _evaluation, restricted, _inputs, _provenance, block_file = _prepare_cli_inputs(tmp_path)
    _install_fake_inputs(monkeypatch, rows=[_row()], baseline=_baseline())
    _install_fake_analyzer(monkeypatch)
    output = restricted / "valid-run"
    output.mkdir()
    with pytest.raises(experiment.TokenLimitExperimentError) as error:
        experiment.run_experiment(block_file, output, restricted_root=restricted)
    assert error.value.category == "output_conflict"
    assert str(output) not in str(error.value)
    assert not _consumption_path(restricted).exists()


def test_public_run_cannot_claim_an_existing_output_with_boolean_flag(tmp_path, monkeypatch):
    monkeypatch.setattr(
        experiment, "_create_analyzer", lambda *_args: pytest.fail("Analyzer must not be created"),
    )
    with _verified_run(tmp_path, monkeypatch) as (restricted, verified):
        output = restricted / "existing-empty-output"
        output.mkdir()
        with pytest.raises(FileExistsError):
            experiment._execute_verified(verified, output, _claimed_output=True)
    assert output.is_dir() and list(output.iterdir()) == []


def test_snapshot_verification_failure_discards_staged_outputs_and_marks_provenance_failed(
    tmp_path, monkeypatch, capsys
):
    evaluation_root = tmp_path / "evaluation"
    restricted = evaluation_root / "Restricted"
    inputs = restricted / "Inputs"
    provenance = restricted / "Provenance"
    inputs.mkdir(parents=True)
    provenance.mkdir()
    block_file = inputs / "block_ids.txt"
    block_file.write_text("blk_101\n", encoding="utf-8")
    source_paths = experiment._restricted_source_paths(restricted)
    for role, source in source_paths.items():
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text("synthetic source", encoding="utf-8")
    source_paths["raw_log"].write_text("synthetic evidence", encoding="utf-8")
    _write_test_preparation_package(restricted, block_file)

    monkeypatch.setattr(
        experiment, "load_experiment_inputs",
        lambda _block_file, *, source_paths, restricted_root: (
            [{"block_id": "blk_101", "model_prediction": 1, "anomaly_score": 0.5,
              "ground_truth_label": 1, "log_lines": ["synthetic evidence"]}],
            {"blk_101": []},
        ),
    )
    monkeypatch.setattr(experiment, "_verify_evidence_without_details", lambda *_args: None)

    def fake_runner(_verified, staging_path, **_kwargs):
        return _write_staged_outputs(staging_path)

    monkeypatch.setattr(experiment, "_execute_verified", fake_runner)
    monkeypatch.setattr(
        experiment, "_reverify_consumed_snapshot",
        lambda *_args: (_ for _ in ()).throw(ValueError("synthetic snapshot mismatch")),
    )

    status = experiment.main([
        "--evaluation-root", str(evaluation_root),
        "--block-id-file", str(block_file),
    ])

    captured = capsys.readouterr()
    final_output = restricted / "TokenLimitExperiment"
    assert status == 2
    assert "blk_101" not in captured.err
    assert "synthetic evidence" not in captured.err
    assert not final_output.exists()
    assert not list(restricted.glob(experiment.RUN_STAGING_PREFIX + "*"))
    records = list(provenance.glob("token_limit_*.json"))
    assert len(records) == 1
    record = json.loads(records[0].read_text(encoding="utf-8"))
    assert record["status"] == "failed"
    assert record["error_category"] == "input_or_validation_failure"


def test_rename_failure_cleans_only_this_staging_directory_and_marks_failed(
    tmp_path, monkeypatch, capsys
):
    evaluation_root, restricted, _inputs, provenance, block_file = _prepare_cli_inputs(tmp_path)
    _install_fake_cli_run(monkeypatch)
    other_staging = restricted / f"{experiment.RUN_STAGING_PREFIX}other-attempt"
    other_staging.mkdir()
    (other_staging / "keep.txt").write_text("synthetic", encoding="utf-8")

    def fail_rename(_source, _destination):
        raise OSError(f"private path {tmp_path}; blk_secret; synthetic log evidence")

    monkeypatch.setattr(experiment.os, "rename", fail_rename)
    status = experiment.main([
        "--evaluation-root", str(evaluation_root), "--block-id-file", str(block_file),
    ])

    captured = capsys.readouterr()
    records = list(provenance.glob("token_limit_*.json"))
    assert status == 2
    assert not (restricted / "TokenLimitExperiment").exists()
    assert not list(restricted.glob(experiment.RUN_STAGING_PREFIX + "*")) or list(restricted.glob(experiment.RUN_STAGING_PREFIX + "*")) == [other_staging]
    assert (other_staging / "keep.txt").is_file()
    assert len(records) == 1
    assert json.loads(records[0].read_text(encoding="utf-8"))["status"] == "failed"
    assert str(tmp_path) not in captured.err and "blk_secret" not in captured.err
    assert "synthetic log evidence" not in captured.err


def test_cleanup_failure_marks_staging_invalid_and_reports_category(tmp_path, monkeypatch, capsys):
    evaluation_root, restricted, _inputs, provenance, block_file = _prepare_cli_inputs(tmp_path)
    _install_fake_cli_run(monkeypatch)
    original_rmtree = experiment.shutil.rmtree

    def fail_staging_cleanup(path, *args, **kwargs):
        if Path(path).name.startswith(experiment.RUN_STAGING_PREFIX):
            raise OSError(f"private path {tmp_path}; blk_secret; synthetic log evidence")
        return original_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(experiment.os, "rename", lambda *_args: (_ for _ in ()).throw(OSError("synthetic rename failure")))
    monkeypatch.setattr(experiment.shutil, "rmtree", fail_staging_cleanup)
    status = experiment.main([
        "--evaluation-root", str(evaluation_root), "--block-id-file", str(block_file),
    ])

    captured = capsys.readouterr()
    staging = list(restricted.glob(experiment.RUN_STAGING_PREFIX + "*"))
    records = list(provenance.glob("token_limit_*.json"))
    assert status == 2
    assert len(staging) == 1
    assert (staging[0] / "INVALID_STAGING").is_file()
    assert len(records) == 1
    record = json.loads(records[0].read_text(encoding="utf-8"))
    assert record["status"] == "failed"
    assert record["error_category"] == "staging_cleanup_failure"
    assert "staging_cleanup_failure" in captured.err
    assert str(tmp_path) not in captured.err and "blk_secret" not in captured.err
    assert "synthetic log evidence" not in captured.err


def test_failed_provenance_update_failure_is_reported_without_sensitive_details(
    tmp_path, monkeypatch, capsys
):
    evaluation_root, restricted, _inputs, provenance, block_file = _prepare_cli_inputs(tmp_path)
    _install_fake_cli_run(monkeypatch)
    monkeypatch.setattr(
        experiment, "_reverify_consumed_snapshot",
        lambda *_args: (_ for _ in ()).throw(ValueError("synthetic snapshot failure")),
    )
    original_write = experiment._write_provenance_record

    def fail_failed_state(record, *args, **kwargs):
        if record.get("status") == "failed":
            raise OSError(f"private path {tmp_path}; blk_secret; synthetic log evidence")
        return original_write(record, *args, **kwargs)

    monkeypatch.setattr(experiment, "_write_provenance_record", fail_failed_state)
    status = experiment.main([
        "--evaluation-root", str(evaluation_root), "--block-id-file", str(block_file),
    ])

    captured = capsys.readouterr()
    records = list(provenance.glob("token_limit_*.json"))
    assert status == 2
    assert not (restricted / "TokenLimitExperiment").exists()
    assert not list(restricted.glob(experiment.RUN_STAGING_PREFIX + "*"))
    assert len(records) == 1
    assert json.loads(records[0].read_text(encoding="utf-8"))["status"] == "running"
    assert "provenance_update_failure" in captured.err
    assert str(tmp_path) not in captured.err and "blk_secret" not in captured.err
    assert "synthetic log evidence" not in captured.err


def test_complete_provenance_write_failure_rolls_back_published_output(
    tmp_path, monkeypatch, capsys
):
    evaluation_root, restricted, _inputs, provenance, block_file = _prepare_cli_inputs(tmp_path)
    _install_fake_cli_run(monkeypatch)
    original_write = experiment._write_provenance_record
    calls = []

    def fail_complete_once(record, *args, **kwargs):
        calls.append(record.get("status"))
        if record.get("status") == "complete":
            raise OSError(f"private path {tmp_path}; blk_secret; synthetic log evidence")
        return original_write(record, *args, **kwargs)

    monkeypatch.setattr(experiment, "_write_provenance_record", fail_complete_once)
    status = experiment.main([
        "--evaluation-root", str(evaluation_root), "--block-id-file", str(block_file),
    ])

    captured = capsys.readouterr()
    records = list(provenance.glob("token_limit_*.json"))
    assert status == 2
    assert calls == ["running", "complete", "failed"]
    assert not (restricted / "TokenLimitExperiment").exists()
    assert len(records) == 1
    record = json.loads(records[0].read_text(encoding="utf-8"))
    assert record["status"] == "failed"
    assert record["error_category"] == "provenance_update_failure"
    assert "provenance_update_failure" in captured.err
    assert str(tmp_path) not in captured.err and "blk_secret" not in captured.err
    assert "synthetic log evidence" not in captured.err


def test_complete_provenance_and_output_cleanup_failure_is_explicitly_invalid(
    tmp_path, monkeypatch, capsys
):
    evaluation_root, restricted, _inputs, provenance, block_file = _prepare_cli_inputs(tmp_path)
    _install_fake_cli_run(monkeypatch)
    original_write = experiment._write_provenance_record
    original_rmtree = experiment.shutil.rmtree

    def fail_complete(record, *args, **kwargs):
        if record.get("status") == "complete":
            raise OSError("synthetic provenance write failure")
        return original_write(record, *args, **kwargs)

    def fail_published_cleanup(path, *args, **kwargs):
        if Path(path).name == "TokenLimitExperiment":
            raise OSError("synthetic cleanup failure")
        return original_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(experiment, "_write_provenance_record", fail_complete)
    monkeypatch.setattr(experiment.shutil, "rmtree", fail_published_cleanup)
    status = experiment.main([
        "--evaluation-root", str(evaluation_root), "--block-id-file", str(block_file),
    ])

    captured = capsys.readouterr()
    output = restricted / "TokenLimitExperiment"
    records = list(provenance.glob("token_limit_*.json"))
    assert status == 2
    assert (output / "INVALID_OUTPUT").is_file()
    assert len(records) == 1
    record = json.loads(records[0].read_text(encoding="utf-8"))
    assert record["status"] == "failed"
    assert record["error_category"] == "output_provenance_mismatch"
    assert "output_provenance_mismatch" in captured.err
    assert str(tmp_path) not in captured.err and "blk_secret" not in captured.err
    assert "synthetic log evidence" not in captured.err


def test_incomplete_summary_is_failed_and_never_published(tmp_path, monkeypatch, capsys):
    evaluation_root, restricted, _inputs, provenance, block_file = _prepare_cli_inputs(tmp_path)
    _install_fake_cli_run(monkeypatch)

    def incomplete_runner(_verified, staging_dir, **_kwargs):
        summary = _complete_summary()
        summary["valid_block_count"] = 0
        return _write_staged_outputs(staging_dir, summary)

    monkeypatch.setattr(experiment, "_execute_verified", incomplete_runner)
    status = experiment.main([
        "--evaluation-root", str(evaluation_root), "--block-id-file", str(block_file),
    ])

    records = list(provenance.glob("token_limit_*.json"))
    assert status == 1
    assert not (restricted / "TokenLimitExperiment").exists()
    assert not list(restricted.glob(experiment.RUN_STAGING_PREFIX + "*"))
    assert len(records) == 1
    record = json.loads(records[0].read_text(encoding="utf-8"))
    assert record["status"] == "failed"
    assert record["error_category"] == "incomplete_or_invalid_results"


def test_staged_output_consistency_failure_happens_before_rename(
    tmp_path, monkeypatch, capsys
):
    evaluation_root, restricted, _inputs, provenance, block_file = _prepare_cli_inputs(tmp_path)
    _install_fake_cli_run(monkeypatch)
    rename_calls = []

    def inconsistent_runner(_verified, staging_dir, **_kwargs):
        summary = _write_staged_outputs(staging_dir)
        saved_summary = json.loads((staging_dir / "experiment_summary.json").read_text(encoding="utf-8"))
        saved_summary["attempts_recorded"] = 0
        (staging_dir / "experiment_summary.json").write_text(json.dumps(saved_summary), encoding="utf-8")
        return summary

    monkeypatch.setattr(experiment, "_execute_verified", inconsistent_runner)
    monkeypatch.setattr(experiment.os, "rename", lambda source, target: rename_calls.append((source, target)))
    status = experiment.main([
        "--evaluation-root", str(evaluation_root), "--block-id-file", str(block_file),
    ])

    captured = capsys.readouterr()
    records = list(provenance.glob("token_limit_*.json"))
    assert status == 2
    assert rename_calls == []
    assert not (restricted / "TokenLimitExperiment").exists()
    assert not list(restricted.glob(experiment.RUN_STAGING_PREFIX + "*"))
    assert len(records) == 1
    assert json.loads(records[0].read_text(encoding="utf-8"))["status"] == "failed"
    assert "synthetic log evidence" not in captured.err


def test_snapshot_helpers_sanitize_stat_read_and_tempdir_failures(tmp_path, monkeypatch):
    root = tmp_path / "Restricted"
    root.mkdir()
    source = root / "input.snapshot-source"
    source.write_text("synthetic", encoding="utf-8")
    destination = root / "snapshot"

    monkeypatch.setattr(
        experiment, "_source_signature",
        lambda _path: (_ for _ in ()).throw(OSError(f"private path {tmp_path}; blk_secret; raw log")),
    )
    with pytest.raises(ValueError) as stat_error:
        experiment._copy_and_hash_snapshot(source, destination)
    assert str(tmp_path) not in str(stat_error.value)
    assert "blk_secret" not in str(stat_error.value) and "raw log" not in str(stat_error.value)
    assert stat_error.value.__cause__ is None

    monkeypatch.undo()
    original_open = Path.open

    class BrokenReader:
        def __enter__(self):
            return self
        def __exit__(self, *_args):
            return False
        def read(self, _size=-1):
            raise OSError(f"private path {tmp_path}; blk_secret; raw log")

    monkeypatch.setattr(
        Path, "open",
        lambda path, *args, **kwargs: BrokenReader()
        if path == source and args and args[0] == "rb"
        else original_open(path, *args, **kwargs),
    )
    with pytest.raises(ValueError) as read_error:
        experiment._copy_and_hash_snapshot(source, destination)
    assert str(tmp_path) not in str(read_error.value)
    assert "blk_secret" not in str(read_error.value) and "raw log" not in str(read_error.value)
    assert read_error.value.__cause__ is None

    monkeypatch.undo()
    monkeypatch.setattr(
        experiment.tempfile, "TemporaryDirectory",
        lambda **_kwargs: (_ for _ in ()).throw(OSError(f"private path {tmp_path}; blk_secret; raw log")),
    )
    with pytest.raises(OSError) as tempdir_error:
        with experiment._snapshot_files({"input": source}, root):
            pytest.fail("Snapshot creation should fail before yielding")
    assert str(tmp_path) not in str(tempdir_error.value)
    assert "blk_secret" not in str(tempdir_error.value) and "raw log" not in str(tempdir_error.value)
    assert tempdir_error.value.__cause__ is None


def test_snapshot_tempdir_cleanup_failure_sanitizes_exception(tmp_path, monkeypatch):
    root = tmp_path / "Restricted"
    root.mkdir()
    source = root / "synthetic-input"
    source.write_text("synthetic", encoding="utf-8")

    class BrokenCleanup:
        def __init__(self):
            self.path = root / ".synthetic-snapshot"

        def __enter__(self):
            self.path.mkdir()
            return str(self.path)

        def __exit__(self, *_args):
            raise OSError(f"private path {tmp_path}; blk_secret; raw log")

    monkeypatch.setattr(experiment.tempfile, "TemporaryDirectory", lambda **_kwargs: BrokenCleanup())
    with pytest.raises(OSError) as error:
        with experiment._snapshot_files({"input": source}, root):
            pass
    assert str(tmp_path) not in str(error.value)
    assert "blk_secret" not in str(error.value) and "raw log" not in str(error.value)
    assert error.value.__cause__ is None


def test_requested_id_missing_diagnostic_records_is_rejected():
    requested = ["blk_404"]
    rows, retries, diagnostics = _synthetic_selection_inputs(requested)
    with pytest.raises(ValueError, match="Diagnostic input lacks"):
        experiment._select_experiment_inputs(requested, rows, retries, diagnostics[:1])


def test_default_evaluation_root_prefers_localappdata(monkeypatch, tmp_path):
    local_app_data = tmp_path / "synthetic-local-app-data"
    monkeypatch.setenv("LOCALAPPDATA", str(local_app_data))

    assert experiment._default_evaluation_root() == local_app_data / "LogPilotEvaluation"


def test_default_evaluation_root_falls_back_to_home(monkeypatch, tmp_path):
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    synthetic_home = tmp_path / "synthetic-home"
    monkeypatch.setattr(experiment.Path, "home", lambda: synthetic_home)

    assert experiment._default_evaluation_root() == (
        synthetic_home / "AppData" / "Local" / "LogPilotEvaluation"
    )


def test_direct_api_defaults_follow_current_environment_after_import(monkeypatch, tmp_path):
    first_local = tmp_path / "first-local"
    second_local = tmp_path / "second-local"
    first_root = first_local / "LogPilotEvaluation"
    second_root = second_local / "LogPilotEvaluation"
    for evaluation_root in (first_root, second_root):
        restricted = evaluation_root / "Restricted"
        (restricted / "Inputs").mkdir(parents=True)
        (restricted / "Provenance").mkdir()

    monkeypatch.setenv("LOCALAPPDATA", str(first_local))
    assert experiment._restricted_source_paths()["raw_log"] == (
        first_root / "Restricted" / "Inputs" / "HDFS.log"
    )
    assert experiment._resolve_experiment_output_dir(
        first_root / "Restricted" / "first-run"
    ) == first_root / "Restricted" / "first-run"

    monkeypatch.setenv("LOCALAPPDATA", str(second_local))
    assert experiment._restricted_source_paths()["raw_log"] == (
        second_root / "Restricted" / "Inputs" / "HDFS.log"
    )
    assert experiment._resolve_experiment_output_dir(
        second_root / "Restricted" / "second-run"
    ) == second_root / "Restricted" / "second-run"


def test_direct_api_default_follows_current_home_fallback(monkeypatch, tmp_path):
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    synthetic_home = tmp_path / "synthetic-home-now"
    restricted = synthetic_home / "AppData" / "Local" / "LogPilotEvaluation" / "Restricted"
    (restricted / "Inputs").mkdir(parents=True)
    (restricted / "Provenance").mkdir()
    monkeypatch.setattr(experiment.Path, "home", lambda: synthetic_home)

    assert experiment._restricted_source_paths()["prior_success_failure_comparison"] == (
        restricted / "Inputs" / "success_vs_failure_comparison.csv"
    )
    assert experiment._resolve_experiment_output_dir(restricted / "new-run") == restricted / "new-run"


def test_direct_loader_uses_latest_localappdata_after_module_import(monkeypatch, tmp_path):
    roots = [tmp_path / "first-local", tmp_path / "second-local"]
    observed = []
    for local_app_data in roots:
        restricted = local_app_data / "LogPilotEvaluation" / "Restricted"
        inputs = restricted / "Inputs"
        (inputs).mkdir(parents=True)
        (restricted / "Provenance").mkdir()
        (inputs / "synthetic_ids.txt").write_text("blk_101\n", encoding="utf-8")
        for role, path in experiment._restricted_source_paths(restricted).items():
            path.parent.mkdir(parents=True, exist_ok=True)
            if role == "retry_results":
                path.write_text("[]", encoding="utf-8")
            elif role == "baseline_diagnostics":
                path.write_text("block_id,attempt_ordinal\n", encoding="utf-8")
            else:
                path.write_text("synthetic", encoding="utf-8")

    monkeypatch.setattr(
        experiment, "load_failed_inputs",
        lambda selected, previous, predictions: observed.append(
            (selected, previous, predictions)
        ) or [],
    )
    for local_app_data in roots:
        monkeypatch.setenv("LOCALAPPDATA", str(local_app_data))
        block_file = local_app_data / "LogPilotEvaluation" / "Restricted" / "Inputs" / "synthetic_ids.txt"
        with pytest.raises(ValueError, match="Token-limit input or validation failed"):
            experiment.load_experiment_inputs(block_file)

    assert [paths[0].parents[1] for paths in observed] == [
        root / "LogPilotEvaluation" / "Restricted" for root in roots
    ]


@pytest.mark.parametrize("use_default", [False, True])
def test_selected_evaluation_roots_share_restricted_containment(
    monkeypatch, tmp_path, use_default
):
    if use_default:
        app_data = tmp_path / "local-app-data"
        evaluation_root = app_data / "LogPilotEvaluation"
        evaluation_root.mkdir(parents=True)
        monkeypatch.setenv("LOCALAPPDATA", str(app_data))
        selected_root = experiment._resolve_evaluation_root()
    else:
        evaluation_root = tmp_path / "custom-evaluation-root"
        evaluation_root.mkdir()
        selected_root = experiment._resolve_evaluation_root(evaluation_root)

    restricted = selected_root / "Restricted"
    inputs = restricted / "Inputs"
    inputs.mkdir(parents=True)
    inside = inputs / "synthetic.txt"
    inside.write_text("synthetic", encoding="utf-8")
    outside = tmp_path / "outside-synthetic.txt"
    outside.write_text("synthetic", encoding="utf-8")

    assert experiment._resolve_under_root(inside, restricted, must_exist=True) == inside.resolve()
    with pytest.raises(ValueError, match="Restricted path validation failed"):
        experiment._resolve_under_root(outside, restricted, must_exist=True)


def test_evaluation_root_rejects_symlink_or_skips_when_unavailable(tmp_path):
    target = tmp_path / "real-evaluation-root"
    target.mkdir()
    link = tmp_path / "evaluation-root-link"
    try:
        link.symlink_to(target, target_is_directory=True)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"Symlink creation unavailable: {type(exc).__name__}")

    with pytest.raises(ValueError, match="Evaluation root validation failed"):
        experiment._resolve_evaluation_root(link)


def test_relative_evaluation_root_resolves_from_current_working_directory(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    relative_root = Path("relative-evaluation-root")
    relative_root.mkdir()

    assert experiment._resolve_evaluation_root(relative_root) == relative_root.resolve()


def _complete_run(tmp_path, monkeypatch, output_name="synthetic-experiment"):
    evaluation, restricted, inputs, provenance, block_file = _prepare_cli_inputs(tmp_path)
    _install_fake_inputs(monkeypatch, rows=[_row()], baseline=_baseline())
    _install_fake_analyzer(monkeypatch)
    output = restricted / output_name
    experiment.run_experiment(block_file, output, restricted_root=restricted)
    run_record = next(provenance.glob("token_limit_*.json"))
    return restricted, provenance, block_file, output, run_record


def _provenance_records(provenance):
    return [json.loads(path.read_text(encoding="utf-8")) for path in provenance.glob("token_limit_*.json")]


def _rejection_reason(excinfo):
    """Return the internal reason behind a sanitized public API error.

    ``_safe_api_errors`` raises a generic error ``from None``: the reason is
    hidden from tracebacks but stays on ``__context__``, so a test can prove
    the rejection happened for the intended reason and not another one.
    """
    error = excinfo.value
    assert error.__cause__ is None and error.__suppress_context__ is True
    assert error.__context__ is not None
    return type(error.__context__).__name__, str(error.__context__)


def test_finalize_reads_prior_comparison_from_verified_snapshot(tmp_path, monkeypatch, hermetic_prepared_acl):
    restricted, provenance, block_file, output, run_record_path = _complete_run(tmp_path, monkeypatch)
    run_record = json.loads(run_record_path.read_text(encoding="utf-8"))
    selected = {}

    def capture_prior_path(path=None):
        selected["path"] = path
        selected["bytes"] = path.read_bytes()
        return 0

    monkeypatch.setattr(experiment, "_prior_512_length_valid_count", capture_prior_path)
    hermetic_prepared_acl.clear()
    summary = experiment.finalize_existing_outputs(output, block_file, restricted_root=restricted)

    assert selected["path"].name == "prior_success_failure_comparison.snapshot"
    assert selected["bytes"] == (restricted / "Inputs" / "success_vs_failure_comparison.csv").read_bytes()
    assert summary["prior_512_context_length_valid_success_count"] == 0
    consumption_name = _consumption_path(restricted).name
    assert hermetic_prepared_acl == [(
        restricted.resolve(), "a" * 32, (consumption_name, run_record_path.name),
    )] or hermetic_prepared_acl == [(restricted, "a" * 32, (consumption_name, run_record_path.name))]
    finalize_records = [r for r in _provenance_records(provenance) if r["operation"] == "finalize"]
    assert len(finalize_records) == 1
    record = finalize_records[0]
    assert record["status"] == "complete"
    assert record["source_attempt_id"] == run_record["attempt_id"]
    assert record["preparation_id"] == run_record["preparation_id"]
    assert record["preparation_manifest_sha256"] == run_record["preparation_manifest_sha256"]
    assert record["input_sha256"] == run_record["input_sha256"]


def test_finalize_without_consumed_run_is_rejected(tmp_path, monkeypatch):
    _evaluation, restricted, _inputs, provenance, block_file = _prepare_cli_inputs(tmp_path)
    _install_fake_inputs(monkeypatch, rows=[_row()], baseline=_baseline())
    output = restricted / "synthetic-experiment"
    output.mkdir()
    (output / "experiment_results.json").write_text("[]", encoding="utf-8")
    (output / "experiment_summary.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Token-limit input or validation failed") as error:
        experiment.finalize_existing_outputs(output, block_file, restricted_root=restricted)
    # No consumption record exists, so the gate cannot even resolve it.
    assert _rejection_reason(error) == ("ValueError", "Restricted path validation failed.")
    assert (output / "experiment_results.json").read_text(encoding="utf-8") == "[]"
    records = _provenance_records(provenance)
    assert [(r["operation"], r["status"]) for r in records] == [("finalize", "failed")]


@pytest.mark.parametrize("state", ["CLAIMED", "FAILED"])
def test_finalize_rejects_unconsumed_package_states(tmp_path, monkeypatch, state):
    restricted, _provenance, block_file, output, _run_record = _complete_run(tmp_path, monkeypatch)
    path = _consumption_path(restricted)
    record = json.loads(path.read_text(encoding="utf-8"))
    record["status"] = state
    path.write_text(json.dumps(record), encoding="utf-8")
    before = (output / "experiment_summary.json").read_bytes()
    with pytest.raises(ValueError, match="Token-limit input or validation failed") as error:
        experiment.finalize_existing_outputs(output, block_file, restricted_root=restricted)
    assert _rejection_reason(error) == (
        "ValueError", "Preparation consumption state does not permit this operation.",
    )
    assert (output / "experiment_summary.json").read_bytes() == before


def test_finalize_rejects_output_not_recorded_for_the_preparation(tmp_path, monkeypatch):
    restricted, provenance, block_file, output, _run_record = _complete_run(tmp_path, monkeypatch)
    other = restricted / "other-experiment"
    other.mkdir()
    for item in output.iterdir():
        if item.is_file():
            (other / item.name).write_bytes(item.read_bytes())
    with pytest.raises(RuntimeError, match="Token-limit operation failed") as error:
        experiment.finalize_existing_outputs(other, block_file, restricted_root=restricted)
    assert _rejection_reason(error) == (
        "_OutputProvenanceMismatch", "Output is not the one recorded for this preparation.",
    )
    failed = [r for r in _provenance_records(provenance) if r["operation"] == "finalize"]
    assert [r["error_category"] for r in failed] == ["output_provenance_mismatch"]


@pytest.mark.parametrize("change", ["status", "preparation", "input_hash", "operation"])
def test_finalize_rejects_source_run_provenance_mismatch(tmp_path, monkeypatch, change):
    restricted, _provenance, block_file, output, run_record_path = _complete_run(tmp_path, monkeypatch)
    record = json.loads(run_record_path.read_text(encoding="utf-8"))
    if change == "status":
        record["status"] = "failed"
        record["error_category"] = "experiment_failure"
    elif change == "preparation":
        record["preparation_id"] = "b" * 32
    elif change == "input_hash":
        record["input_sha256"]["raw_log"] = "0" * 64
    else:
        record["operation"] = "finalize"
        record["source_attempt_id"] = "c" * 32
    run_record_path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="Token-limit input or validation failed") as error:
        experiment.finalize_existing_outputs(output, block_file, restricted_root=restricted)
    assert _rejection_reason(error) == (
        "ValueError", "Source run provenance does not match the verified preparation.",
    )


def test_finalize_rejects_inputs_changed_after_the_run(tmp_path, monkeypatch):
    restricted, _provenance, block_file, output, _run_record = _complete_run(tmp_path, monkeypatch)
    manifest_path = restricted / "Inputs" / experiment.PREPARATION_MANIFEST_NAME
    (restricted / "Inputs" / "selected_blocks.csv").write_text("changed", encoding="utf-8")
    _refresh_test_preparation_record(
        restricted, manifest_path,
        changes=lambda manifest: manifest["prepared_input_sha256"].update({
            "selected_blocks.csv": hashlib.sha256(b"changed").hexdigest(),
        }) or manifest["prepared_input_sizes_bytes"].update({"selected_blocks.csv": 7}),
    )
    with pytest.raises(ValueError, match="Token-limit input or validation failed") as error:
        experiment.finalize_existing_outputs(output, block_file, restricted_root=restricted)
    # The new manifest hash no longer matches the one the CONSUMED claim is bound to.
    assert _rejection_reason(error) == ("ValueError", "Preparation consumption record is invalid.")


@pytest.mark.parametrize("artifact", ["experiment_results.json", "experiment_summary.json"])
def test_finalize_json_reads_are_size_bounded(tmp_path, monkeypatch, artifact):
    restricted, _provenance, block_file, output, _run_record = _complete_run(tmp_path, monkeypatch)
    limit = "RESULTS_JSON_MAX_BYTES" if artifact == "experiment_results.json" else "SUMMARY_JSON_MAX_BYTES"
    monkeypatch.setattr(experiment, limit, 64)
    before = {path.name: path.read_bytes() for path in output.iterdir()}
    with pytest.raises(ValueError, match="Token-limit input or validation failed") as error:
        experiment.finalize_existing_outputs(output, block_file, restricted_root=restricted)
    assert _rejection_reason(error) == (
        "_SourceArtifactMismatch", "Restricted JSON artifact is missing, oversized, or malformed.",
    )
    assert {path.name: path.read_bytes() for path in output.iterdir()} == before


def test_finalize_raw_record_reads_are_size_bounded(tmp_path, monkeypatch):
    _evaluation, restricted, _inputs, _provenance, block_file = _prepare_cli_inputs(tmp_path)
    _install_fake_inputs(monkeypatch, rows=[_row()], baseline=_baseline())
    _install_fake_analyzer(monkeypatch)
    real_execute = experiment._execute_verified

    def execute_with_raw_record(verified, staging, **kwargs):
        summary = real_execute(verified, staging, **kwargs)
        (staging / "raw_responses").mkdir()
        (staging / "raw_responses" / f"{'d' * 32}.json").write_text(
            json.dumps({"padding": "x" * 1024}), encoding="utf-8",
        )
        return summary

    monkeypatch.setattr(experiment, "_execute_verified", execute_with_raw_record)
    output = restricted / "raw-run"
    experiment.run_experiment(block_file, output, restricted_root=restricted)
    monkeypatch.setattr(experiment, "RAW_RECORD_MAX_BYTES", 64)
    with pytest.raises(ValueError, match="Token-limit input or validation failed") as error:
        experiment.finalize_existing_outputs(output, block_file, restricted_root=restricted)
    assert _rejection_reason(error) == (
        "_SourceArtifactMismatch", "Restricted JSON artifact is missing, oversized, or malformed.",
    )


def test_bounded_reader_never_reads_past_the_limit(tmp_path, monkeypatch):
    path = tmp_path / "large.json"
    path.write_bytes(b"[" + b"0," * 4096 + b"0]")
    with pytest.raises(ValueError, match="size limit"):
        experiment._read_bounded_bytes(path, 1024)
    assert experiment._read_bounded_bytes(path, path.stat().st_size) == path.read_bytes()
    with pytest.raises(ValueError, match="oversized"):
        experiment._read_bounded_json(path, 16)


def test_preparation_metadata_read_is_bounded(tmp_path, monkeypatch):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"padding": "x" * 2048}), encoding="utf-8")
    monkeypatch.setattr(experiment, "PREPARATION_METADATA_MAX_BYTES", 1024)
    with pytest.raises(ValueError, match="Preparation metadata"):
        experiment._read_preparation_json(path, 1024)


# --- READY single-use consumption -------------------------------------------------


def test_claim_is_exclusive_and_second_claim_is_rejected(tmp_path, monkeypatch):
    with _verified_run(tmp_path, monkeypatch) as (restricted, verified):
        path, record = experiment._claim_preparation(verified, "1" * 32, "first-run")
        assert record["status"] == "CLAIMED"
        with pytest.raises(experiment._PreparationConsumedError):
            experiment._claim_preparation(verified, "2" * 32, "second-run")
    stored = json.loads(path.read_text(encoding="utf-8"))
    assert stored == record
    assert set(stored) == experiment.CONSUMPTION_RECORD_FIELDS
    assert "blk_" not in path.read_text(encoding="utf-8")


def test_gate_rejects_existing_claim_before_snapshot_or_model(tmp_path, monkeypatch, hermetic_prepared_acl):
    _evaluation, restricted, _inputs, _provenance, block_file = _prepare_cli_inputs(tmp_path)
    _install_fake_inputs(monkeypatch)
    _consumption_path(restricted).write_text("{}", encoding="utf-8")
    with pytest.raises(experiment._PreparationConsumedError):
        with experiment._verified_preparation(block_file, restricted, mode="run"):
            pytest.fail("A claimed package must not be released")
    assert hermetic_prepared_acl == []
    assert not list(restricted.glob(experiment.SNAPSHOT_DIR_PREFIX + "*"))


def test_concurrent_runner_losing_the_claim_makes_no_model_call(tmp_path, monkeypatch, capsys):
    evaluation_root, restricted, _inputs, provenance, block_file = _prepare_cli_inputs(tmp_path)
    _install_fake_cli_run(monkeypatch)
    original_claim = experiment._claim_preparation

    def racing_claim(verified, attempt_id, output_name):
        # Another runner passed the same gate and won the exclusive create first.
        original_claim(verified, "f" * 32, "winner-output")
        return original_claim(verified, attempt_id, output_name)

    monkeypatch.setattr(experiment, "_claim_preparation", racing_claim)
    monkeypatch.setattr(
        experiment, "_execute_verified", lambda *_a, **_k: pytest.fail("loser must not reach the model"),
    )
    status = experiment.main(["--evaluation-root", str(evaluation_root), "--block-id-file", str(block_file)])
    captured = capsys.readouterr()
    assert status == 2
    assert "preparation_already_consumed" in captured.err
    consumption = json.loads(_consumption_path(restricted).read_text(encoding="utf-8"))
    assert consumption["attempt_id"] == "f" * 32 and consumption["status"] == "CLAIMED"
    records = _provenance_records(provenance)
    assert [(r["status"], r["error_category"]) for r in records] == [("failed", "preparation_already_consumed")]


def test_interrupted_run_leaves_claim_and_blocks_replay(tmp_path, monkeypatch, capsys):
    evaluation_root, restricted, _inputs, _provenance, block_file = _prepare_cli_inputs(tmp_path)
    _install_fake_cli_run(monkeypatch)

    def interrupted(*_args, **_kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(experiment, "_execute_verified", interrupted)
    with pytest.raises(KeyboardInterrupt):
        experiment.main(["--evaluation-root", str(evaluation_root), "--block-id-file", str(block_file)])
    assert json.loads(_consumption_path(restricted).read_text(encoding="utf-8"))["status"] == "CLAIMED"
    assert not list(restricted.glob(experiment.SNAPSHOT_DIR_PREFIX + "*"))

    monkeypatch.setattr(
        experiment, "_execute_verified", lambda *_a, **_k: pytest.fail("replay must not reach the model"),
    )
    status = experiment.main(["--evaluation-root", str(evaluation_root), "--block-id-file", str(block_file)])
    assert status == 2
    assert "preparation_already_consumed" in capsys.readouterr().err
    assert not (restricted / "TokenLimitExperiment").exists()


@pytest.mark.parametrize("failure", ["model", "incomplete"])
def test_failed_run_marks_claim_failed_and_blocks_replay(tmp_path, monkeypatch, failure):
    evaluation_root, restricted, _inputs, _provenance, block_file = _prepare_cli_inputs(tmp_path)
    _install_fake_cli_run(monkeypatch)

    def failing(_verified, staging_dir, **_kwargs):
        if failure == "model":
            raise RuntimeError("synthetic model failure")
        summary = _complete_summary()
        summary["valid_block_count"] = 0
        return _write_staged_outputs(staging_dir, summary)

    monkeypatch.setattr(experiment, "_execute_verified", failing)
    status = experiment.main(["--evaluation-root", str(evaluation_root), "--block-id-file", str(block_file)])
    assert status == (2 if failure == "model" else 1)
    assert json.loads(_consumption_path(restricted).read_text(encoding="utf-8"))["status"] == "FAILED"
    _install_fake_cli_run(monkeypatch)
    assert experiment.main(["--evaluation-root", str(evaluation_root), "--block-id-file", str(block_file)]) == 2
    assert not (restricted / "TokenLimitExperiment").exists()


def test_consumed_write_failure_rolls_back_output_and_fails_closed(tmp_path, monkeypatch, capsys):
    evaluation_root, restricted, _inputs, provenance, block_file = _prepare_cli_inputs(tmp_path)
    _install_fake_cli_run(monkeypatch)
    original_set = experiment._set_consumption_status

    def fail_consumed(path, record, status):
        if status == "CONSUMED":
            raise OSError("synthetic consumption write failure")
        return original_set(path, record, status)

    monkeypatch.setattr(experiment, "_set_consumption_status", fail_consumed)
    status = experiment.main(["--evaluation-root", str(evaluation_root), "--block-id-file", str(block_file)])
    assert status == 2
    assert "provenance_update_failure" in capsys.readouterr().err
    assert not (restricted / "TokenLimitExperiment").exists()
    assert json.loads(_consumption_path(restricted).read_text(encoding="utf-8"))["status"] == "FAILED"
    records = _provenance_records(provenance)
    assert [(r["status"], r["error_category"]) for r in records] == [("failed", "provenance_update_failure")]


def test_consumption_transition_rules():
    record = {
        "schema_version": experiment.LOCKED_RECORD_SCHEMA, "preparation_id": "a" * 32, "manifest_sha256": "b" * 64,
        "attempt_id": "c" * 32, "output_name": "run", "status": "CONSUMED",
        "claimed_at_utc": datetime.now(timezone.utc).isoformat(),
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    with pytest.raises(ValueError, match="transition"):
        experiment._set_consumption_status(Path("unused.json"), record, "FAILED")
    for bad in ({"status": "READY"}, {"output_name": "../escape"}, {"attempt_id": "blk_1"}, {"extra": 1}, {"schema_version": 1}):
        with pytest.raises(ValueError, match="consumption record"):
            experiment._validate_consumption_record(
                {**record, **bad}, preparation_id="a" * 32, manifest_sha256="b" * 64,
            )


def test_reserved_internal_names_cannot_be_used_as_output(tmp_path, monkeypatch):
    _evaluation, restricted, _inputs, _provenance, block_file = _prepare_cli_inputs(tmp_path)
    _install_fake_cli_run(monkeypatch)
    with pytest.raises(experiment.TokenLimitExperimentError):
        experiment.run_experiment(block_file, restricted / f"{experiment.RUN_STAGING_PREFIX}x", restricted_root=restricted)
    assert not _consumption_path(restricted).exists()


# Logic-level ACL policy tests. They feed the runner's payload validator the
# same structure the real PowerShell probe emits, so owner and flag rules are
# covered on every machine, including accounts that cannot reassign owners.
_ACL_USER_SID = "S-1-5-21-100-200-300-1001"
_ACL_TRUSTED_SIDS = (_ACL_USER_SID, experiment.WINDOWS_SYSTEM_SID, experiment.WINDOWS_ADMINISTRATORS_SID)
_ACL_DIRECTORY_NAMES = ("restricted", "inputs", "provenance")


def _acl_rules(directory):
    return [
        {
            "sid": sid, "access_type": "Allow", "rights_mask": experiment.WINDOWS_FULL_CONTROL_MASK,
            "inherited": not directory,
            "inheritance_flags": "ContainerInherit, ObjectInherit" if directory else "None",
            "propagation_flags": "None",
        }
        for sid in _ACL_TRUSTED_SIDS
    ]


def _acl_payload(extra=()):
    names = [
        *_ACL_DIRECTORY_NAMES, "preparation_record",
        *(f"input:{name}" for name in sorted((*experiment.PREPARED_INPUT_NAMES, experiment.PREPARATION_MANIFEST_NAME))),
        *(f"provenance:{name}" for name in extra),
    ]
    items = []
    for name in names:
        directory = name in _ACL_DIRECTORY_NAMES
        items.append({
            "name": name, "kind": "directory" if directory else "file",
            "owner_sid": _ACL_USER_SID, "dacl_protected": directory, "rules": _acl_rules(directory),
        })
    return {
        "filesystem": "NTFS", "current_user_sid": _ACL_USER_SID,
        "full_control_mask": experiment.WINDOWS_FULL_CONTROL_MASK, "items": items,
    }


def _acl_item(payload, name):
    return next(item for item in payload["items"] if item["name"] == name)


@pytest.mark.parametrize("owner", _ACL_TRUSTED_SIDS, ids=["current-user", "system", "administrators"])
def test_acl_policy_accepts_each_trusted_owner(owner):
    payload = _acl_payload()
    for item in payload["items"]:
        item["owner_sid"] = owner
    experiment._validate_windows_acl_payload(payload)


@pytest.mark.parametrize("target", [
    "restricted", "inputs", "provenance", "preparation_record", "input:HDFS.log",
    "input:" + experiment.PREPARATION_MANIFEST_NAME, "provenance:consumption.json",
])
@pytest.mark.parametrize("owner", [
    "S-1-5-32-545",                 # BUILTIN\Users
    "S-1-1-0",                      # Everyone
    "S-1-5-21-100-200-300-1002",    # another local account in the same domain
    "S-1-5-11",                     # Authenticated Users
], ids=["users", "everyone", "other-account", "authenticated-users"])
def test_acl_policy_rejects_an_untrusted_owner_on_any_target(target, owner):
    payload = _acl_payload(extra=("consumption.json",))
    _acl_item(payload, target)["owner_sid"] = owner
    with pytest.raises(ValueError) as error:
        experiment._validate_windows_acl_payload(payload, ("consumption.json",))
    assert str(error.value) == "Restricted ACL owner is not trusted."


def test_acl_policy_rejects_a_missing_owner():
    payload = _acl_payload()
    _acl_item(payload, "inputs")["owner_sid"] = None
    with pytest.raises(ValueError, match="owner"):
        experiment._validate_windows_acl_payload(payload)


@pytest.mark.parametrize(("mutate", "reason"), [
    (lambda p: _acl_item(p, "restricted")["rules"][0].update(propagation_flags="InheritOnly"),
     "Restricted ACL rights or ACE type is invalid."),
    (lambda p: _acl_item(p, "provenance")["rules"][1].update(inheritance_flags="ContainerInherit"),
     "Restricted directory inheritance flags are invalid."),
    (lambda p: _acl_item(p, "inputs")["rules"][2].update(inherited=True),
     "Restricted directory inheritance flags are invalid."),
    (lambda p: _acl_item(p, "input:HDFS.log")["rules"][0].update(inherited=False),
     "Restricted file inheritance flags are invalid."),
    (lambda p: _acl_item(p, "input:HDFS.log")["rules"][0].update(access_type="Deny"),
     "Restricted ACL rights or ACE type is invalid."),
    (lambda p: _acl_item(p, "restricted")["rules"][0].update(rights_mask=1179817),
     "Restricted ACL rights or ACE type is invalid."),
    (lambda p: _acl_item(p, "restricted")["rules"][1].update(sid="S-1-5-32-545"),
     "Restricted ACL principals are invalid."),
    (lambda p: p.update(filesystem="FAT32"),
     "Restricted ACL policy is unavailable or unsupported."),
    (lambda p: p["items"].pop(),
     "Restricted ACL path inventory is invalid."),
    (lambda p: _acl_item(p, "preparation_record").update(dacl_protected=True),
     "Restricted DACL inheritance policy is invalid."),
], ids=[
    "inherit-only", "container-only", "directory-ace-inherited", "file-explicit-ace", "deny-ace",
    "read-only-rights", "users-replaces-system", "fat32", "missing-target", "protected-file",
])
def test_acl_policy_rejects_each_weakening_for_its_own_reason(mutate, reason):
    payload = _acl_payload()
    mutate(payload)
    with pytest.raises(ValueError) as error:
        experiment._validate_windows_acl_payload(payload)
    assert str(error.value) == reason


@pytest.mark.skipif(os.name != "nt", reason="Windows junction behavior only")
def test_evaluation_root_rejects_junction(tmp_path):
    # Junctions need no privilege, so this runs where the symlink variant skips.
    target = tmp_path / "real-evaluation-root"
    target.mkdir()
    junction = tmp_path / "evaluation-root-junction"
    cmd = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "cmd.exe")
    result = subprocess.run(f'"{cmd}" /c mklink /J "{junction}" "{target}"', capture_output=True, check=False)
    if result.returncode != 0 or not junction.exists():
        pytest.skip("Junction creation is unavailable in this test environment.")
    try:
        with pytest.raises(ValueError, match="Evaluation root validation failed"):
            experiment._resolve_evaluation_root(junction)
    finally:
        junction.rmdir()
