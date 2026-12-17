"""Finalize only derives from run outputs whose bytes match the run's manifest.

A run publishes its outputs once, as immutable source artifacts, and binds
every file's SHA-256 to its complete run provenance record. Finalize verifies
that binding before it derives anything, reads only the verified bytes, never
writes the source artifacts, and publishes derived outputs in their own
directory bound to their own manifest. All data is synthetic; no Ollama call
is made.
"""

import hashlib
import json
import os
import subprocess
from pathlib import Path

import pytest

from scripts import run_token_limit_experiment as experiment
from tests.llm.test_token_limit_experiment import (
    _complete_run,
    _consumption_path,
    _provenance_records,
    _rejection_reason,
)

SOURCE_MISMATCH = ("_SourceArtifactMismatch", "Output artifacts do not match their recorded manifest.")


@pytest.fixture(autouse=True)
def hermetic_acl(monkeypatch):
    # The real DACL probe is covered by test_token_limit_ntfs_acl.py.
    monkeypatch.setattr(experiment, "_verify_windows_prepared_acl", lambda *_args, **_kwargs: None)


def _tree_bytes(directory: Path) -> dict[str, bytes]:
    return {
        path.relative_to(directory).as_posix(): path.read_bytes()
        for path in sorted(directory.rglob("*")) if path.is_file()
    }


def _finalized_dirs(restricted: Path) -> list[Path]:
    return sorted(restricted.glob(experiment.FINALIZED_OUTPUT_PREFIX + "*"))


def _finalize_records(provenance: Path) -> list[dict]:
    records = []
    for path in provenance.glob("token_limit_*.json"):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue                                            # a deliberately corrupted run record
        if record.get("operation") == "finalize":
            records.append(record)
    return records


def _run_record(run_record_path: Path) -> dict:
    return json.loads(run_record_path.read_text(encoding="utf-8"))


def _assert_rejected_without_changes(restricted, provenance, block_file, output, reason, *, error_type=ValueError):
    before = _tree_bytes(output)
    with pytest.raises(error_type) as error:
        experiment.finalize_existing_outputs(output, block_file, restricted_root=restricted)
    assert _rejection_reason(error) == reason
    assert _tree_bytes(output) == before                        # sources untouched
    assert _finalized_dirs(restricted) == []                    # nothing derived was published
    assert not list(restricted.glob(experiment.RUN_STAGING_PREFIX + "*"))
    assert [(r["status"], r["artifacts"]) for r in _finalize_records(provenance)] == [("failed", None)]
    return _finalize_records(provenance)[0]


# --- the run binds its outputs ---------------------------------------------

def test_run_record_binds_every_output_file_by_sha256(tmp_path, monkeypatch):
    _restricted, _provenance, _block_file, output, run_record_path = _complete_run(tmp_path, monkeypatch)
    record = _run_record(run_record_path)
    assert record["schema_version"] == experiment.RUN_RECORD_SCHEMA
    artifacts = record["artifacts"]
    assert artifacts["role"] == "source" and artifacts["directory"] == output.name
    assert artifacts["schema_version"] == experiment.ARTIFACT_MANIFEST_SCHEMA
    on_disk = {name: hashlib.sha256(data).hexdigest() for name, data in _tree_bytes(output).items()}
    assert artifacts["files"] == on_disk                        # independent recomputation
    assert set(artifacts["files"]) == set(experiment.OUTPUT_ARTIFACT_FILES)


def test_failed_run_records_no_artifacts(tmp_path, monkeypatch):
    from tests.llm.test_token_limit_experiment import _install_fake_inputs, _prepare_cli_inputs
    _evaluation, restricted, _inputs, provenance, block_file = _prepare_cli_inputs(tmp_path)
    _install_fake_inputs(monkeypatch)
    monkeypatch.setattr(experiment, "_create_analyzer", lambda d, r: (_ for _ in ()).throw(RuntimeError("down")))
    with pytest.raises(experiment.TokenLimitExperimentError):
        experiment.run_experiment(block_file, restricted / "failed-run", restricted_root=restricted)
    assert [(r["status"], r["artifacts"]) for r in _provenance_records(provenance)] == [("failed", None)]


def test_published_run_output_that_differs_from_its_manifest_is_not_accepted(tmp_path, monkeypatch):
    from tests.llm.test_token_limit_experiment import _install_fake_inputs, _install_fake_analyzer, _prepare_cli_inputs
    _evaluation, restricted, _inputs, provenance, block_file = _prepare_cli_inputs(tmp_path)
    _install_fake_inputs(monkeypatch)
    _install_fake_analyzer(monkeypatch)
    real_rename = experiment.os.rename

    def rename_then_tamper(source, target):
        real_rename(source, target)
        if Path(target).name == "tampered-at-publish":
            (Path(target) / "experiment_report.md").write_text("changed", encoding="utf-8")

    monkeypatch.setattr(experiment.os, "rename", rename_then_tamper)
    with pytest.raises(experiment.TokenLimitExperimentError):
        experiment.run_experiment(block_file, restricted / "tampered-at-publish", restricted_root=restricted)
    assert not (restricted / "tampered-at-publish").exists()     # the owned output was withdrawn
    assert json.loads(_consumption_path(restricted).read_text(encoding="utf-8"))["status"] == "FAILED"
    assert [(r["status"], r["artifacts"]) for r in _provenance_records(provenance)] == [("failed", None)]


# --- a valid finalize --------------------------------------------------------

def test_valid_finalize_derives_into_its_own_directory_and_leaves_sources_untouched(tmp_path, monkeypatch):
    restricted, provenance, block_file, output, run_record_path = _complete_run(tmp_path, monkeypatch)
    before = _tree_bytes(output)
    summary = experiment.finalize_existing_outputs(output, block_file, restricted_root=restricted)

    assert _tree_bytes(output) == before                        # Finalize never writes the source artifacts
    [derived] = _finalized_dirs(restricted)
    [record] = _finalize_records(provenance)
    run_record = _run_record(run_record_path)
    assert record["status"] == "complete" and record["error_category"] is None
    assert derived.name == f"{experiment.FINALIZED_OUTPUT_PREFIX}{record['attempt_id']}"
    manifest = record["artifacts"]
    assert manifest["role"] == "derived" and manifest["directory"] == derived.name
    assert manifest["source_attempt_id"] == run_record["attempt_id"] == record["source_attempt_id"]
    assert manifest["source_artifacts_sha256"] == experiment._artifact_manifest_digest(run_record["artifacts"])
    assert manifest["files"] == {n: hashlib.sha256(d).hexdigest() for n, d in _tree_bytes(derived).items()}
    assert json.loads((derived / "experiment_summary.json").read_text(encoding="utf-8")) == summary
    assert experiment.verify_finalized_output(derived, restricted_root=restricted)["status"] == "verified"
    # A completed finalize needs no recovery.
    assert experiment.inspect_interrupted_operations(restricted)["status"] == "clean"


def test_records_stay_consistent_across_run_and_finalize(tmp_path, monkeypatch):
    restricted, provenance, block_file, output, run_record_path = _complete_run(tmp_path, monkeypatch)
    experiment.finalize_existing_outputs(output, block_file, restricted_root=restricted)
    run_record = _run_record(run_record_path)
    [finalize] = _finalize_records(provenance)
    consumption = json.loads(_consumption_path(restricted).read_text(encoding="utf-8"))
    assert consumption["status"] == "CONSUMED"
    assert consumption["attempt_id"] == run_record["attempt_id"] == finalize["source_attempt_id"]
    assert consumption["output_name"] == run_record["artifacts"]["directory"] == output.name
    for key in ("preparation_id", "preparation_manifest_sha256", "input_sha256", "schema_version"):
        assert finalize[key] == run_record[key]
    assert consumption["manifest_sha256"] == run_record["preparation_manifest_sha256"]


# --- tampered, missing or added source files ----------------------------------

def _rewrite_json(path: Path, change) -> None:
    value = json.loads(path.read_text(encoding="utf-8"))
    change(value)
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.mark.parametrize("change", [
    lambda output: _rewrite_json(output / "experiment_results.json", lambda rows: rows[0].update(status="success")),
    lambda output: _rewrite_json(
        output / "experiment_results.json",
        lambda rows: rows[0].update(valid_explanation_count=99, explanations=[{"forged": True}]),
    ),
    lambda output: (output / "experiment_results.json").write_bytes(
        (output / "experiment_results.json").read_bytes() + b" "
    ),
], ids=["status-changed", "explanations-forged-same-block-order", "whitespace-only"])
def test_changed_results_are_rejected_even_with_the_same_block_order(tmp_path, monkeypatch, change):
    restricted, provenance, block_file, output, _run = _complete_run(tmp_path, monkeypatch)
    order = [row["block_id"] for row in json.loads((output / "experiment_results.json").read_text(encoding="utf-8"))]
    change(output)
    assert [row["block_id"] for row in json.loads((output / "experiment_results.json").read_text(encoding="utf-8"))] == order
    record = _assert_rejected_without_changes(restricted, provenance, block_file, output, SOURCE_MISMATCH)
    assert record["error_category"] == "source_artifact_mismatch"


def test_changed_summary_is_rejected(tmp_path, monkeypatch):
    restricted, provenance, block_file, output, _run = _complete_run(tmp_path, monkeypatch)
    _rewrite_json(output / "experiment_summary.json", lambda s: s.update(valid_block_count=1000))
    _assert_rejected_without_changes(restricted, provenance, block_file, output, SOURCE_MISMATCH)


@pytest.mark.parametrize("name", ["experiment_results.csv", "comparison_512_vs_1024.csv", "experiment_report.md"])
def test_changed_csv_or_report_is_rejected(tmp_path, monkeypatch, name):
    restricted, provenance, block_file, output, _run = _complete_run(tmp_path, monkeypatch)
    with (output / name).open("a", encoding="utf-8") as stream:
        stream.write("forged,row\n")
    _assert_rejected_without_changes(restricted, provenance, block_file, output, SOURCE_MISMATCH)


@pytest.mark.parametrize("name", experiment.OUTPUT_ARTIFACT_FILES)
def test_missing_source_file_is_rejected(tmp_path, monkeypatch, name):
    restricted, provenance, block_file, output, _run = _complete_run(tmp_path, monkeypatch)
    (output / name).unlink()
    _assert_rejected_without_changes(restricted, provenance, block_file, output, SOURCE_MISMATCH)


@pytest.mark.parametrize("extra", [
    "notes.txt", "INVALID_OUTPUT", "raw_responses/" + "e" * 32 + ".json", "nested/experiment_results.json",
    "raw_responses/sub/x.json",
], ids=["top-level-file", "marker", "unrecorded-raw-record", "subdirectory", "raw-subdirectory"])
def test_added_source_entry_is_rejected(tmp_path, monkeypatch, extra):
    restricted, provenance, block_file, output, _run = _complete_run(tmp_path, monkeypatch)
    target = output.joinpath(*extra.split("/"))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("{}", encoding="utf-8")
    _assert_rejected_without_changes(restricted, provenance, block_file, output, SOURCE_MISMATCH)


def test_junction_in_source_area_is_rejected_and_not_followed(tmp_path, monkeypatch):
    restricted, provenance, block_file, output, _run = _complete_run(tmp_path, monkeypatch)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / ("f" * 32 + ".json")).write_text("{}", encoding="utf-8")
    link = output / "raw_responses"
    cmd = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "cmd.exe")
    created = subprocess.run(f'"{cmd}" /c mklink /J "{link}" "{outside}"', capture_output=True, check=False)
    if created.returncode != 0 or not link.exists():
        pytest.skip("Junction creation is unavailable in this test environment.")
    try:
        with pytest.raises(ValueError) as error:
            experiment.finalize_existing_outputs(output, block_file, restricted_root=restricted)
        assert _rejection_reason(error) == SOURCE_MISMATCH
        assert _finalized_dirs(restricted) == []
    finally:
        os.rmdir(link)


# --- the run record's manifest and provenance -------------------------------

def test_changed_manifest_hash_is_rejected(tmp_path, monkeypatch):
    restricted, provenance, block_file, output, run_record_path = _complete_run(tmp_path, monkeypatch)
    _rewrite_json(run_record_path, lambda r: r["artifacts"]["files"].update({"experiment_results.json": "0" * 64}))
    _assert_rejected_without_changes(restricted, provenance, block_file, output, SOURCE_MISMATCH)


def test_manifest_rewritten_to_match_tampered_results_needs_provenance_write(tmp_path, monkeypatch):
    """Changing a result and its manifest hash together passes only for someone
    who can rewrite restricted provenance; the manifest digest bound into the
    derived output then also differs from the original run's."""
    restricted, _provenance, block_file, output, run_record_path = _complete_run(tmp_path, monkeypatch)
    original = experiment._artifact_manifest_digest(_run_record(run_record_path)["artifacts"])
    _rewrite_json(output / "experiment_results.json", lambda rows: rows[0].update(status="success"))
    new_hash = hashlib.sha256((output / "experiment_results.json").read_bytes()).hexdigest()
    _rewrite_json(run_record_path, lambda r: r["artifacts"]["files"].update({"experiment_results.json": new_hash}))
    experiment.finalize_existing_outputs(output, block_file, restricted_root=restricted)
    [derived] = _finalized_dirs(restricted)
    record = json.loads((restricted / "Provenance" / f"token_limit_{derived.name[-32:]}.json").read_text(encoding="utf-8"))
    assert record["artifacts"]["source_artifacts_sha256"] != original


@pytest.mark.parametrize(("change", "reason"), [
    (lambda r: r.pop("artifacts"), "Source run provenance does not match the verified preparation."),
    (lambda r: r.update(artifacts=None), "Source run provenance does not bind its output artifacts."),
    (lambda r: r["artifacts"].update(directory="other-output"), "Source run provenance does not bind its output artifacts."),
    (lambda r: r["artifacts"]["files"].pop("experiment_summary.json"), "Source run provenance does not bind its output artifacts."),
    (lambda r: r["artifacts"]["files"].update({"../escape.json": "0" * 64}), "Source run provenance does not bind its output artifacts."),
    (lambda r: r["artifacts"].update(role="derived"), "Source run provenance does not bind its output artifacts."),
    (lambda r: r["artifacts"].update(schema_version=2), "Source run provenance does not bind its output artifacts."),
], ids=["no-field", "null", "other-directory", "missing-required", "traversal", "wrong-role", "wrong-schema"])
def test_run_record_without_a_valid_manifest_is_rejected(tmp_path, monkeypatch, change, reason):
    restricted, provenance, block_file, output, run_record_path = _complete_run(tmp_path, monkeypatch)
    _rewrite_json(run_record_path, change)
    _assert_rejected_without_changes(restricted, provenance, block_file, output, ("ValueError", reason))


def test_legacy_run_record_without_artifact_hashes_is_not_trusted(tmp_path, monkeypatch):
    # A record written before artifact manifests existed: schema 2, no artifacts.
    restricted, provenance, block_file, output, run_record_path = _complete_run(tmp_path, monkeypatch)

    def legacy(record):
        record.pop("artifacts")
        record["schema_version"] = experiment.LOCKED_RECORD_SCHEMA

    _rewrite_json(run_record_path, legacy)
    _assert_rejected_without_changes(
        restricted, provenance, block_file, output,
        ("ValueError", "Source run provenance does not match the verified preparation."),
    )


def test_missing_run_record_is_rejected(tmp_path, monkeypatch):
    restricted, provenance, block_file, output, run_record_path = _complete_run(tmp_path, monkeypatch)
    run_record_path.unlink()
    _assert_rejected_without_changes(
        restricted, provenance, block_file, output, ("ValueError", "Restricted path validation failed."),
    )


def test_corrupt_run_record_is_rejected(tmp_path, monkeypatch):
    restricted, provenance, block_file, output, run_record_path = _complete_run(tmp_path, monkeypatch)
    run_record_path.write_text("{not json", encoding="utf-8")
    _assert_rejected_without_changes(
        restricted, provenance, block_file, output, ("ValueError", "Preparation metadata is missing or malformed."),
    )


@pytest.mark.parametrize("manifest", [
    None, [], {},
    {"schema_version": 1, "role": "source", "directory": "x", "files": {}},
    {"schema_version": 1, "role": "source", "directory": "../x", "files": {}},
    {"schema_version": 1, "role": "source", "directory": ".token-limit-x", "files": {}},
], ids=["none", "list", "empty", "no-files", "traversal-directory", "reserved-directory"])
def test_manifest_shape_is_strict(manifest):
    with pytest.raises(ValueError, match="manifest is invalid"):
        experiment._validate_artifact_manifest(manifest, role="source")


@pytest.mark.parametrize("name", [
    "raw_responses/../x.json", "raw_responses/a/b.json", "raw_responses\\x.json", "C:/x.json",
    "raw_responses/.hidden.json", "raw_responses/x.txt", "other/x.json", "/experiment_report.md",
])
def test_manifest_rejects_paths_outside_the_allowlist(name):
    files = {n: "0" * 64 for n in experiment.OUTPUT_ARTIFACT_FILES}
    files[name] = "0" * 64
    manifest = {"schema_version": 1, "role": "source", "directory": "run", "files": files}
    with pytest.raises(ValueError, match="manifest is invalid"):
        experiment._validate_artifact_manifest(manifest, role="source")


def test_manifest_limits_raw_records_and_forbids_them_in_derived_output():
    files = {n: "0" * 64 for n in experiment.OUTPUT_ARTIFACT_FILES}
    files.update({f"raw_responses/{i:032x}.json": "0" * 64 for i in range(3)})
    manifest = {"schema_version": 1, "role": "source", "directory": "run", "files": files}
    assert experiment._validate_artifact_manifest(manifest, role="source", max_raw_files=3) is manifest
    with pytest.raises(ValueError, match="manifest is invalid"):
        experiment._validate_artifact_manifest(manifest, role="source", max_raw_files=2)
    derived = dict(manifest, role="derived", directory=experiment.FINALIZED_OUTPUT_PREFIX + "a" * 32,
                   source_attempt_id="b" * 32, source_artifacts_sha256="c" * 64)
    with pytest.raises(ValueError, match="manifest is invalid"):
        experiment._validate_artifact_manifest(derived, role="derived")


# --- lifecycle: repeated, tampered-derived and interrupted finalize ---------

def test_finalize_can_run_again_with_a_new_record_and_directory(tmp_path, monkeypatch):
    restricted, provenance, block_file, output, run_record_path = _complete_run(tmp_path, monkeypatch)
    before = _tree_bytes(output)
    experiment.finalize_existing_outputs(output, block_file, restricted_root=restricted)
    [first] = _finalized_dirs(restricted)
    first_bytes = _tree_bytes(first)
    experiment.finalize_existing_outputs(output, block_file, restricted_root=restricted)

    dirs = _finalized_dirs(restricted)
    assert len(dirs) == 2 and first in dirs
    assert _tree_bytes(first) == first_bytes                    # an earlier finalize is never overwritten
    second = next(d for d in dirs if d != first)
    assert _tree_bytes(second) == first_bytes                   # same verified sources, same derivation
    records = _finalize_records(provenance)
    assert sorted(r["status"] for r in records) == ["complete", "complete"]
    assert len({r["attempt_id"] for r in records}) == 2
    assert {r["source_attempt_id"] for r in records} == {_run_record(run_record_path)["attempt_id"]}
    assert len({r["artifacts"]["source_artifacts_sha256"] for r in records}) == 1
    assert _tree_bytes(output) == before


def test_changed_derived_output_is_detected_and_never_used_as_input(tmp_path, monkeypatch):
    restricted, _provenance, block_file, output, _run = _complete_run(tmp_path, monkeypatch)
    experiment.finalize_existing_outputs(output, block_file, restricted_root=restricted)
    [derived] = _finalized_dirs(restricted)
    reference = _tree_bytes(derived)
    _rewrite_json(derived / "experiment_summary.json", lambda s: s.update(valid_block_count=1000))
    with pytest.raises(ValueError) as error:
        experiment.verify_finalized_output(derived, restricted_root=restricted)
    assert _rejection_reason(error) == ("ValueError", "Output artifacts do not match their recorded manifest.")
    # A new finalize derives again from the verified sources, not from the changed copy.
    experiment.finalize_existing_outputs(output, block_file, restricted_root=restricted)
    newest = next(d for d in _finalized_dirs(restricted) if d != derived)
    assert _tree_bytes(newest) == reference


@pytest.mark.parametrize("change", ["added-file", "removed-file"])
def test_derived_output_set_changes_are_detected(tmp_path, monkeypatch, change):
    restricted, _provenance, block_file, output, _run = _complete_run(tmp_path, monkeypatch)
    experiment.finalize_existing_outputs(output, block_file, restricted_root=restricted)
    [derived] = _finalized_dirs(restricted)
    if change == "added-file":
        (derived / "extra.txt").write_text("x", encoding="utf-8")
    else:
        (derived / "experiment_report.md").unlink()
    with pytest.raises(ValueError):
        experiment.verify_finalized_output(derived, restricted_root=restricted)


def test_verifier_rejects_a_directory_without_a_complete_record(tmp_path, monkeypatch):
    restricted, provenance, block_file, output, _run = _complete_run(tmp_path, monkeypatch)
    experiment.finalize_existing_outputs(output, block_file, restricted_root=restricted)
    [derived] = _finalized_dirs(restricted)
    record_path = provenance / f"token_limit_{derived.name[-32:]}.json"
    _rewrite_json(record_path, lambda r: r.update(status="failed", error_category="experiment_failure", artifacts=None))
    with pytest.raises(ValueError):
        experiment.verify_finalized_output(derived, restricted_root=restricted)
    with pytest.raises(ValueError):
        experiment.verify_finalized_output(output, restricted_root=restricted)   # a run output is not a finalized output


class _SimulatedCrash(BaseException):
    """Stands in for process death: it bypasses every ``except Exception`` cleanup."""


def test_finalize_interrupted_before_publish_is_recovered(tmp_path, monkeypatch):
    restricted, provenance, block_file, output, _run = _complete_run(tmp_path, monkeypatch)
    before = _tree_bytes(output)
    real_rename = experiment.os.rename

    def crash_on_publish(source, target):
        if Path(target).name.startswith(experiment.FINALIZED_OUTPUT_PREFIX):
            raise _SimulatedCrash()
        return real_rename(source, target)

    monkeypatch.setattr(experiment.os, "rename", crash_on_publish)
    with pytest.raises(_SimulatedCrash):
        experiment.finalize_existing_outputs(output, block_file, restricted_root=restricted)
    monkeypatch.setattr(experiment.os, "rename", real_rename)
    assert [r["status"] for r in _finalize_records(provenance)] == ["running"]
    assert len(list(restricted.glob(experiment.RUN_STAGING_PREFIX + "*"))) == 1

    report = experiment.recover_interrupted_operations(restricted)
    assert sorted((i["kind"], i["outcome"]) for i in report["items"]) == [
        ("operation_record", "marked_failed"), ("run_staging", "removed"),
    ]
    assert [(r["status"], r["error_category"]) for r in _finalize_records(provenance)] == [
        ("failed", "interrupted_operation"),
    ]
    assert _tree_bytes(output) == before and _finalized_dirs(restricted) == []
    experiment.finalize_existing_outputs(output, block_file, restricted_root=restricted)
    assert len(_finalized_dirs(restricted)) == 1


def test_finalize_interrupted_after_publish_is_marked_and_never_trusted(tmp_path, monkeypatch):
    restricted, provenance, block_file, output, _run = _complete_run(tmp_path, monkeypatch)
    before = _tree_bytes(output)
    real_write = experiment._write_provenance_state

    def crash_before_complete(record, **kwargs):
        if record["operation"] == "finalize" and record["status"] == "complete":
            raise _SimulatedCrash()
        return real_write(record, **kwargs)

    monkeypatch.setattr(experiment, "_write_provenance_state", crash_before_complete)
    with pytest.raises(_SimulatedCrash):
        experiment.finalize_existing_outputs(output, block_file, restricted_root=restricted)
    monkeypatch.setattr(experiment, "_write_provenance_state", real_write)
    [orphan] = _finalized_dirs(restricted)
    with pytest.raises(ValueError):
        experiment.verify_finalized_output(orphan, restricted_root=restricted)

    report = experiment.recover_interrupted_operations(restricted)
    assert report["status"] == "requires_manual_review"
    assert sorted((i["kind"], i["outcome"]) for i in report["items"]) == [
        ("operation_record", "marked_failed"), ("unverified_finalize_output", "manual_review_required"),
    ]
    assert (orphan / "INVALID_OUTPUT").is_file()
    assert _tree_bytes(output) == before
    # Recovery is repeatable and keeps reporting the untrusted directory until it is reviewed.
    again = experiment.inspect_interrupted_operations(restricted)
    assert [(i["kind"], i["outcome"]) for i in again["items"]] == [
        ("unverified_finalize_output", "manual_review_required"),
    ]
    # The sources stay valid: a new finalize still succeeds.
    experiment.finalize_existing_outputs(output, block_file, restricted_root=restricted)
    assert len(_finalized_dirs(restricted)) == 2


def test_failure_after_publish_withdraws_the_derived_output(tmp_path, monkeypatch):
    restricted, provenance, block_file, output, _run = _complete_run(tmp_path, monkeypatch)
    real_write = experiment._write_provenance_state

    def fail_complete(record, **kwargs):
        if record["operation"] == "finalize" and record["status"] == "complete":
            raise experiment._ProvenanceUpdateError("simulated")
        return real_write(record, **kwargs)

    monkeypatch.setattr(experiment, "_write_provenance_state", fail_complete)
    with pytest.raises(RuntimeError):
        experiment.finalize_existing_outputs(output, block_file, restricted_root=restricted)
    assert _finalized_dirs(restricted) == []
    assert [(r["status"], r["error_category"]) for r in _finalize_records(provenance)] == [
        ("failed", "provenance_update_failure"),
    ]


def test_finalize_rejects_a_finalized_directory_as_its_source(tmp_path, monkeypatch):
    restricted, _provenance, block_file, output, _run = _complete_run(tmp_path, monkeypatch)
    experiment.finalize_existing_outputs(output, block_file, restricted_root=restricted)
    [derived] = _finalized_dirs(restricted)
    with pytest.raises(RuntimeError) as error:
        experiment.finalize_existing_outputs(derived, block_file, restricted_root=restricted)
    assert _rejection_reason(error) == (
        "_OutputProvenanceMismatch", "Output is not the one recorded for this preparation.",
    )


def test_schema_2_running_record_is_left_for_manual_review(tmp_path, monkeypatch):
    # Written by a runner before artifact manifests existed; recovery never rewrites it.
    restricted, provenance, _block_file, _output, run_record_path = _complete_run(tmp_path, monkeypatch)
    record = _run_record(run_record_path)
    record.update(schema_version=experiment.LOCKED_RECORD_SCHEMA, status="running", artifacts=None)
    record.pop("artifacts")
    run_record_path.write_text(json.dumps(record), encoding="utf-8")
    before = run_record_path.read_bytes()
    report = experiment.recover_interrupted_operations(restricted)
    assert [(i["kind"], i["outcome"]) for i in report["items"]] == [
        ("legacy_operation_record", "manual_review_required"),
    ]
    assert run_record_path.read_bytes() == before


# --- the verifier re-proves the source chain -----------------------------
#
# A finalize record names its source run and a digest of that run's source
# manifest. verify_finalized_output must re-check that chain from the records
# and files on disk now, not trust what the finalize record says about them.

SOURCE_RECORD_MISSING = ("ValueError", "Source run provenance for this finalized output is missing or invalid.")
SOURCE_RECORD_MISMATCH = ("ValueError", "Source run provenance does not match the finalize record.")
SOURCE_DIGEST_MISMATCH = ("ValueError", "Source artifact manifest digest does not match the finalized output.")
CONSUMPTION_MISMATCH = ("ValueError", "Preparation consumption does not vouch for the source run.")
SOURCE_FILES_MISMATCH = ("ValueError", "Source artifacts no longer match their recorded manifest.")


def _finalized(tmp_path, monkeypatch):
    restricted, provenance, block_file, output, run_record_path = _complete_run(tmp_path, monkeypatch)
    experiment.finalize_existing_outputs(output, block_file, restricted_root=restricted)
    [derived] = _finalized_dirs(restricted)
    return restricted, provenance, output, run_record_path, derived


def test_verifier_reports_the_verified_source_chain(tmp_path, monkeypatch):
    restricted, _provenance, output, run_record_path, derived = _finalized(tmp_path, monkeypatch)
    result = experiment.verify_finalized_output(derived, restricted_root=restricted)
    run_record = _run_record(run_record_path)
    assert result["status"] == "verified"
    assert result["source_attempt_id"] == run_record["attempt_id"]
    assert result["source_file_count"] == len(run_record["artifacts"]["files"]) == len(_tree_bytes(output))
    # Verification writes nothing.
    assert experiment.verify_finalized_output(derived, restricted_root=restricted) == result


@pytest.mark.parametrize(("tamper", "reason"), [
    (lambda r: r.update(status="failed", error_category="experiment_failure"), SOURCE_RECORD_MISMATCH),
    (lambda r: r.update(operation="finalize", source_attempt_id="c" * 32), SOURCE_RECORD_MISMATCH),
    (lambda r: r.update(preparation_id="b" * 32), SOURCE_RECORD_MISMATCH),
    (lambda r: r["input_sha256"].update(raw_log="0" * 64), SOURCE_RECORD_MISMATCH),
    (lambda r: r.update(schema_version=2), SOURCE_RECORD_MISMATCH),
    (lambda r: r.update(artifacts=None), SOURCE_RECORD_MISMATCH),
    (lambda r: r["artifacts"]["files"].update({"experiment_report.md": "0" * 64}), SOURCE_DIGEST_MISMATCH),
], ids=["status-failed", "operation-finalize", "other-preparation", "other-inputs", "old-schema",
        "no-manifest", "manifest-hash-changed"])
def test_verifier_rejects_a_changed_source_run_record(tmp_path, monkeypatch, tamper, reason):
    restricted, _provenance, _output, run_record_path, derived = _finalized(tmp_path, monkeypatch)
    _rewrite_json(run_record_path, tamper)
    with pytest.raises(ValueError) as error:
        experiment.verify_finalized_output(derived, restricted_root=restricted)
    assert _rejection_reason(error) == reason


def test_verifier_rejects_a_missing_or_unreadable_source_run_record(tmp_path, monkeypatch):
    restricted, _provenance, _output, run_record_path, derived = _finalized(tmp_path, monkeypatch)
    run_record_path.write_text("not json", encoding="utf-8")
    with pytest.raises(ValueError) as error:
        experiment.verify_finalized_output(derived, restricted_root=restricted)
    assert _rejection_reason(error) == SOURCE_RECORD_MISSING
    run_record_path.unlink()
    with pytest.raises(ValueError) as error:
        experiment.verify_finalized_output(derived, restricted_root=restricted)
    assert _rejection_reason(error) == SOURCE_RECORD_MISSING


def test_verifier_rejects_a_finalize_record_redirected_to_another_run(tmp_path, monkeypatch):
    restricted, provenance, _output, _run_record_path, derived = _finalized(tmp_path, monkeypatch)
    record_path = provenance / f"token_limit_{derived.name[-32:]}.json"
    other = "d" * 32

    def redirect(record):
        record["source_attempt_id"] = other
        record["artifacts"]["source_attempt_id"] = other

    _rewrite_json(record_path, redirect)
    with pytest.raises(ValueError) as error:
        experiment.verify_finalized_output(derived, restricted_root=restricted)
    assert _rejection_reason(error) == SOURCE_RECORD_MISSING


@pytest.mark.parametrize("tamper", ["failed", "claimed", "other-attempt", "deleted"])
def test_verifier_rejects_a_consumption_record_that_no_longer_vouches(tmp_path, monkeypatch, tamper):
    restricted, _provenance, _output, _run_record_path, derived = _finalized(tmp_path, monkeypatch)
    path = _consumption_path(restricted)
    if tamper == "deleted":
        path.unlink()
    else:
        change = {"failed": {"status": "FAILED"}, "claimed": {"status": "CLAIMED"},
                  "other-attempt": {"attempt_id": "e" * 32}}[tamper]
        _rewrite_json(path, lambda record: record.update(change))
    with pytest.raises(ValueError) as error:
        experiment.verify_finalized_output(derived, restricted_root=restricted)
    assert _rejection_reason(error) == CONSUMPTION_MISMATCH


@pytest.mark.parametrize("tamper", ["changed-file", "added-file", "removed-file", "removed-directory"])
def test_verifier_rejects_source_artifacts_changed_after_finalize(tmp_path, monkeypatch, tamper):
    restricted, _provenance, output, _run_record_path, derived = _finalized(tmp_path, monkeypatch)
    if tamper == "changed-file":
        (output / "experiment_report.md").write_text("changed", encoding="utf-8")
    elif tamper == "added-file":
        (output / "extra.txt").write_text("x", encoding="utf-8")
    elif tamper == "removed-file":
        (output / "experiment_results.csv").unlink()
    else:
        for item in output.rglob("*"):
            if item.is_file():
                item.unlink()
        for item in sorted(output.rglob("*"), reverse=True):
            item.rmdir()
        output.rmdir()
    with pytest.raises(ValueError) as error:
        experiment.verify_finalized_output(derived, restricted_root=restricted)
    assert _rejection_reason(error) == SOURCE_FILES_MISMATCH


@pytest.mark.parametrize("target", ["source-run", "consumption", "finalize"])
def test_verifier_rejects_hard_linked_provenance_records(tmp_path, monkeypatch, target):
    restricted, provenance, _output, run_record_path, derived = _finalized(tmp_path, monkeypatch)
    path = {
        "source-run": run_record_path,
        "consumption": _consumption_path(restricted),
        "finalize": provenance / f"token_limit_{derived.name[-32:]}.json",
    }[target]
    os.link(path, tmp_path / "alias.json")       # a second name outside Restricted for the same file
    expected = {
        "source-run": SOURCE_RECORD_MISSING,
        "consumption": CONSUMPTION_MISMATCH,
        "finalize": ("ValueError", "Finalize provenance is not a regular file."),
    }[target]
    with pytest.raises(ValueError) as error:
        experiment.verify_finalized_output(derived, restricted_root=restricted)
    assert _rejection_reason(error) == expected


# --- a failure after the commit point keeps the output -----------------------

def _fail_snapshot_cleanup(monkeypatch):
    real = experiment.tempfile.TemporaryDirectory

    class HeldOpen(real):
        def __exit__(self, *args):
            super().__exit__(*args)
            raise PermissionError("synthetic: a snapshot file is still held")

    monkeypatch.setattr(experiment.tempfile, "TemporaryDirectory", HeldOpen)


def test_run_output_survives_a_snapshot_cleanup_failure(tmp_path, monkeypatch):
    with monkeypatch.context() as patch:
        _fail_snapshot_cleanup(patch)
        restricted, provenance, block_file, output, run_record_path = _complete_run(tmp_path, patch)
    assert _run_record(run_record_path)["status"] == "complete"
    assert json.loads(_consumption_path(restricted).read_text(encoding="utf-8"))["status"] == "CONSUMED"
    assert (output / "experiment_report.md").is_file()


def test_run_reports_the_leftover_snapshot_after_a_cleanup_failure(tmp_path, monkeypatch):
    from tests.llm import test_token_limit_experiment as helpers

    _evaluation, restricted, _inputs, _provenance, block_file = helpers._prepare_cli_inputs(tmp_path)
    helpers._install_fake_inputs(monkeypatch, rows=[helpers._row()], baseline=helpers._baseline())
    helpers._install_fake_analyzer(monkeypatch)
    _fail_snapshot_cleanup(monkeypatch)
    summary = experiment.run_experiment(block_file, restricted / "out", restricted_root=restricted)
    assert summary["cleanup_required"] == "snapshot_workspace"


def test_finalized_output_survives_a_snapshot_cleanup_failure(tmp_path, monkeypatch):
    restricted, _provenance, block_file, output, _run_record_path = _complete_run(tmp_path, monkeypatch)
    _fail_snapshot_cleanup(monkeypatch)
    summary = experiment.finalize_existing_outputs(output, block_file, restricted_root=restricted)
    assert summary["cleanup_required"] == "snapshot_workspace"
    [derived] = _finalized_dirs(restricted)
    assert experiment.verify_finalized_output(derived, restricted_root=restricted)["status"] == "verified"
