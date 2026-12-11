"""Operation lock, crash detection and recovery for the token-limit runner.

Real processes are started and really terminated (``os._exit`` and
``TerminateProcess``) to prove that Windows releases the operation lock on a
crash, that recovery refuses to touch a live run, and that single-use
consumption is never weakened. All data is synthetic; no Ollama call is made.
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from scripts import run_token_limit_experiment as experiment
from tests.llm.test_token_limit_experiment import (
    FakeAnalyzer,
    _baseline,
    _consumption_path,
    _prepare_cli_inputs,
    _rejection_reason,
    _row,
)

pytestmark = pytest.mark.skipif(os.name != "nt", reason="The operation lock uses Windows file sharing.")

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def hermetic_acl_and_inputs(monkeypatch):
    # The real DACL probe is covered by test_token_limit_ntfs_acl.py.
    monkeypatch.setattr(experiment, "_verify_windows_prepared_acl", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(experiment, "load_experiment_inputs", lambda *_a, **_k: ([_row()], _baseline()))
    monkeypatch.setattr(experiment, "_verify_evidence_without_details", lambda *_args: None)


@pytest.fixture
def analyzer_calls(monkeypatch):
    created = []
    monkeypatch.setattr(
        experiment, "_create_analyzer",
        lambda d, r: created.append(1) or FakeAnalyzer(d, r),
    )
    return created


_CHILD = textwrap.dedent('''
    import os, sys, time
    from pathlib import Path
    sys.path.insert(0, sys.argv[1])
    from scripts import run_token_limit_experiment as e
    from tests.llm.test_token_limit_experiment import _row, _baseline
    restricted, mode, ready = Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
    if sys.argv[5] != "real-acl":
        e._verify_windows_prepared_acl = lambda *a, **k: None
    e.load_experiment_inputs = lambda *a, **k: ([_row()], _baseline())
    e._verify_evidence_without_details = lambda *a: None

    def interrupted(verified, staging, **kwargs):
        (staging / "partial_results.json").write_text("{}", encoding="utf-8")
        ready.write_text("inside", encoding="utf-8")
        if mode == "crash":
            os._exit(97)          # no finally blocks, no handlers, no cleanup
        sys.stdin.read()          # stays alive until the parent terminates it
        os._exit(98)

    e._execute_verified = interrupted
    e.run_experiment(restricted / "Inputs" / "block_ids.txt", restricted / "interrupted-run", restricted_root=restricted)
''')


def _start_child(tmp_path, restricted, mode, *, real_acl=False):
    script = tmp_path / "interrupted_child.py"
    script.write_text(_CHILD, encoding="utf-8")
    ready = tmp_path / f"child-{mode}.ready"
    process = subprocess.Popen(
        [
            sys.executable, "-I", "-B", str(script), str(REPO_ROOT), str(restricted), mode, str(ready),
            "real-acl" if real_acl else "stub-acl",
        ],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    deadline = time.monotonic() + 120
    while not ready.exists():
        if process.poll() is not None and not ready.exists():
            raise AssertionError(process.stderr.read().decode("utf-8", errors="replace"))
        if time.monotonic() > deadline:
            process.kill()
            raise AssertionError("Child run did not reach the model stage.")
        time.sleep(0.05)
    return process


def _state(restricted):
    provenance = restricted / "Provenance"
    consumption = _consumption_path(restricted)
    run_records = [json.loads(p.read_text(encoding="utf-8")) for p in provenance.glob("token_limit_*.json")]
    return {
        "consumption": json.loads(consumption.read_text(encoding="utf-8"))["status"] if consumption.exists() else None,
        "runs": sorted((r["status"], r["error_category"]) for r in run_records),
        "snapshots": sorted(p.name for p in restricted.glob(experiment.SNAPSHOT_DIR_PREFIX + "*")),
        "staging": sorted(p.name for p in restricted.glob(experiment.RUN_STAGING_PREFIX + "*")),
        "recovery_records": sorted(p.name for p in provenance.glob(experiment.RECOVERY_RECORD_PREFIX + "*")),
    }


def _assert_interrupted_state(state):
    assert state["consumption"] == "CLAIMED"
    assert state["runs"] == [("running", None)]
    assert len(state["snapshots"]) == 1 and len(state["staging"]) == 1
    assert state["recovery_records"] == []


def _assert_recovered(restricted, report):
    state = _state(restricted)
    assert report["status"] == "recovered"
    assert state["consumption"] == "FAILED"          # never back to READY
    # Rejected replays leave their own failed records; only the interrupted
    # run is retired, and no record is left running.
    assert state["runs"].count(("failed", "interrupted_operation")) == 1
    assert all(status != "running" for status, _category in state["runs"])
    assert set(state["runs"]) <= {("failed", "interrupted_operation"), ("failed", "preparation_already_consumed")}
    assert state["snapshots"] == [] and state["staging"] == []
    assert state["recovery_records"] == [report["recovery_record"]]
    outcomes = sorted((item["kind"], item["outcome"]) for item in report["items"])
    assert outcomes == [
        ("consumption_record", "marked_failed"), ("operation_record", "marked_failed"),
        ("run_staging", "removed"), ("snapshot_workspace", "removed"),
    ]
    saved = json.loads((restricted / "Provenance" / report["recovery_record"]).read_text(encoding="utf-8"))
    assert saved["status"] == "recovered" and saved["items"] == report["items"]


def _assert_replay_rejected(restricted, analyzer_calls):
    with pytest.raises(experiment.TokenLimitExperimentError) as error:
        experiment.run_experiment(
            restricted / "Inputs" / "block_ids.txt", restricted / "replay", restricted_root=restricted,
        )
    assert error.value.category == "preparation_already_consumed"
    assert analyzer_calls == []
    assert not (restricted / "replay").exists()


# --- operation lock -------------------------------------------------------

def test_operation_lock_excludes_a_second_holder_and_is_reusable(tmp_path):
    _evaluation, restricted, *_ = _prepare_cli_inputs(tmp_path)
    with experiment._operation_lock(restricted):
        with pytest.raises(experiment._OperationBusyError):
            with experiment._operation_lock(restricted):
                pass
    with experiment._operation_lock(restricted):
        pass
    assert (restricted / experiment.OPERATION_LOCK_NAME).is_file()


def test_operation_lock_rejects_a_hard_linked_lock_file(tmp_path):
    _evaluation, restricted, *_ = _prepare_cli_inputs(tmp_path)
    target = restricted / "alias-target"
    target.write_bytes(b"")
    os.link(target, restricted / experiment.OPERATION_LOCK_NAME)
    with pytest.raises(ValueError, match="hard links"):
        with experiment._operation_lock(restricted):
            pytest.fail("A hard-linked lock must not be trusted.")


def test_run_is_refused_while_another_operation_holds_the_lock(tmp_path, analyzer_calls):
    _evaluation, restricted, _inputs, provenance, block_file = _prepare_cli_inputs(tmp_path)
    with experiment._operation_lock(restricted):
        with pytest.raises(experiment.TokenLimitExperimentError) as error:
            experiment.run_experiment(block_file, restricted / "blocked-run", restricted_root=restricted)
    assert error.value.category == "operation_in_progress"
    assert analyzer_calls == []
    assert not _consumption_path(restricted).exists()      # the package is still unclaimed
    assert list(restricted.glob(experiment.SNAPSHOT_DIR_PREFIX + "*")) == []
    # The package is still usable once the other operation has finished.
    experiment.run_experiment(block_file, restricted / "later-run", restricted_root=restricted)
    assert json.loads(_consumption_path(restricted).read_text(encoding="utf-8"))["status"] == "CONSUMED"


def test_finalize_is_refused_while_another_operation_holds_the_lock(tmp_path, analyzer_calls):
    _evaluation, restricted, _inputs, provenance, block_file = _prepare_cli_inputs(tmp_path)
    output = restricted / "finished-run"
    experiment.run_experiment(block_file, output, restricted_root=restricted)
    before = (output / "experiment_summary.json").read_bytes()
    with experiment._operation_lock(restricted):
        with pytest.raises(RuntimeError, match="Token-limit operation failed") as error:
            experiment.finalize_existing_outputs(output, block_file, restricted_root=restricted)
    assert _rejection_reason(error)[0] == "_OperationBusyError"
    assert (output / "experiment_summary.json").read_bytes() == before
    finalize = [
        json.loads(p.read_text(encoding="utf-8")) for p in provenance.glob("token_limit_*.json")
        if json.loads(p.read_text(encoding="utf-8"))["operation"] == "finalize"
    ]
    assert [(r["status"], r["error_category"]) for r in finalize] == [("failed", "operation_in_progress")]


# --- crash detection and recovery ----------------------------------------

def test_hard_crash_is_fail_closed_and_recovery_retires_it(tmp_path, analyzer_calls):
    _evaluation, restricted, *_ = _prepare_cli_inputs(tmp_path)
    child = _start_child(tmp_path, restricted, "crash")
    assert child.wait(timeout=60) == 97
    _assert_interrupted_state(_state(restricted))
    assert not (restricted / "interrupted-run").exists()

    # Inspection reports what would happen and changes nothing.
    before = _state(restricted)
    report = experiment.inspect_interrupted_operations(restricted)
    assert report["status"] == "recovery_available" and report["applied"] is False
    assert sorted(item["outcome"] for item in report["items"]) == [
        "would_mark_failed", "would_mark_failed", "would_remove", "would_remove",
    ]
    assert _state(restricted) == before

    # A crashed claim blocks replay even before recovery.
    _assert_replay_rejected(restricted, analyzer_calls)

    _assert_recovered(restricted, experiment.recover_interrupted_operations(restricted))
    _assert_replay_rejected(restricted, analyzer_calls)

    # Recovery is idempotent: a second pass finds nothing and writes nothing.
    again = experiment.recover_interrupted_operations(restricted)
    assert again == {"status": "clean", "applied": True, "items": []}
    assert len(_state(restricted)["recovery_records"]) == 1


def test_recovery_refuses_to_touch_a_live_run_and_proceeds_once_it_is_terminated(tmp_path, analyzer_calls):
    _evaluation, restricted, *_ = _prepare_cli_inputs(tmp_path)
    child = _start_child(tmp_path, restricted, "block")
    try:
        live = _state(restricted)
        _assert_interrupted_state(live)
        for operation in (experiment.inspect_interrupted_operations, experiment.recover_interrupted_operations):
            assert operation(restricted) == {"status": "active_operation", "applied": False, "items": []}
        assert _state(restricted) == live            # nothing of the live run was removed or changed
        staging = restricted / live["staging"][0]
        assert (staging / "partial_results.json").is_file()
    finally:
        child.kill()                                 # TerminateProcess: a forced, handler-free end
        child.wait(timeout=60)
    _assert_interrupted_state(_state(restricted))
    _assert_recovered(restricted, experiment.recover_interrupted_operations(restricted))
    _assert_replay_rejected(restricted, analyzer_calls)


def test_recovery_leaves_preparer_and_unrelated_entries_alone(tmp_path):
    _evaluation, restricted, *_ = _prepare_cli_inputs(tmp_path)
    prep_staging = restricted / ".token-limit-prep-staging-0123"
    prep_staging.mkdir()
    (prep_staging / "file.csv").write_text("synthetic", encoding="utf-8")
    prep_lock = restricted / ".token-limit-input-preparation.lock"
    prep_lock.write_bytes(b"")
    output = restricted / "someone-elses-output"
    output.mkdir()
    report = experiment.recover_interrupted_operations(restricted)
    assert report == {"status": "clean", "applied": True, "items": []}
    assert (prep_staging / "file.csv").is_file() and prep_lock.is_file() and output.is_dir()


def _make_junction(link, target):
    cmd = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "cmd.exe")
    result = subprocess.run(f'"{cmd}" /c mklink /J "{link}" "{target}"', capture_output=True, check=False)
    if result.returncode != 0 or not link.exists():
        pytest.skip("Junction creation is unavailable in this test environment.")


@pytest.mark.parametrize("placement", ["inside-snapshot", "as-staging-directory"])
def test_recovery_never_deletes_through_a_junction(tmp_path, placement):
    _evaluation, restricted, *_ = _prepare_cli_inputs(tmp_path)
    outside = tmp_path / "outside-precious"
    outside.mkdir()
    (outside / "keep.txt").write_text("must survive", encoding="utf-8")
    if placement == "inside-snapshot":
        workspace = restricted / f"{experiment.SNAPSHOT_DIR_PREFIX}abc"
        workspace.mkdir()
        (workspace / "raw_log.snapshot").write_text("synthetic", encoding="utf-8")
        link = workspace / "escape"
        kind = "snapshot_workspace"
    else:
        link = restricted / f"{experiment.RUN_STAGING_PREFIX}{'d' * 32}"
        workspace = link
        kind = "run_staging"
    _make_junction(link, outside)
    try:
        report = experiment.recover_interrupted_operations(restricted)
        assert report["status"] == "requires_manual_review"
        assert [(i["kind"], i["outcome"]) for i in report["items"]] == [(kind, "manual_review_required")]
        assert (outside / "keep.txt").read_text(encoding="utf-8") == "must survive"
        assert os.path.lexists(link) and workspace.exists()
    finally:
        os.rmdir(link)


def test_cleanup_failure_is_recorded_and_marked_for_review(tmp_path, monkeypatch):
    _evaluation, restricted, *_ = _prepare_cli_inputs(tmp_path)
    workspace = restricted / f"{experiment.RUN_STAGING_PREFIX}{'e' * 32}"
    workspace.mkdir()
    (workspace / "partial_results.json").write_text("{}", encoding="utf-8")

    def refuse(_path):
        raise PermissionError("synthetic removal failure")

    monkeypatch.setattr(experiment, "_remove_abandoned_tree", refuse)
    report = experiment.recover_interrupted_operations(restricted)
    assert report["status"] == "requires_manual_review"
    assert [(i["kind"], i["outcome"]) for i in report["items"]] == [("run_staging", "cleanup_failed")]
    assert (workspace / "INVALID_STAGING").is_file()
    saved = json.loads((restricted / "Provenance" / report["recovery_record"]).read_text(encoding="utf-8"))
    assert saved["status"] == "requires_manual_review" and saved["items"] == report["items"]


def test_invalid_consumption_record_is_left_untouched_for_review(tmp_path):
    _evaluation, restricted, *_ = _prepare_cli_inputs(tmp_path)
    path = _consumption_path(restricted)
    path.write_text('{"status": "CLAIMED"}', encoding="utf-8")
    report = experiment.recover_interrupted_operations(restricted)
    assert report["status"] == "requires_manual_review"
    assert [(i["kind"], i["outcome"]) for i in report["items"]] == [("consumption_record", "manual_review_required")]
    assert path.read_text(encoding="utf-8") == '{"status": "CLAIMED"}'


def test_claimed_package_with_published_output_is_retired_but_output_kept(tmp_path, analyzer_calls):
    # Simulates a crash after the output rename and before CONSUMED was written.
    _evaluation, restricted, _inputs, provenance, block_file = _prepare_cli_inputs(tmp_path)
    output = restricted / "published-run"
    experiment.run_experiment(block_file, output, restricted_root=restricted)
    path = _consumption_path(restricted)
    record = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps(dict(record, status="CLAIMED")), encoding="utf-8")

    report = experiment.recover_interrupted_operations(restricted)
    assert report["status"] == "requires_manual_review"
    assert sorted((i["kind"], i["outcome"]) for i in report["items"]) == [
        ("consumption_record", "marked_failed"), ("unverified_output", "manual_review_required"),
    ]
    assert json.loads(path.read_text(encoding="utf-8"))["status"] == "FAILED"
    assert (output / "experiment_summary.json").is_file() and (output / "INVALID_OUTPUT").is_file()
    with pytest.raises(ValueError) as error:
        experiment.finalize_existing_outputs(output, block_file, restricted_root=restricted)
    assert _rejection_reason(error) == ("ValueError", "Preparation consumption state does not permit this operation.")


def test_finished_and_failed_runs_need_no_recovery(tmp_path, monkeypatch):
    _evaluation, restricted, _inputs, _provenance, block_file = _prepare_cli_inputs(tmp_path)
    monkeypatch.setattr(experiment, "_create_analyzer", lambda d, r: (_ for _ in ()).throw(RuntimeError("model down")))
    with pytest.raises(experiment.TokenLimitExperimentError):
        experiment.run_experiment(block_file, restricted / "failed-run", restricted_root=restricted)
    assert json.loads(_consumption_path(restricted).read_text(encoding="utf-8"))["status"] == "FAILED"
    assert experiment.inspect_interrupted_operations(restricted) == {
        "status": "clean", "applied": False, "items": [],
    }


# --- command line ---------------------------------------------------------

def test_cli_recovery_exit_codes(tmp_path, capsys):
    evaluation, restricted, *_ = _prepare_cli_inputs(tmp_path)
    args = ["--evaluation-root", str(evaluation)]
    assert experiment.main([*args, "--inspect-interrupted"]) == 0
    with experiment._operation_lock(restricted):
        assert experiment.main([*args, "--recover-interrupted"]) == 3
    assert "operation_in_progress; nothing was changed" in capsys.readouterr().err
    _consumption_path(restricted).write_text("not json", encoding="utf-8")
    assert experiment.main([*args, "--recover-interrupted"]) == 4
    assert "manual review is required" in capsys.readouterr().err


@pytest.mark.parametrize("extra", [
    ["--inspect-interrupted", "--recover-interrupted"],
    ["--recover-interrupted", "--block-id-file", "x.txt"],
    ["--inspect-interrupted", "--store-raw-responses"],
    [],
])
def test_cli_rejects_mixed_or_missing_options(tmp_path, extra):
    evaluation, *_ = _prepare_cli_inputs(tmp_path)
    with pytest.raises(SystemExit) as error:
        experiment.main(["--evaluation-root", str(evaluation), *extra])
    assert error.value.code == 2


# --- leftovers of runners without the operation lock ---------------------

def test_legacy_work_directories_are_never_removed(tmp_path):
    _evaluation, restricted, *_ = _prepare_cli_inputs(tmp_path)
    legacy_snapshot = restricted / ".token-limit-snapshot-abc123"
    legacy_staging = restricted / f".token-limit-run-staging-{'f' * 32}"
    for directory in (legacy_snapshot, legacy_staging):
        directory.mkdir()
        (directory / "data.snapshot").write_text("synthetic", encoding="utf-8")
    for operation in (experiment.inspect_interrupted_operations, experiment.recover_interrupted_operations):
        report = operation(restricted)
        assert report["status"] == "requires_manual_review"
        assert sorted((i["kind"], i["outcome"]) for i in report["items"]) == [
            ("legacy_run_staging", "manual_review_required"),
            ("legacy_snapshot_workspace", "manual_review_required"),
        ]
    assert (legacy_snapshot / "data.snapshot").is_file() and (legacy_staging / "data.snapshot").is_file()


def _inputs_manifest_hash(restricted):
    return hashlib.sha256((restricted / "Inputs" / experiment.PREPARATION_MANIFEST_NAME).read_bytes()).hexdigest()


def _legacy_records(restricted, status="CLAIMED", run_status="running"):
    consumption = _consumption_path(restricted)
    consumption.write_text(json.dumps({
        "schema_version": 1, "preparation_id": "a" * 32, "manifest_sha256": _inputs_manifest_hash(restricted),
        "attempt_id": "c" * 32, "output_name": "legacy-run", "status": status,
        "claimed_at_utc": "2026-12-01T00:00:00+00:00", "updated_at_utc": "2026-12-01T00:00:00+00:00",
    }), encoding="utf-8")
    run = restricted / "Provenance" / f"token_limit_{'c' * 32}.json"
    run.write_text(json.dumps({"schema_version": 1, "attempt_id": "c" * 32, "status": run_status}), encoding="utf-8")
    return consumption, run


def test_legacy_claim_and_running_record_are_reported_not_rewritten(tmp_path):
    _evaluation, restricted, *_ = _prepare_cli_inputs(tmp_path)
    consumption, run = _legacy_records(restricted)
    before = (consumption.read_bytes(), run.read_bytes())
    report = experiment.recover_interrupted_operations(restricted)
    assert report["status"] == "requires_manual_review"
    assert sorted((i["kind"], i["outcome"]) for i in report["items"]) == [
        ("legacy_consumption_record", "manual_review_required"),
        ("legacy_operation_record", "manual_review_required"),
    ]
    assert (consumption.read_bytes(), run.read_bytes()) == before


def test_finished_legacy_records_need_no_review(tmp_path):
    _evaluation, restricted, *_ = _prepare_cli_inputs(tmp_path)
    _legacy_records(restricted, status="CONSUMED", run_status="complete")
    assert experiment.inspect_interrupted_operations(restricted)["status"] == "clean"


# --- retiring Inputs before a new Prepare --------------------------------

def _finished_run(tmp_path, analyzer_calls):
    _evaluation, restricted, _inputs, provenance, block_file = _prepare_cli_inputs(tmp_path)
    output = restricted / "finished-run"
    experiment.run_experiment(block_file, output, restricted_root=restricted)
    return restricted, provenance, block_file, output


def _retirement_records(provenance):
    return [json.loads(p.read_text(encoding="utf-8")) for p in provenance.glob(experiment.RETIREMENT_RECORD_PREFIX + "*")]


def test_consumed_package_inputs_are_retired_and_everything_else_kept(tmp_path, analyzer_calls):
    restricted, provenance, _block_file, output = _finished_run(tmp_path, analyzer_calls)
    provenance_before = sorted(p.name for p in provenance.iterdir())
    report = experiment.retire_inputs(restricted)
    assert report == {
        "preparation_id": "a" * 32, "package_state": "CONSUMED", "status": "retired",
        "inputs_removed": True, "retired_directory": None,
    }
    assert not (restricted / "Inputs").exists()                       # a new Prepare can publish
    assert not list(restricted.glob(experiment.RETIRED_INPUTS_PREFIX + "*"))
    assert (output / "experiment_summary.json").is_file()            # outputs are kept
    after = sorted(p.name for p in provenance.iterdir())
    assert [n for n in after if n not in provenance_before] == [
        n for n in after if n.startswith(experiment.RETIREMENT_RECORD_PREFIX)
    ]
    assert set(provenance_before) <= set(after)                      # nothing under Provenance removed
    assert [(r["package_state"], r["inputs_removed"]) for r in _retirement_records(provenance)] == [("CONSUMED", True)]
    assert experiment.retire_inputs(restricted) == {"status": "no_inputs"}


def test_failed_package_inputs_can_be_retired(tmp_path, monkeypatch):
    _evaluation, restricted, _inputs, _provenance, block_file = _prepare_cli_inputs(tmp_path)
    monkeypatch.setattr(experiment, "_create_analyzer", lambda d, r: (_ for _ in ()).throw(RuntimeError("model down")))
    with pytest.raises(experiment.TokenLimitExperimentError):
        experiment.run_experiment(block_file, restricted / "failed-run", restricted_root=restricted)
    assert experiment.retire_inputs(restricted)["package_state"] == "FAILED"
    assert not (restricted / "Inputs").exists()


@pytest.mark.parametrize("lock_name", ["operation", "preparation"])
def test_retirement_is_refused_while_a_run_or_prepare_is_active(tmp_path, analyzer_calls, lock_name):
    restricted, _provenance, _block_file, _output = _finished_run(tmp_path, analyzer_calls)
    name = experiment.OPERATION_LOCK_NAME if lock_name == "operation" else experiment.PREPARATION_LOCK_NAME
    with experiment._operation_lock(restricted, name):
        assert experiment.retire_inputs(restricted) == {"status": "active_operation"}
    assert (restricted / "Inputs" / "block_ids.txt").is_file()


def test_claimed_package_is_refused_until_recovery_has_run(tmp_path, analyzer_calls):
    _evaluation, restricted, *_ = _prepare_cli_inputs(tmp_path)
    child = _start_child(tmp_path, restricted, "crash")
    child.wait(timeout=60)
    report = experiment.retire_inputs(restricted)
    assert report["status"] == "refused" and report["reason"] == "package_claimed_run_recovery_first"
    assert (restricted / "Inputs" / "block_ids.txt").is_file()
    experiment.recover_interrupted_operations(restricted)
    assert experiment.retire_inputs(restricted)["package_state"] == "FAILED"


def test_unused_package_needs_explicit_consent_and_is_spent_first(tmp_path, analyzer_calls):
    _evaluation, restricted, inputs, _provenance, block_file = _prepare_cli_inputs(tmp_path)
    backup = tmp_path / "inputs-backup"
    shutil.copytree(inputs, backup)
    report = experiment.retire_inputs(restricted)
    assert report["status"] == "refused" and report["reason"] == "package_unused"
    assert (inputs / "block_ids.txt").is_file() and not _consumption_path(restricted).exists()

    report = experiment.retire_inputs(restricted, include_unused=True)
    assert report["status"] == "retired" and report["package_state"] == "UNUSED_SPENT"
    assert json.loads(_consumption_path(restricted).read_text(encoding="utf-8"))["status"] == "FAILED"
    # Restoring the Inputs from a backup does not make the package runnable again.
    shutil.copytree(backup, inputs)
    _assert_replay_rejected(restricted, analyzer_calls)


def test_legacy_claim_blocks_retirement_for_manual_review(tmp_path):
    _evaluation, restricted, *_ = _prepare_cli_inputs(tmp_path)
    _legacy_records(restricted)
    report = experiment.retire_inputs(restricted, include_unused=True)
    assert report["status"] == "requires_manual_review" and report["reason"] == "legacy_claim"
    assert (restricted / "Inputs" / "block_ids.txt").is_file()


def test_invalid_consumption_record_blocks_retirement(tmp_path):
    _evaluation, restricted, *_ = _prepare_cli_inputs(tmp_path)
    _consumption_path(restricted).write_text("not json", encoding="utf-8")
    report = experiment.retire_inputs(restricted, include_unused=True)
    assert report["status"] == "requires_manual_review" and report["reason"] == "consumption_record_invalid"
    assert (restricted / "Inputs" / "block_ids.txt").is_file()


def test_inputs_containing_a_junction_are_not_retired(tmp_path, analyzer_calls):
    restricted, *_ = _finished_run(tmp_path, analyzer_calls)
    outside = tmp_path / "outside-precious"
    outside.mkdir()
    (outside / "keep.txt").write_text("must survive", encoding="utf-8")
    link = restricted / "Inputs" / "escape"
    _make_junction(link, outside)
    try:
        report = experiment.retire_inputs(restricted)
        assert report == {"status": "requires_manual_review", "reason": "inputs_not_plain_directory"}
        assert (outside / "keep.txt").is_file() and (restricted / "Inputs" / "block_ids.txt").is_file()
    finally:
        os.rmdir(link)


def test_removal_failure_leaves_a_marked_directory_that_recovery_finishes(tmp_path, analyzer_calls, monkeypatch):
    restricted, provenance, *_ = _finished_run(tmp_path, analyzer_calls)
    real_remove = experiment._remove_abandoned_tree
    monkeypatch.setattr(experiment, "_remove_abandoned_tree", lambda _p: (_ for _ in ()).throw(PermissionError("busy")))
    report = experiment.retire_inputs(restricted)
    retired = restricted / f"{experiment.RETIRED_INPUTS_PREFIX}{'a' * 32}"
    assert report["status"] == "requires_manual_review" and report["inputs_removed"] is False
    assert report["retired_directory"] == retired.name
    assert not (restricted / "Inputs").exists() and (retired / "INVALID_STAGING").is_file()
    assert [r["inputs_removed"] for r in _retirement_records(provenance)] == [False]
    monkeypatch.setattr(experiment, "_remove_abandoned_tree", real_remove)
    recovered = experiment.recover_interrupted_operations(restricted)
    assert [(i["kind"], i["outcome"]) for i in recovered["items"]] == [("retired_inputs", "removed")]
    assert not retired.exists()


def test_cli_retire_inputs_exit_codes(tmp_path, analyzer_calls, capsys):
    restricted, *_ = _finished_run(tmp_path, analyzer_calls)
    args = ["--evaluation-root", str(restricted.parent)]
    with experiment._operation_lock(restricted):
        assert experiment.main([*args, "--retire-inputs"]) == 3
    assert experiment.main([*args, "--retire-inputs"]) == 0
    assert experiment.main([*args, "--retire-inputs"]) == 0          # no_inputs
    with pytest.raises(SystemExit) as error:
        experiment.main([*args, "--include-unused"])
    assert error.value.code == 2
    capsys.readouterr()


# --- retirement requires provenance that names exactly this package -----

def _ready_record_path(restricted):
    return restricted / "Provenance" / f"{experiment.PREPARATION_RECORD_PREFIX}{'a' * 32}{experiment.PREPARATION_RECORD_SUFFIX}"


def _rewrite_json(path, change):
    record = json.loads(path.read_text(encoding="utf-8"))
    change(record)
    path.write_text(json.dumps(record), encoding="utf-8")


def _assert_nothing_retired(restricted, report, reason):
    assert report["status"] == "requires_manual_review" and report["reason"] == reason
    assert (restricted / "Inputs" / "block_ids.txt").is_file()
    assert not list(restricted.glob(experiment.RETIRED_INPUTS_PREFIX + "*"))
    assert not list((restricted / "Provenance").glob(experiment.RETIREMENT_RECORD_PREFIX + "*"))


@pytest.mark.parametrize("change", [
    lambda r: r.update(manifest_sha256="0" * 64),
    lambda r: r.update(status="CONSUMED"),
    lambda r: r.update(preparation_id="b" * 32),
    lambda r: r.update(schema_version=2),
    lambda r: r.pop("generated_at_utc"),
    lambda r: r.update(extra=1),
], ids=["hash-mismatch", "not-ready", "other-package", "wrong-schema", "missing-field", "extra-field"])
def test_mismatched_ready_record_blocks_retirement(tmp_path, analyzer_calls, change):
    restricted, *_ = _finished_run(tmp_path, analyzer_calls)
    _rewrite_json(_ready_record_path(restricted), change)
    _assert_nothing_retired(restricted, experiment.retire_inputs(restricted), "preparation_record_mismatch")


def test_missing_ready_record_blocks_retirement(tmp_path, analyzer_calls):
    restricted, *_ = _finished_run(tmp_path, analyzer_calls)
    _ready_record_path(restricted).unlink()
    _assert_nothing_retired(
        restricted, experiment.retire_inputs(restricted, include_unused=True), "preparation_record_mismatch",
    )


def test_unreadable_ready_record_blocks_retirement(tmp_path, analyzer_calls):
    restricted, *_ = _finished_run(tmp_path, analyzer_calls)
    _ready_record_path(restricted).write_text("{not json", encoding="utf-8")
    _assert_nothing_retired(restricted, experiment.retire_inputs(restricted), "preparation_record_mismatch")


def test_inputs_manifest_changed_after_run_blocks_retirement(tmp_path, analyzer_calls):
    # The Inputs manifest no longer matches what the package recorded.
    restricted, *_ = _finished_run(tmp_path, analyzer_calls)
    manifest = restricted / "Inputs" / experiment.PREPARATION_MANIFEST_NAME
    manifest.write_bytes(manifest.read_bytes() + b" ")
    _assert_nothing_retired(restricted, experiment.retire_inputs(restricted), "preparation_record_mismatch")


@pytest.mark.parametrize("change", [
    lambda r: r.update(manifest_sha256="0" * 64),
    lambda r: r.update(preparation_id="b" * 32),
    lambda r: r.update(status="READY"),
    lambda r: r.update(schema_version=3),
    lambda r: r.pop("attempt_id"),
], ids=["hash-mismatch", "other-package", "invalid-status", "unknown-schema", "missing-field"])
def test_mismatched_consumption_record_blocks_retirement(tmp_path, analyzer_calls, change):
    restricted, *_ = _finished_run(tmp_path, analyzer_calls)
    _rewrite_json(_consumption_path(restricted), change)
    _assert_nothing_retired(
        restricted, experiment.retire_inputs(restricted, include_unused=True), "consumption_record_invalid",
    )


@pytest.mark.parametrize("change", [
    lambda r: r.update(manifest_sha256="0" * 64),
    lambda r: r.pop("attempt_id"),
], ids=["hash-mismatch", "missing-field"])
def test_mismatched_legacy_consumption_record_blocks_retirement(tmp_path, change):
    _evaluation, restricted, *_ = _prepare_cli_inputs(tmp_path)
    consumption, _run = _legacy_records(restricted, status="CONSUMED", run_status="complete")
    _rewrite_json(consumption, change)
    _assert_nothing_retired(restricted, experiment.retire_inputs(restricted), "consumption_record_invalid")


def test_finished_legacy_package_can_be_retired(tmp_path):
    _evaluation, restricted, *_ = _prepare_cli_inputs(tmp_path)
    _legacy_records(restricted, status="CONSUMED", run_status="complete")
    assert experiment.retire_inputs(restricted)["package_state"] == "CONSUMED"
    assert not (restricted / "Inputs").exists()


def test_retirement_record_is_typed_and_lock_aware(tmp_path, analyzer_calls):
    restricted, provenance, *_ = _finished_run(tmp_path, analyzer_calls)
    manifest_hash = _inputs_manifest_hash(restricted)
    experiment.retire_inputs(restricted)
    [record] = _retirement_records(provenance)
    assert record["record_type"] == experiment.RETIREMENT_RECORD_TYPE
    assert record["schema_version"] == experiment.LOCKED_RECORD_SCHEMA
    assert record["manifest_sha256"] == manifest_hash
    # Recovery never reads it as a consumption or run record.
    assert experiment.inspect_interrupted_operations(restricted)["status"] == "clean"
