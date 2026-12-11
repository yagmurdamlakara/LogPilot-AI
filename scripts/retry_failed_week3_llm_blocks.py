"""Retry only failed Week 3 HDFS explanations and isolate raw diagnostics."""
from __future__ import annotations

import argparse
import base64
import csv
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.privacy import EvidenceRedactor, RedactedBlockEvidence  # noqa: E402

DEFAULT_SELECTED = ROOT / "reports/week3_llm_evaluation/selected_blocks.csv"
DEFAULT_PREVIOUS = ROOT / "reports/week3_llm_evaluation/llm_explanations.json"
DEFAULT_PREDICTIONS = ROOT / "experiments/strict_temporal_train_only/batch_20261123T062337Z/seed_22/test_predictions.csv"
DEFAULT_RAW_LOG = ROOT / "data/raw/HDFS/HDFS.log"
DEFAULT_OUTPUT = ROOT / "reports/week3_llm_evaluation/retry_failed_blocks"
REQUIRED_ATTEMPTS = 2


class DiagnosticPersistenceError(RuntimeError):
    """Raised when a raw response cannot be durably written to the private store."""


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def _write_json_atomic(path: Path, value: Any) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_failed_inputs(
    selected_path: Path,
    previous_path: Path,
    predictions_path: Path,
) -> list[dict[str, Any]]:
    """Join prior failures to selected IDs and unchanged seed-22 LR predictions."""
    with selected_path.open("r", encoding="utf-8-sig", newline="") as stream:
        selected_rows = list(csv.DictReader(stream))
    selected_by_id = {row.get("block_id"): row for row in selected_rows}
    if len(selected_by_id) != len(selected_rows) or not selected_rows:
        raise ValueError("Selected block list is empty or contains duplicate block IDs.")

    previous = _read_json(previous_path)
    if not isinstance(previous, list):
        raise ValueError("Previous explanation file must contain a JSON array.")
    previous_by_id = {row.get("block_id"): row for row in previous if isinstance(row, dict)}
    if len(previous_by_id) != len(previous) or set(previous_by_id) != set(selected_by_id):
        raise ValueError("Prior explanation records do not exactly match the selected block list.")

    failed = [previous_by_id[key] for key in selected_by_id if previous_by_id[key].get("status") != "success"]
    if len(failed) != 10:
        raise ValueError(f"Expected exactly 10 prior failures; found {len(failed)}.")
    if any(len(row.get("attempt_history", [])) != REQUIRED_ATTEMPTS for row in failed):
        raise ValueError("Each failed block must have exactly two historical attempts.")

    predictions: dict[str, dict[str, str]] = {}
    with predictions_path.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row.get("model") == "logistic_regression":
                block_id = row.get("block_id")
                if block_id in predictions:
                    raise ValueError(f"Duplicate Logistic Regression prediction for {block_id}.")
                predictions[block_id] = row

    result = []
    for old in failed:
        block_id = old.get("block_id")
        selected = selected_by_id[block_id]
        prediction = predictions.get(block_id)
        if prediction is None:
            raise ValueError(f"Seed-22 Logistic Regression prediction missing for {block_id}.")
        expected = (str(int(old["model_prediction"])), str(float(old["anomaly_score"])))
        actual = (prediction["prediction"], str(float(prediction["anomaly_score"])))
        if actual != expected or prediction.get("threshold") != selected.get("threshold"):
            raise ValueError(f"Seed-22 prediction/threshold mismatch for {block_id}.")
        result.append({
            "block_id": block_id,
            "model_prediction": int(old["model_prediction"]),
            "anomaly_score": float(old["anomaly_score"]),
            "ground_truth_label": int(old["ground_truth_label"]),
            "raw_log_line_count": int(old["raw_log_line_count"]),
            "previous_status": old["status"],
            "previous_error_type": old.get("error_type"),
            # Historical error text can contain echoed prompt/evidence. Preserve
            # its type/status metadata but do not copy arbitrary text forward.
            "previous_error": None,
            "previous_attempt_count": len(old.get("attempt_history", [])),
            "previous_raw_log_lines": old.get("raw_log_lines"),
        })
    return result


def verify_and_load_evidence(rows: list[dict[str, Any]], raw_log: Path) -> None:
    """Use the application's original bounded first-block-ID extractor and verify stored evidence."""
    from src.inference.predictor import LogPilotPredictor

    ids = {row["block_id"] for row in rows}
    extracted = LogPilotPredictor.extract_block_evidence(raw_log, ids, max_lines_per_block=100)
    for row in rows:
        original = row.pop("previous_raw_log_lines")
        if not isinstance(original, list) or not original:
            raise ValueError(f"Historical raw evidence missing for {row['block_id']}.")
        if extracted.get(row["block_id"]) != original:
            raise ValueError(f"Current HDFS evidence differs from the original batch for {row['block_id']}.")
        row["log_lines"] = extracted[row["block_id"]]


def windows_powershell_executable() -> str:
    """Return the in-box Windows PowerShell 5.1 path without consulting PATH.

    ACL verification must not depend on PATH order or on an optional pwsh
    installation, so the system directory is queried from the Windows API.
    """
    if os.name != "nt":
        raise RuntimeError("Windows PowerShell is available only on Windows.")
    import ctypes

    buffer = ctypes.create_unicode_buffer(32768)
    length = ctypes.windll.kernel32.GetSystemDirectoryW(buffer, len(buffer))
    if not 0 < length < len(buffer):
        raise RuntimeError("Windows system directory could not be resolved.")
    executable = Path(buffer.value) / "WindowsPowerShell" / "v1.0" / "powershell.exe"
    if not executable.is_file():
        raise RuntimeError("Windows PowerShell runtime is unavailable.")
    return str(executable)


def windows_powershell_environment(executable: str) -> dict[str, str]:
    """Return the environment for a Windows PowerShell 5.1 child process.

    ``PSModulePath`` is replaced by the in-box module directory next to
    ``executable``. An inherited value can point at PowerShell 7 modules,
    which Windows PowerShell 5.1 cannot load (``Get-Acl`` then fails with
    CouldNotAutoloadMatchingModule), or at any other directory whose modules
    would run inside the ACL check. Windows PowerShell may still add its
    default system and user locations; it never sees the inherited ones.
    """
    environment = {key: value for key, value in os.environ.items() if key.upper() != "PSMODULEPATH"}
    environment["PSModulePath"] = str(Path(executable).parent / "Modules")
    return environment


def secure_raw_response_directory(raw_dir: Path) -> dict[str, Any]:
    """Create a protected raw-response directory and verify its complete DACL tree.

    An existing directory is never repaired here: it and all descendants must
    already satisfy policy or the operation fails without writing raw output.
    The embedded script uses only Windows PowerShell 5.1 / .NET Framework APIs.
    """
    if os.name != "nt":
        raise RuntimeError("Raw response ACL setup is implemented only for Windows.")
    path_b64 = base64.b64encode(str(raw_dir.resolve()).encode("utf-8")).decode("ascii")
    powershell = windows_powershell_executable()
    script = r'''
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
try {
    $p = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('__PATH_B64__'))
    $userSid = [Security.Principal.WindowsIdentity]::GetCurrent().User
    if ($null -eq $userSid) { throw 'No current-user SID' }
    $systemSid = New-Object Security.Principal.SecurityIdentifier('S-1-5-18')
    $adminsSid = New-Object Security.Principal.SecurityIdentifier('S-1-5-32-544')
    $full = [int][Security.AccessControl.FileSystemRights]::FullControl
    $inherit = [Security.AccessControl.InheritanceFlags]::ContainerInherit -bor [Security.AccessControl.InheritanceFlags]::ObjectInherit

    if (-not [IO.Directory]::Exists($p)) {
        $parent = [IO.Directory]::GetParent($p)
        if ($null -eq $parent -or -not [IO.Directory]::Exists($parent.FullName)) { throw 'Archive parent is missing' }
        $secureAcl = New-Object Security.AccessControl.DirectorySecurity
        $secureAcl.SetAccessRuleProtection($true, $false)
        foreach ($sid in @($userSid, $systemSid, $adminsSid)) {
            $rule = New-Object Security.AccessControl.FileSystemAccessRule(
                $sid, [Security.AccessControl.FileSystemRights]::FullControl, $inherit,
                [Security.AccessControl.PropagationFlags]::None, [Security.AccessControl.AccessControlType]::Allow
            )
            $secureAcl.AddAccessRule($rule)
        }
        # The DACL is attached as the directory is created; no default-ACL window.
        # Directory.CreateDirectory(string, DirectorySecurity) is the .NET Framework API.
        $null = [IO.Directory]::CreateDirectory($p, $secureAcl)
    }

    $rootInfo = New-Object IO.DirectoryInfo($p)
    if (-not $rootInfo.Exists -or (($rootInfo.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0)) { throw 'Archive root is not a normal directory' }
    $paths = @($p)
    $children = @(Get-ChildItem -LiteralPath $p -Force -Recurse -ErrorAction Stop)
    foreach ($child in $children) {
        if (($child.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0) { throw 'Reparse point in archive tree' }
        $paths += $child.FullName
    }
    $items = @()
    foreach ($itemPath in $paths) {
        $acl = Get-Acl -LiteralPath $itemPath -ErrorAction Stop
        $rules = @($acl.GetAccessRules($true, $true, [Security.Principal.SecurityIdentifier]))
        $encodedRules = @()
        foreach ($rule in $rules) {
            $encodedRules += [pscustomobject]@{
                sid = $rule.IdentityReference.Value
                access_type = $rule.AccessControlType.ToString()
                rights = [int]$rule.FileSystemRights
                inherited = [bool]$rule.IsInherited
                inheritance_flags = $rule.InheritanceFlags.ToString()
                propagation_flags = $rule.PropagationFlags.ToString()
            }
        }
        $ownerSid = $acl.GetOwner([Security.Principal.SecurityIdentifier]).Value
        # [IO.Path]::GetRelativePath is unavailable in .NET Framework; every
        # enumerated path is a descendant of $p, so strip that prefix exactly.
        $rootPrefix = $p.TrimEnd('\')
        if ($itemPath -eq $p) { $relative = '.' }
        elseif ($itemPath.StartsWith($rootPrefix + '\', [StringComparison]::OrdinalIgnoreCase)) {
            $relative = $itemPath.Substring($rootPrefix.Length + 1)
        }
        else { throw 'Archive item escaped its root' }
        $items += [pscustomobject]@{
            relative = $relative
            is_directory = [IO.Directory]::Exists($itemPath)
            protected = [bool]$acl.AreAccessRulesProtected
            owner_sid = $ownerSid
            rules = @($encodedRules)
        }
    }
    $payload = [pscustomobject]@{ current_user_sid = $userSid.Value; full_control_mask = $full; items = @($items) }
    [Console]::Out.WriteLine((ConvertTo-Json -InputObject $payload -Depth 8 -Compress))
} catch {
    [Console]::Error.WriteLine('ACL_OPERATION_FAILED')
    exit 1
}
'''.replace("__PATH_B64__", path_b64)
    encoded_script = base64.b64encode(script.encode("utf-16le")).decode("ascii")
    try:
        completed = subprocess.run(
            [powershell, "-NoLogo", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded_script],
            capture_output=True,
            check=False,
            timeout=60,
            env=windows_powershell_environment(powershell),
        )
        if completed.returncode != 0:
            raise RuntimeError("Windows ACL operation failed.")
        payload_text = completed.stdout.decode("utf-8", errors="strict")
        payload = json.loads(payload_text)
    except (OSError, subprocess.TimeoutExpired, UnicodeDecodeError, json.JSONDecodeError):
        raise RuntimeError("Windows ACL result could not be read and verified.") from None
    except RuntimeError:
        raise
    _validate_raw_response_acl_payload(payload)
    return payload


_FULL_CONTROL_MASK = 2032127
_SYSTEM_SID = "S-1-5-18"
_ADMINISTRATORS_SID = "S-1-5-32-544"


def _validate_raw_response_acl_payload(payload: Any) -> None:
    """Validate a SID-based ACL snapshot returned by Windows Security APIs."""
    if not isinstance(payload, dict) or payload.get("full_control_mask") != _FULL_CONTROL_MASK:
        raise RuntimeError("Raw-response ACL verification failed.")
    user_sid = payload.get("current_user_sid")
    if not isinstance(user_sid, str) or not user_sid.startswith("S-"):
        raise RuntimeError("Raw-response ACL verification failed.")
    expected = {user_sid, _SYSTEM_SID, _ADMINISTRATORS_SID}
    items = payload.get("items")
    if not isinstance(items, list) or not items or items[0].get("relative") != ".":
        raise RuntimeError("Raw-response ACL verification failed.")
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            raise RuntimeError("Raw-response ACL verification failed.")
        root = index == 0
        if not isinstance(item.get("is_directory"), bool):
            raise RuntimeError("Raw-response ACL verification failed.")
        if item.get("owner_sid") not in expected:
            raise RuntimeError("Raw-response ACL verification failed.")
        if root and (not item["is_directory"] or item.get("protected") is not True):
            raise RuntimeError("Raw-response ACL verification failed.")
        if not root and item.get("protected") is not False:
            raise RuntimeError("Raw-response ACL verification failed.")
        rules = item.get("rules")
        if not isinstance(rules, list) or len(rules) != len(expected):
            raise RuntimeError("Raw-response ACL verification failed.")
        seen: set[str] = set()
        for rule in rules:
            if not isinstance(rule, dict):
                raise RuntimeError("Raw-response ACL verification failed.")
            sid = rule.get("sid")
            if sid not in expected or sid in seen:
                raise RuntimeError("Raw-response ACL verification failed.")
            seen.add(sid)
            if rule.get("access_type") != "Allow" or rule.get("rights") != _FULL_CONTROL_MASK:
                raise RuntimeError("Raw-response ACL verification failed.")
            if root:
                flags = {part.strip() for part in str(rule.get("inheritance_flags", "")).split(",")}
                if rule.get("inherited") is not False or not {"ContainerInherit", "ObjectInherit"}.issubset(flags):
                    raise RuntimeError("Raw-response ACL verification failed.")
            elif rule.get("inherited") is not True:
                raise RuntimeError("Raw-response ACL verification failed.")
        if seen != expected:
            raise RuntimeError("Raw-response ACL verification failed.")


def _attempt_summaries(attempts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    sensitive = {"raw_response", "content", "original_error"}
    return [{key: value for key, value in attempt.items() if key not in sensitive} for attempt in attempts]


def _redact_row_evidence(
    rows: list[dict[str, Any]],
) -> tuple[EvidenceRedactor, tuple[RedactedBlockEvidence, ...]]:
    """Redact one ordered batch and retain its private alias scope for outputs."""
    source_order = [row["block_id"] for row in rows]
    evidence_by_id = {row["block_id"]: row["log_lines"] for row in rows}
    redactor = EvidenceRedactor()
    try:
        evidence = redactor.redact_batch(
            evidence_by_id,
            source_order=source_order,
        )
        return redactor, evidence
    finally:
        evidence_by_id.clear()
        for row in rows:
            row.pop("log_lines", None)


def run_retry_batch(
    rows: list[dict[str, Any]],
    output_dir: Path,
    *,
    analyzer_factory: Callable[..., Any] | None = None,
    acl_setup: Callable[[Path], None] = secure_raw_response_directory,
    store_raw_responses: bool = False,
) -> dict[str, Any]:
    """Run two calls per block; raw model output requires explicit opt-in."""
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing retry output: {output_dir}")
    redactor, redacted_evidence = _redact_row_evidence(rows)
    output_dir.mkdir(parents=True, exist_ok=False)
    raw_dir = output_dir / "raw_responses"
    if store_raw_responses:
        acl_setup(raw_dir)
        if not raw_dir.is_dir():
            raise RuntimeError("Raw-response ACL setup did not create a verified directory.")

    from src.llm.analyzer import HDFSLogAnalyzer

    results: list[dict[str, Any]] = []
    start_utc = datetime.now(timezone.utc).isoformat()
    started = time.perf_counter()
    callback_failures: list[dict[str, str]] = []
    for row, evidence in zip(rows, redacted_evidence, strict=True):
        block_id = row["block_id"]
        attempt_records: list[dict[str, Any]] = []
        validated_explanations: list[dict[str, Any]] = []

        def diagnostic_sink(record: dict[str, Any]) -> None:
            summary = _attempt_summaries([record])[0]
            summary["attempt_ordinal"] = ordinal
            attempt_records.append(summary)

        def raw_response_sink(record: dict[str, Any]) -> None:
            attempt_id = record.get("attempt_id") or str(uuid.uuid4())
            filename = f"{attempt_id}.json"
            raw_record = {
                key: value for key, value in record.items()
                if key not in {"content", "original_error"}
            }
            raw_record["attempt_ordinal"] = ordinal
            failure_type = None
            try:
                _write_json_atomic(raw_dir / filename, raw_record)
            except Exception as exc:
                failure_type = type(exc).__name__
            if failure_type is not None:
                callback_failures.append({"attempt_id": str(attempt_id), "error_type": failure_type})
                raw_record.clear()
                del raw_record, record
                raise DiagnosticPersistenceError("Diagnostic persistence failed.")
            if attempt_records and attempt_records[-1].get("attempt_id") == attempt_id:
                attempt_records[-1]["raw_response_file"] = f"raw_responses/{filename}"

        analyzer = (
            analyzer_factory(diagnostic_sink, raw_response_sink if store_raw_responses else None)
            if analyzer_factory
            else HDFSLogAnalyzer(
                diagnostics_sink=diagnostic_sink,
                raw_response_sink=raw_response_sink if store_raw_responses else None,
            )
        )
        for ordinal in range(1, REQUIRED_ATTEMPTS + 1):
            attempt_started = time.perf_counter()
            try:
                explanation = analyzer.explain_redacted_block(
                    evidence=evidence,
                    prediction=row["model_prediction"],
                    anomaly_score=row["anomaly_score"],
                )
                explanation, redaction_count = redactor.redact_additional_value(explanation)
                explanation["privacy_redaction_applied"] = redaction_count > 0
                validated_explanations.append(explanation)
                attempt_records[-1].update({"attempt_ordinal": ordinal, "generation_status": "success"})
            except DiagnosticPersistenceError as exc:
                result = _result_row(row, attempt_records, validated_explanations, "diagnostic_persistence_error")
                result["fatal_diagnostic_error"] = type(exc).__name__
                results.append(result)
                _persist_progress(output_dir, results, rows, start_utc, started, callback_failures, store_raw_responses=store_raw_responses)
                raise
            except Exception as exc:
                diagnostic = getattr(exc, "diagnostic_record", None)
                if isinstance(diagnostic, dict) and not any(
                    item.get("attempt_id") == diagnostic.get("attempt_id")
                    for item in attempt_records
                ):
                    diagnostic_sink(diagnostic)
                if not attempt_records or attempt_records[-1].get("attempt_ordinal") != ordinal:
                    # An exception without a persisted callback record is not a validated model result.
                    attempt_records.append({
                        "attempt_id": None,
                        "attempt_ordinal": ordinal,
                        "status": "error_without_diagnostic",
                        "generation_status": "error",
                        "error_type": type(exc).__name__,
                        "error_message": "Explanation failed; details omitted.",
                    })
                else:
                    attempt_records[-1].update({
                        "attempt_ordinal": ordinal,
                        "generation_status": "error",
                        "exception_class": type(exc).__name__,
                        "error_type": attempt_records[-1].get("error_type") or type(exc).__name__,
                        "error_message": attempt_records[-1].get("error_message") or "Explanation failed; details omitted.",
                    })
            if time.perf_counter() - attempt_started < 0:
                raise AssertionError("Monotonic clock returned a negative duration.")

        results.append(_result_row(row, attempt_records, validated_explanations, "completed"))
        _persist_progress(output_dir, results, rows, start_utc, started, callback_failures, store_raw_responses=store_raw_responses)

    summary = _summary(results, rows, start_utc, started, callback_failures, store_raw_responses=store_raw_responses)
    _write_json_atomic(output_dir / "retry_summary.json", summary)
    (output_dir / "retry_evaluation_report.md").write_text(_render_report(summary, results), encoding="utf-8", newline="\n")
    return summary


def _result_row(row: dict[str, Any], attempts: list[dict[str, Any]], explanations: list[dict[str, Any]], status: str) -> dict[str, Any]:
    safe_explanations = []
    for explanation in explanations:
        safe_explanations.append({
            key: value for key, value in explanation.items() if key != "evidence"
        } | {"evidence_count": len(explanation.get("evidence", []))})
    return {
        "block_id": row["block_id"],
        "model_prediction": row["model_prediction"],
        "anomaly_score": row["anomaly_score"],
        "ground_truth_label": row["ground_truth_label"],
        "previous_status": row["previous_status"],
        "previous_error_type": row["previous_error_type"],
        "previous_error": None,
        "previous_attempt_count": row["previous_attempt_count"],
        "retry_attempt_count": len(attempts),
        "status": status if status != "completed" else ("success" if explanations else "error"),
        "valid_explanation_count": len(explanations),
        "latest_explanation": safe_explanations[-1] if safe_explanations else None,
        "attempts": attempts,
    }


def _csv_rows(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for result in results:
        rows.append({
            key: json.dumps(result[key], ensure_ascii=False) if key in {"attempts", "latest_explanation"} else result[key]
            for key in result
        })
    return rows


def _persist_progress(output_dir: Path, results: list[dict[str, Any]], input_rows: list[dict[str, Any]], start_utc: str, started: float, callback_failures: list[dict[str, str]], *, store_raw_responses: bool = False) -> None:
    _write_json_atomic(output_dir / "retry_results.json", results)
    fields = ["block_id", "model_prediction", "anomaly_score", "ground_truth_label", "previous_status", "previous_error_type", "previous_error", "previous_attempt_count", "retry_attempt_count", "status", "valid_explanation_count", "latest_explanation", "attempts"]
    _write_csv(output_dir / "retry_results.csv", _csv_rows(results), fields)
    _write_json_atomic(output_dir / "retry_summary.json", _summary(results, input_rows, start_utc, started, callback_failures, store_raw_responses=store_raw_responses))


def _summary(results: list[dict[str, Any]], input_rows: list[dict[str, Any]], start_utc: str, started: float, callback_failures: list[dict[str, str]], *, store_raw_responses: bool = False) -> dict[str, Any]:
    successes = sum(row["status"] == "success" for row in results)
    first_batch_successes = 10
    return {
        "started_at_utc": start_utc,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "target_block_count": len(input_rows),
        "completed_block_count": len(results),
        "retry_successful_blocks": successes,
        "retry_failed_blocks": sum(row["status"] != "success" for row in results),
        "first_batch_successful_blocks_preserved": first_batch_successes,
        "updated_unique_successful_blocks_out_of_20": first_batch_successes + successes,
        "attempt_count": sum(row["retry_attempt_count"] for row in results),
        "expected_attempts_per_block": REQUIRED_ATTEMPTS,
        "diagnostic_persistence_failures": callback_failures,
        "llm_model": "qwen3:4b",
        "provider": "local Ollama",
        "prompt_schema_model_settings_changed": False,
        "ground_truth_sent_to_prompt": False,
        "raw_response_storage": "Explicitly enabled; per-attempt JSON files under ACL-restricted raw_responses/." if store_raw_responses else "disabled",
    }


def finalize_existing_outputs(output_dir: Path) -> dict[str, Any]:
    """Enrich completed output summaries from persisted, per-attempt diagnostics."""
    results_path = output_dir / "retry_results.json"
    summary_path = output_dir / "retry_summary.json"
    results = _read_json(results_path)
    summary = _read_json(summary_path)
    if not isinstance(results, list) or not isinstance(summary, dict):
        raise ValueError("Retry result or summary file has an invalid top-level JSON type.")
    for result in results:
        if isinstance(result, dict):
            # Do not re-emit legacy free-form error text in a derived output.
            result["previous_error"] = None
    diagnostic_records: dict[str, dict[str, Any]] = {}
    for path in (output_dir / "raw_responses").glob("*.json"):
        record = _read_json(path)
        if not isinstance(record, dict) or not isinstance(record.get("attempt_id"), str):
            raise ValueError(f"Invalid raw response diagnostic file: {path.name}")
        diagnostic_records[record["attempt_id"]] = record
    for result in results:
        for attempt in result.get("attempts", []):
            diagnostic = diagnostic_records.get(attempt.get("attempt_id"))
            if diagnostic is None:
                continue
            if diagnostic.get("error_kind"):
                attempt["error_kind"] = diagnostic["error_kind"]
                attempt["exception_class"] = attempt.get("error_type")
                attempt["error_type"] = diagnostic.get("error_type")
                # Historical opt-in diagnostics may contain an HTTP body or
                # parser excerpt; derived ordinary outputs keep status only.
                attempt["error_message"] = "LLM attempt failed; details omitted."
                if diagnostic.get("error_kind") == "json_parse":
                    attempt["json_error_type"] = diagnostic.get("error_type")
            if diagnostic.get("status") == "success":
                attempt.update({
                    "json_parse_status": "pass",
                    "schema_validation_status": "pass",
                    "evidence_index_validation_status": "pass",
                })
            elif diagnostic.get("error_kind") == "json_parse":
                attempt.update({
                    "json_parse_status": "fail",
                    "schema_validation_status": "not_run",
                    "evidence_index_validation_status": "not_run",
                })
            elif diagnostic.get("error_kind") == "schema_validation":
                attempt.update({
                    "json_parse_status": "pass",
                    "schema_validation_status": "fail",
                    "evidence_index_validation_status": "not_separately_recorded",
                })
            elif diagnostic.get("error_kind") == "evidence_index_validation":
                attempt.update({
                    "json_parse_status": "pass",
                    "schema_validation_status": "fail",
                    "evidence_index_validation_status": "fail",
                })
            elif diagnostic.get("error_kind"):
                attempt.update({
                    "json_parse_status": "not_run",
                    "schema_validation_status": "not_run",
                    "evidence_index_validation_status": "not_run",
                })
            for key in (
                "done_reason", "prompt_eval_count", "eval_count",
                "generation_duration_seconds", "request_duration_seconds",
                "json_error_line", "json_error_column", "json_error_position",
            ):
                if key in diagnostic:
                    attempt[key] = diagnostic[key]
            attempt["raw_response_captured"] = isinstance(diagnostic.get("raw_response"), str)
            attempt["generation_ended_by_token_limit"] = diagnostic.get("done_reason") == "length"

    error_counts: dict[str, int] = {}
    done_counts: dict[str, int] = {}
    for diagnostic in diagnostic_records.values():
        if diagnostic.get("error_kind"):
            key = f"{diagnostic['error_kind']}:{diagnostic.get('error_type', 'unknown')}"
            error_counts[key] = error_counts.get(key, 0) + 1
        reason = diagnostic.get("done_reason") or "not_provided"
        done_counts[reason] = done_counts.get(reason, 0) + 1
    summary.update({
        "diagnostic_record_count": len(diagnostic_records),
        "error_category_counts": error_counts,
        "ollama_done_reason_counts": done_counts,
        "total_prompt_eval_count": sum(d.get("prompt_eval_count") or 0 for d in diagnostic_records.values()),
        "total_eval_count": sum(d.get("eval_count") or 0 for d in diagnostic_records.values()),
        "total_generation_duration_seconds": round(sum(d.get("generation_duration_seconds") or 0 for d in diagnostic_records.values()), 3),
        "total_request_duration_seconds": round(sum(d.get("request_duration_seconds") or 0 for d in diagnostic_records.values()), 3),
        "attempts_reaching_length_limit": done_counts.get("length", 0),
        "attempts_stopping_normally": done_counts.get("stop", 0),
    })
    _write_json_atomic(results_path, results)
    fields = ["block_id", "model_prediction", "anomaly_score", "ground_truth_label", "previous_status", "previous_error_type", "previous_error", "previous_attempt_count", "retry_attempt_count", "status", "valid_explanation_count", "latest_explanation", "attempts"]
    _write_csv(output_dir / "retry_results.csv", _csv_rows(results), fields)
    _write_json_atomic(summary_path, summary)
    (output_dir / "retry_evaluation_report.md").write_text(_render_report(summary, results), encoding="utf-8", newline="\n")
    return summary


def _render_report(summary: dict[str, Any], results: list[dict[str, Any]]) -> str:
    lines = [
        "# Hafta 3 – Başarısız Block Retry Değerlendirmesi", "",
        f"- Hedef block: {summary['target_block_count']}",
        f"- Retry başarılı: {summary['retry_successful_blocks']}",
        f"- Retry başarısız: {summary['retry_failed_blocks']}",
        f"- 20 block içindeki güncel benzersiz başarı: {summary['updated_unique_successful_blocks_out_of_20']}/20",
        f"- Deneme: {summary['attempt_count']} (block başına {summary['expected_attempts_per_block']})",
        f"- Süre: {summary['elapsed_seconds']} saniye", "",
        f"- Ollama done_reason dağılımı: `{json.dumps(summary.get('ollama_done_reason_counts', {}), ensure_ascii=False, sort_keys=True)}`",
        f"- Hata kategorileri: `{json.dumps(summary.get('error_category_counts', {}), ensure_ascii=False, sort_keys=True)}`",
        f"- prompt_eval_count toplamı: {summary.get('total_prompt_eval_count', 0)}; eval_count toplamı: {summary.get('total_eval_count', 0)}",
        f"- Toplam model üretim süresi: {summary.get('total_generation_duration_seconds', 0)} sn; toplam istemci süresi: {summary.get('total_request_duration_seconds', 0)} sn", "",
        "`done_reason=length` token sınırında sonlandığını gösterir; tek başına JSON geçersizliğini kanıtlamaz. Başarı yalnızca mevcut JSON/schema/evidence validator'ından geçen yanıtlarla sayıldı.", "",
        "## Block sonuçları", "", "| Block ID | Önceki hata | Retry durumu | Deneme ayrıntısı |", "|---|---|---|---|",
    ]
    for row in results:
        details = "; ".join(
            f"{attempt.get('attempt_ordinal', '?')}: {attempt.get('generation_status', attempt.get('status', 'unknown'))}"
            f" / {attempt.get('done_reason') or 'metadata yok'}"
            f" / {attempt.get('error_kind') or 'hata yok'}"
            f" / JSON {attempt.get('json_parse_status', 'N/A')}"
            f", schema {attempt.get('schema_validation_status', 'N/A')}"
            f", evidence {attempt.get('evidence_index_validation_status', 'N/A')}"
            f"{(' (' + str(attempt.get('json_error_type')) + f" satır {attempt.get('json_error_line')}, sütun {attempt.get('json_error_column')}, konum {attempt.get('json_error_position')})") if attempt.get('json_error_type') else ''}"
            for attempt in row.get("attempts", [])
        )
        lines.append(f"| {row['block_id']} | {row['previous_error_type']} | {row['status']} | {details} |")
    archive_note = (
        "Ham yanıtlar açıkça etkinleştirilmiş ve ACL ile sınırlandırılmış `raw_responses/` klasöründe tutulur; bu arşiv hassas içerik barındırabilir."
        if summary.get("raw_response_storage", "enabled") != "disabled"
        else "Ham yanıt arşivi devre dışıdır."
    )
    lines += ["", archive_note, ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selected", type=Path, default=DEFAULT_SELECTED)
    parser.add_argument("--previous", type=Path, default=DEFAULT_PREVIOUS)
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--raw-log", type=Path, default=DEFAULT_RAW_LOG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--store-raw-responses", action="store_true", help="Persist raw model replies in the ACL-restricted archive.")
    args = parser.parse_args(argv)
    try:
        if args.output.exists():
            raise FileExistsError(f"Refusing to overwrite existing retry output: {args.output}")
        rows = load_failed_inputs(args.selected, args.previous, args.predictions)
        verify_and_load_evidence(rows, args.raw_log)
        summary = run_retry_batch(rows, args.output, store_raw_responses=args.store_raw_responses)
    except Exception as exc:
        print(f"Retry batch stopped: {type(exc).__name__}; details omitted.", file=sys.stderr)
        return 2
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["retry_failed_blocks"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
