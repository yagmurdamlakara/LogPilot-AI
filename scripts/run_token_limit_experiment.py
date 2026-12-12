"""Compare the three remaining failed blocks with a per-run Ollama token limit."""
from __future__ import annotations

import argparse
import base64
import copy
import csv
import io
import ctypes
import ctypes.wintypes
from dataclasses import dataclass, field
from functools import wraps
import hashlib
import importlib
import importlib.machinery
import json
import math
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import uuid
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.privacy import EvidenceRedactor, RedactedBlockEvidence  # noqa: E402

from scripts.retry_failed_week3_llm_blocks import (  # noqa: E402
    DiagnosticPersistenceError,
    _write_json_atomic,
    _write_csv,
    load_failed_inputs,
    secure_raw_response_directory,
    verify_and_load_evidence,
    windows_powershell_environment,
    windows_powershell_executable,
)

def _default_evaluation_root() -> Path:
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data is not None:
        if not local_app_data.strip():
            raise ValueError("LOCALAPPDATA must not be empty.")
        base = Path(local_app_data)
    else:
        base = Path.home() / "AppData" / "Local"
    return base / "LogPilotEvaluation"


NUM_PREDICT = 1024
REQUIRED_ATTEMPTS = 2
BLOCK_ID_PATTERN = re.compile(r"blk_-?\d+\Z")
SNAPSHOT_CHUNK_SIZE = 1024 * 1024
SNAPSHOT_DISK_RESERVE_BYTES = 16 * 1024 * 1024
WINDOWS_FILE_ATTRIBUTE_REPARSE_POINT = 0x400
PREPARATION_MANIFEST_NAME = "preparation_manifest.json"
PREPARATION_RECORD_PREFIX = "token-limit-input-prep-"
PREPARATION_RECORD_SUFFIX = ".json"
PREPARED_INPUT_NAMES = frozenset({
    "block_ids.txt", "selected_blocks.csv", "llm_explanations.json", "test_predictions.csv",
    "retry_results.json", "failed_attempt_diagnostics.csv", "success_vs_failure_comparison.csv", "HDFS.log",
})
PREPARATION_METADATA_MAX_BYTES = 256 * 1024
PREPARATION_MANIFEST_FIELDS = {
    "preparation_id", "schema_version", "status", "generated_at_utc",
    "source_sha256", "source_sizes_bytes", "code_sha256", "raw_response_archive",
    "excluded_original_comparison_sha256", "prepared_input_sha256", "prepared_input_sizes_bytes",
    "derivation", "evidence_validation", "raw_response_archive_copied", "original_comparison_csv_copied",
}
PREPARATION_RECORD_FIELDS = {
    "preparation_id", "manifest_sha256", "status", "schema_version", "generated_at_utc",
}
WINDOWS_FULL_CONTROL_MASK = 2032127
WINDOWS_SYSTEM_SID = "S-1-5-18"
WINDOWS_ADMINISTRATORS_SID = "S-1-5-32-544"
CONSUMPTION_RECORD_PREFIX = "token-limit-input-consumption-"
CONSUMPTION_RECORD_FIELDS = {
    "schema_version", "preparation_id", "manifest_sha256", "attempt_id",
    "output_name", "status", "claimed_at_utc", "updated_at_utc",
}
CONSUMPTION_STATUSES = frozenset({"CLAIMED", "CONSUMED", "FAILED"})
RUN_RECORD_PREFIX = "token_limit_"
PROVENANCE_RECORD_MAX_BYTES = 256 * 1024
RESULTS_JSON_MAX_BYTES = 32 * 1024 * 1024
SUMMARY_JSON_MAX_BYTES = 1024 * 1024
RAW_RECORD_MAX_BYTES = 4 * 1024 * 1024
OUTPUT_NAME_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
# Every run, finalize, recovery and Inputs retirement holds this lock for its
# whole duration. The preparer holds PREPARATION_LOCK_NAME while it prepares.
OPERATION_LOCK_NAME = ".token-limit-operation.lock"
PREPARATION_LOCK_NAME = ".token-limit-input-preparation.lock"
# Work directories of lock-aware runners. The prefixes differ from the ones
# used before the operation lock existed, so recovery can tell them apart.
SNAPSHOT_DIR_PREFIX = ".token-limit-locked-snapshot-"
RUN_STAGING_PREFIX = ".token-limit-locked-staging-"
RETIRED_INPUTS_PREFIX = ".token-limit-retired-inputs-"
LEGACY_DIR_PREFIXES = ((".token-limit-snapshot-", "legacy_snapshot_workspace"), (".token-limit-run-staging-", "legacy_run_staging"))
RECOVERY_RECORD_PREFIX = "token-limit-recovery-"
RETIREMENT_RECORD_PREFIX = "token-limit-input-retirement-"
# Retirement records exist only in lock-aware runners, so they carry the
# lock-aware schema and an explicit type; they are never read as consumption
# or run records.
RETIREMENT_RECORD_TYPE = "token_limit_input_retirement"
# Consumption and run records written by lock-aware runners. Schema 1 records
# come from earlier runners, some of which did not hold the operation lock, so
# the lock cannot prove that their process has ended.
LOCKED_RECORD_SCHEMA = 2
LEGACY_RECORD_SCHEMA = 1
# Run and finalize provenance records that carry an output artifact manifest.
# Records of earlier schemas have no artifact hashes and are never trusted as
# a finalize source.
RUN_RECORD_SCHEMA = 3
# Output artifacts. A run publishes its outputs once as immutable source
# artifacts; finalize never writes into them and publishes derived outputs in
# its own directory. Both sets are fixed allowlists, bound by SHA-256 to the
# operation's provenance record.
ARTIFACT_MANIFEST_SCHEMA = 1
OUTPUT_ARTIFACT_FILES = (
    "comparison_512_vs_1024.csv",
    "experiment_report.md",
    "experiment_results.csv",
    "experiment_results.json",
    "experiment_summary.json",
)
RAW_ARTIFACT_DIR = "raw_responses"
RAW_ARTIFACT_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,122}\.json")
FINALIZED_OUTPUT_PREFIX = ".token-limit-finalized-"
# Project files on the token-limit code path: the preparer, the runner, and
# every project module the runner imports, directly or lazily. Prepare records
# their hashes; the gate refuses to run unless the code about to run matches.
CODE_INTEGRITY_FILES = (
    "scripts/prepare_token_limit_inputs.ps1",
    "scripts/retry_failed_week3_llm_blocks.py",
    "scripts/run_token_limit_experiment.py",
    "src/__init__.py",
    "src/inference/__init__.py",
    "src/inference/feature_builder.py",
    "src/inference/predictor.py",
    "src/llm/__init__.py",
    "src/llm/analyzer.py",
    "src/llm/client.py",
    "src/llm/prompts.py",
    "src/llm/schemas.py",
    "src/preprocessing/__init__.py",
    "src/preprocessing/log_parser.py",
    "src/privacy.py",
)
CODE_FILE_MAX_BYTES = 4 * 1024 * 1024
HEX32 = re.compile(r"[0-9a-f]{32}")
HEX64 = re.compile(r"[0-9a-f]{64}")
# Internal coordination tokens. They prevent accidental misuse of private
# entry points; Python code running in this process can still reach them.
_OUTPUT_CLAIM = object()
_VERIFICATION_CAPABILITY = object()


class TokenLimitExperimentError(RuntimeError):
    """A failed experiment run whose message carries only a safe category."""

    def __init__(self, category: str) -> None:
        super().__init__(f"Token-limit experiment did not complete: {category}.")
        self.category = category


class _PreparationConsumedError(ValueError):
    """The single-use preparation package was already claimed or consumed."""


class _ProvenanceUpdateError(RuntimeError):
    pass


class _StagingCleanupError(OSError):
    pass


class _OutputProvenanceMismatch(RuntimeError):
    pass


class _SourceArtifactMismatch(ValueError):
    """Run outputs differ from the artifact manifest bound to their run record."""


class _IncompleteExperimentError(RuntimeError):
    pass


class _OperationBusyError(RuntimeError):
    """Another live process holds the restricted-root operation lock."""


def _selected_restricted_root(restricted_root: Path | None = None) -> Path:
    """Return an explicit restricted root or derive one from the current environment."""
    if restricted_root is not None:
        return Path(restricted_root)
    return _resolve_evaluation_root() / "Restricted"


def _safe_api_errors(function):
    """Keep exception categories while removing sensitive exception details at API edges."""
    @wraps(function)
    def wrapped(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except TokenLimitExperimentError:
            raise
        except DiagnosticPersistenceError:
            raise DiagnosticPersistenceError("Token-limit diagnostic persistence failed.") from None
        except FileExistsError:
            raise FileExistsError("Token-limit output already exists or conflicts with a reserved path.") from None
        except PermissionError:
            raise PermissionError("Token-limit access was denied.") from None
        except OSError:
            raise OSError("Token-limit storage operation failed.") from None
        except ValueError:
            raise ValueError("Token-limit input or validation failed.") from None
        except TypeError:
            raise TypeError("Token-limit input has an invalid type.") from None
        except Exception as exc:
            raise RuntimeError(
                f"Token-limit operation failed ({type(exc).__name__}); details omitted."
            ) from None
    return wrapped


def _reject_reparse_components(path: Path) -> None:
    absolute = Path(os.path.abspath(path))
    components = list(reversed((absolute, *absolute.parents)))
    for component in components:
        try:
            metadata = component.lstat()
        except FileNotFoundError:
            continue
        except OSError:
            raise ValueError("Restricted path metadata could not be verified.") from None
        if stat.S_ISLNK(metadata.st_mode) or (
            getattr(metadata, "st_file_attributes", 0) & WINDOWS_FILE_ATTRIBUTE_REPARSE_POINT
        ):
            raise ValueError("Restricted paths may not contain symlinks or reparse points.")


def _resolve_evaluation_root(path: Path | None = None) -> Path:
    candidate = _default_evaluation_root() if path is None else Path(path)
    candidate = candidate.expanduser()
    try:
        _reject_reparse_components(candidate)
        absolute_candidate = Path(os.path.abspath(candidate))
        resolved = candidate.resolve(strict=True)
        if os.path.normcase(str(absolute_candidate)) != os.path.normcase(str(resolved)):
            raise ValueError
        if not resolved.is_dir():
            raise ValueError
    except (OSError, RuntimeError, ValueError):
        raise ValueError("Evaluation root validation failed.") from None
    return resolved


def _resolve_under_root(path: Path, root: Path, *, must_exist: bool) -> Path:
    """Resolve a path and reject anything outside the designated restricted root."""
    try:
        _reject_reparse_components(root)
        _reject_reparse_components(path)
        absolute_root = Path(os.path.abspath(root))
        resolved_root = root.resolve(strict=True)
        if os.path.normcase(str(absolute_root)) != os.path.normcase(str(resolved_root)):
            raise ValueError
        resolved_path = path.resolve(strict=must_exist)
        resolved_path.relative_to(resolved_root)
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError("Restricted path validation failed.") from None
    return resolved_path


def _consumption_record_name(preparation_id: str) -> str:
    if not HEX32.fullmatch(preparation_id):
        raise ValueError("Preparation identity is invalid.")
    return f"{CONSUMPTION_RECORD_PREFIX}{preparation_id}.json"


def _run_record_name(attempt_id: str) -> str:
    if not isinstance(attempt_id, str) or not HEX32.fullmatch(attempt_id):
        raise ValueError("Run attempt identity is invalid.")
    return f"{RUN_RECORD_PREFIX}{attempt_id}.json"


def _windows_acl_probe_script(
    restricted_root: Path,
    preparation_id: str,
    extra_provenance_names: tuple[str, ...] = (),
) -> str:
    """Build a PowerShell ACL query using only encoded path data and fixed names."""
    root_b64 = base64.b64encode(str(restricted_root).encode("utf-8")).decode("ascii")
    input_names = sorted((*PREPARED_INPUT_NAMES, PREPARATION_MANIFEST_NAME))
    input_literal = ",".join("'" + name.replace("'", "''") + "'" for name in input_names)
    record_name = f"{PREPARATION_RECORD_PREFIX}{preparation_id}{PREPARATION_RECORD_SUFFIX}"
    if any(not re.fullmatch(r"[A-Za-z0-9._-]{1,128}", name) for name in extra_provenance_names):
        raise ValueError("Provenance ACL target name is invalid.")
    extra_literal = ",".join("'" + name + "'" for name in extra_provenance_names) or ""
    script = r'''
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
try {
    $root = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('__ROOT_B64__'))
    $driveRoot = [IO.Path]::GetPathRoot($root)
    $drive = [IO.DriveInfo]::new($driveRoot)
    $currentSid = [Security.Principal.WindowsIdentity]::GetCurrent().User.Value
    if ([string]::IsNullOrWhiteSpace($currentSid)) { throw 'ACL_QUERY_FAILED' }
    $full = [long][Security.AccessControl.FileSystemRights]::FullControl
    $targets = @(
        [pscustomobject]@{ name='restricted'; path=$root; kind='directory' },
        [pscustomobject]@{ name='inputs'; path=(Join-Path $root 'Inputs'); kind='directory' },
        [pscustomobject]@{ name='provenance'; path=(Join-Path $root 'Provenance'); kind='directory' }
    )
    $inputDirectory = Join-Path $root 'Inputs'
    foreach ($name in @(__INPUT_NAMES__)) {
        $targets += [pscustomobject]@{ name=('input:' + $name); path=(Join-Path $inputDirectory $name); kind='file' }
    }
    $recordName = '__RECORD_NAME__'
    $targets += [pscustomobject]@{ name='preparation_record'; path=(Join-Path (Join-Path $root 'Provenance') $recordName); kind='file' }
    foreach ($extraName in @(__EXTRA_NAMES__)) {
        $targets += [pscustomobject]@{ name=('provenance:' + $extraName); path=(Join-Path (Join-Path $root 'Provenance') $extraName); kind='file' }
    }
    $items = @()
    foreach ($target in $targets) {
        if (-not (Test-Path -LiteralPath $target.path)) { throw 'ACL_QUERY_FAILED' }
        $item = Get-Item -LiteralPath $target.path -Force
        if (($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0) { throw 'ACL_QUERY_FAILED' }
        if (($target.kind -eq 'directory') -ne [bool]$item.PSIsContainer) { throw 'ACL_QUERY_FAILED' }
        $acl = Get-Acl -LiteralPath $target.path
        $rules = @($acl.GetAccessRules($true, $true, [Security.Principal.SecurityIdentifier]))
        $encodedRules = @()
        foreach ($rule in $rules) {
            $encodedRules += [pscustomobject]@{
                sid = ([Security.Principal.SecurityIdentifier]$rule.IdentityReference).Value
                access_type = $rule.AccessControlType.ToString()
                rights_mask = [long]$rule.FileSystemRights
                inherited = [bool]$rule.IsInherited
                inheritance_flags = $rule.InheritanceFlags.ToString()
                propagation_flags = $rule.PropagationFlags.ToString()
            }
        }
        $owner = $acl.GetOwner([Security.Principal.SecurityIdentifier])
        if ($null -eq $owner) { throw 'ACL_QUERY_FAILED' }
        $items += [pscustomobject]@{
            name = $target.name
            kind = $target.kind
            owner_sid = $owner.Value
            dacl_protected = [bool]$acl.AreAccessRulesProtected
            rules = @($encodedRules)
        }
    }
    $payload = [pscustomobject]@{
        filesystem = $drive.DriveFormat
        current_user_sid = $currentSid
        full_control_mask = $full
        items = @($items)
    }
    [Console]::Out.WriteLine((ConvertTo-Json -InputObject $payload -Depth 8 -Compress))
} catch {
    [Console]::Error.WriteLine('ACL_QUERY_FAILED')
    exit 1
}
'''
    return (
        script.replace("__ROOT_B64__", root_b64)
        .replace("__INPUT_NAMES__", input_literal)
        .replace("__RECORD_NAME__", record_name)
        .replace("__EXTRA_NAMES__", extra_literal)
    )


def _validate_windows_acl_payload(
    payload: Any, extra_provenance_names: tuple[str, ...] = (),
) -> None:
    """Fail closed unless each package path has the exact expected NTFS DACL.

    Directories (Restricted, Inputs, Provenance) must carry a protected DACL of
    exactly three explicit Allow/FullControl ACEs with ContainerInherit and
    ObjectInherit and no propagation flags. Files must inherit exactly those
    ACEs. Every owner must be one of the three trusted principals, because an
    owner implicitly holds WRITE_DAC and could otherwise re-open the DACL.
    """
    if not isinstance(payload, dict) or set(payload) != {
        "filesystem", "current_user_sid", "full_control_mask", "items",
    }:
        raise ValueError("Restricted ACL metadata is invalid.")
    current_sid = payload.get("current_user_sid")
    if (
        payload.get("filesystem") != "NTFS"
        or not isinstance(current_sid, str)
        or not re.fullmatch(r"S-1-5-21-(?:\d+-){3}\d+", current_sid)
        or type(payload.get("full_control_mask")) is not int
        or payload["full_control_mask"] != WINDOWS_FULL_CONTROL_MASK
    ):
        raise ValueError("Restricted ACL policy is unavailable or unsupported.")
    expected_names = {
        "restricted", "inputs", "provenance", "preparation_record",
        *(f"input:{name}" for name in (*PREPARED_INPUT_NAMES, PREPARATION_MANIFEST_NAME)),
        *(f"provenance:{name}" for name in extra_provenance_names),
    }
    items = payload.get("items")
    if not isinstance(items, list) or len(items) != len(expected_names):
        raise ValueError("Restricted ACL path inventory is invalid.")
    by_name: dict[str, dict[str, Any]] = {}
    for item in items:
        if not isinstance(item, dict) or set(item) != {
            "name", "kind", "owner_sid", "dacl_protected", "rules",
        }:
            raise ValueError("Restricted ACL entry is malformed.")
        name = item.get("name")
        if not isinstance(name, str) or name in by_name:
            raise ValueError("Restricted ACL path inventory is invalid.")
        by_name[name] = item
    if set(by_name) != expected_names:
        raise ValueError("Restricted ACL path inventory is invalid.")

    expected_sids = {current_sid, WINDOWS_SYSTEM_SID, WINDOWS_ADMINISTRATORS_SID}
    directory_names = {"restricted", "inputs", "provenance"}
    for name, item in by_name.items():
        is_directory = name in directory_names
        if item.get("kind") != ("directory" if is_directory else "file"):
            raise ValueError("Restricted ACL object type is invalid.")
        if item.get("owner_sid") not in expected_sids:
            raise ValueError("Restricted ACL owner is not trusted.")
        if item.get("dacl_protected") is not is_directory:
            raise ValueError("Restricted DACL inheritance policy is invalid.")
        rules = item.get("rules")
        if not isinstance(rules, list) or len(rules) != 3:
            raise ValueError("Restricted ACL ACE count is invalid.")
        seen: set[str] = set()
        for rule in rules:
            if not isinstance(rule, dict) or set(rule) != {
                "sid", "access_type", "rights_mask", "inherited", "inheritance_flags", "propagation_flags",
            }:
                raise ValueError("Restricted ACL ACE is malformed.")
            sid = rule.get("sid")
            if not isinstance(sid, str) or sid in seen:
                raise ValueError("Restricted ACL principal set is invalid.")
            seen.add(sid)
            if (
                rule.get("access_type") != "Allow"
                or type(rule.get("rights_mask")) is not int
                or rule["rights_mask"] != WINDOWS_FULL_CONTROL_MASK
                or rule.get("propagation_flags") != "None"
            ):
                raise ValueError("Restricted ACL rights or ACE type is invalid.")
            if is_directory:
                flags = {part.strip() for part in str(rule.get("inheritance_flags", "")).split(",")}
                if (
                    rule.get("inherited") is not False
                    or flags != {"ContainerInherit", "ObjectInherit"}
                ):
                    raise ValueError("Restricted directory inheritance flags are invalid.")
            elif rule.get("inherited") is not True or rule.get("inheritance_flags") != "None":
                raise ValueError("Restricted file inheritance flags are invalid.")
        if seen != expected_sids:
            raise ValueError("Restricted ACL principals are invalid.")


def _verify_windows_prepared_acl(
    restricted_root: Path,
    preparation_id: str,
    extra_provenance_names: tuple[str, ...] = (),
) -> None:
    """Use Windows security APIs through PowerShell; unsupported hosts fail closed."""
    if os.name != "nt":
        raise RuntimeError("Prepared-input ACL verification is supported only on Windows.")
    if not isinstance(preparation_id, str) or not HEX32.fullmatch(preparation_id):
        raise ValueError("Preparation identity is invalid for ACL verification.")
    powershell = windows_powershell_executable()
    command = _windows_acl_probe_script(restricted_root, preparation_id, extra_provenance_names)
    encoded = base64.b64encode(command.encode("utf-16le")).decode("ascii")
    try:
        completed = subprocess.run(
            [powershell, "-NoLogo", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
            capture_output=True,
            check=False,
            timeout=30,
            env=windows_powershell_environment(powershell),
        )
        if completed.returncode != 0:
            raise ValueError("Restricted ACL verification failed.")
        payload = json.loads(completed.stdout.decode("utf-8", errors="strict"))
    except (OSError, subprocess.TimeoutExpired, UnicodeDecodeError, json.JSONDecodeError):
        raise RuntimeError("Restricted ACL verification could not be completed.") from None
    _validate_windows_acl_payload(payload, extra_provenance_names)


def _source_signature(path: Path) -> tuple[int, int, int, int, int]:
    metadata = path.stat()
    return (
        int(metadata.st_dev), int(metadata.st_ino), int(metadata.st_size),
        int(metadata.st_mtime_ns), int(metadata.st_ctime_ns),
    )


def _copy_and_hash_snapshot(source: Path, destination: Path) -> str:
    try:
        before = _source_signature(source)
    except OSError:
        raise ValueError("Restricted input metadata could not be verified.") from None
    digest = hashlib.sha256()
    copied = 0
    try:
        with source.open("rb") as input_stream, destination.open("xb") as output_stream:
            while True:
                chunk = input_stream.read(SNAPSHOT_CHUNK_SIZE)
                if not chunk:
                    break
                output_stream.write(chunk)
                digest.update(chunk)
                copied += len(chunk)
            output_stream.flush()
            os.fsync(output_stream.fileno())
    except OSError:
        raise ValueError("A restricted input could not be snapshotted.") from None
    try:
        after = _source_signature(source)
    except OSError:
        raise ValueError("Restricted input metadata could not be verified.") from None
    if before != after or copied != before[2]:
        raise ValueError("A restricted input changed while its snapshot was being created.")
    copied_digest = digest.hexdigest()
    verify_digest = hashlib.sha256()
    try:
        with destination.open("rb") as snapshot_stream:
            for chunk in iter(lambda: snapshot_stream.read(SNAPSHOT_CHUNK_SIZE), b""):
                verify_digest.update(chunk)
    except OSError:
        raise ValueError("Restricted snapshot could not be verified.") from None
    if verify_digest.hexdigest() != copied_digest:
        raise ValueError("Restricted snapshot verification failed.")
    return copied_digest


class _ByHandleFileInformation(ctypes.Structure):
    _fields_ = [
        ("dwFileAttributes", ctypes.wintypes.DWORD),
        ("ftCreationTime", ctypes.wintypes.FILETIME),
        ("ftLastAccessTime", ctypes.wintypes.FILETIME),
        ("ftLastWriteTime", ctypes.wintypes.FILETIME),
        ("dwVolumeSerialNumber", ctypes.wintypes.DWORD),
        ("nFileSizeHigh", ctypes.wintypes.DWORD),
        ("nFileSizeLow", ctypes.wintypes.DWORD),
        ("nNumberOfLinks", ctypes.wintypes.DWORD),
        ("nFileIndexHigh", ctypes.wintypes.DWORD),
        ("nFileIndexLow", ctypes.wintypes.DWORD),
    ]


def _win32_file_api() -> tuple[Callable[..., Any], Callable[..., Any], Callable[..., Any]]:
    """Return typed CreateFileW, CloseHandle and GetFileInformationByHandle."""
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    create_file = kernel32.CreateFileW
    create_file.argtypes = [
        ctypes.wintypes.LPCWSTR, ctypes.wintypes.DWORD, ctypes.wintypes.DWORD,
        ctypes.wintypes.LPVOID, ctypes.wintypes.DWORD, ctypes.wintypes.DWORD,
        ctypes.wintypes.HANDLE,
    ]
    create_file.restype = ctypes.wintypes.HANDLE
    close_handle = kernel32.CloseHandle
    close_handle.argtypes = [ctypes.wintypes.HANDLE]
    close_handle.restype = ctypes.wintypes.BOOL
    get_file_info = kernel32.GetFileInformationByHandle
    get_file_info.argtypes = [ctypes.wintypes.HANDLE, ctypes.POINTER(_ByHandleFileInformation)]
    get_file_info.restype = ctypes.wintypes.BOOL
    return create_file, close_handle, get_file_info


_WIN32_INVALID_HANDLE = ctypes.c_void_p(-1).value
_WIN32_ERROR_SHARING_VIOLATION = 32
_WIN32_ERROR_LOCK_VIOLATION = 33
_WIN32_DIRECTORY_ATTRIBUTE = 0x00000010
_WIN32_REPARSE_ATTRIBUTE = 0x00000400


@contextmanager
def _operation_lock(restricted_root: Path, lock_name: str = OPERATION_LOCK_NAME) -> Iterator[None]:
    """Hold the restricted-root operation lock for one run, finalize or recovery.

    The lock file is opened with no sharing, so any second opener fails with a
    sharing violation. Windows closes the handle when the owning process ends,
    including a hard crash or a forced termination, and the handle is not
    inheritable. A lock that can be acquired therefore proves that no process
    is still inside a token-limit operation on this restricted root. The file
    is never deleted, so there is no window in which two holders see
    different files.
    """
    if os.name != "nt":
        raise RuntimeError("The token-limit operation lock requires Windows.")
    root = _resolve_under_root(Path(restricted_root), Path(restricted_root).parent, must_exist=True)
    if lock_name not in {OPERATION_LOCK_NAME, PREPARATION_LOCK_NAME}:
        raise ValueError("Operation lock name is invalid.")
    lock_path = _resolve_under_root(root / lock_name, root, must_exist=False)
    if lock_path.parent != root:
        raise ValueError("Operation lock location is invalid.")
    create_file, close_handle, get_file_info = _win32_file_api()
    generic_read_write = 0x80000000 | 0x40000000
    no_sharing = 0
    open_always = 4
    normal_file = 0x00000080
    open_reparse_point = 0x00200000
    handle = create_file(
        str(lock_path), generic_read_write, no_sharing, None,
        open_always, normal_file | open_reparse_point, None,
    )
    if handle == _WIN32_INVALID_HANDLE:
        if ctypes.get_last_error() in {_WIN32_ERROR_SHARING_VIOLATION, _WIN32_ERROR_LOCK_VIOLATION}:
            raise _OperationBusyError("Another token-limit operation is active on this restricted root.")
        raise OSError("Token-limit operation lock is unavailable.")
    try:
        info = _ByHandleFileInformation()
        if not get_file_info(handle, ctypes.byref(info)):
            raise OSError("Token-limit operation lock metadata could not be verified.")
        if info.dwFileAttributes & (_WIN32_DIRECTORY_ATTRIBUTE | _WIN32_REPARSE_ATTRIBUTE):
            raise ValueError("Token-limit operation lock is not a regular non-reparse file.")
        if info.nNumberOfLinks != 1:
            raise ValueError("Token-limit operation lock has unexpected hard links.")
        yield
    finally:
        close_handle(handle)


@contextmanager
def _lock_snapshot_files_read_only(snapshot_paths: Mapping[str, Path]) -> Iterator[None]:
    """Hold Windows read handles that deny concurrent writes, deletes, and replacement."""
    if os.name != "nt":
        raise RuntimeError("Immutable token-limit snapshots require Windows file-sharing locks.")
    create_file, close_handle, get_file_info = _win32_file_api()
    generic_read = 0x80000000
    share_read_only = 0x00000001
    open_existing = 3
    open_reparse_point = 0x00200000
    normal_file = 0x00000080
    invalid_handle = _WIN32_INVALID_HANDLE
    directory_attribute = _WIN32_DIRECTORY_ATTRIBUTE
    reparse_attribute = _WIN32_REPARSE_ATTRIBUTE
    handles: list[Any] = []

    def release() -> None:
        while handles:
            close_handle(handles.pop())

    # Only lock acquisition is translated into the generic lock failure; errors
    # raised by the consuming body must keep their own category.
    try:
        for path in snapshot_paths.values():
            handle = create_file(
                str(path), generic_read, share_read_only, None,
                open_existing, normal_file | open_reparse_point, None,
            )
            if handle == invalid_handle:
                raise OSError("Snapshot file could not be locked for verified use.")
            handles.append(handle)
            info = _ByHandleFileInformation()
            if not get_file_info(handle, ctypes.byref(info)):
                raise OSError("Snapshot file metadata could not be verified.")
            if info.dwFileAttributes & (directory_attribute | reparse_attribute):
                raise ValueError("Snapshot path is not a regular non-reparse file.")
            if info.nNumberOfLinks != 1:
                raise ValueError("Snapshot file has unexpected hard links.")
    except OSError:
        release()
        raise OSError("Restricted snapshot files could not be locked for consumption.") from None
    except BaseException:
        release()
        raise
    try:
        yield
    finally:
        release()


@contextmanager
def _snapshot_files(
    paths: Mapping[str, Path],
    root: Path,
) -> Iterator[tuple[dict[str, Path], dict[str, str]]]:
    """Copy restricted inputs to a short-lived, chunked snapshot and hash copied bytes."""
    resolved_root = _resolve_under_root(root, root.parent, must_exist=True)
    resolved_sources: dict[str, Path] = {}
    total_bytes = 0
    for role, path in paths.items():
        if not re.fullmatch(r"[a-z0-9_]+", role):
            raise ValueError("Snapshot input role is invalid.")
        resolved = _resolve_under_root(path, resolved_root, must_exist=True)
        if not resolved.is_file():
            raise ValueError("A required restricted input is not a regular file.")
        try:
            total_bytes += resolved.stat().st_size
        except OSError:
            raise OSError("Restricted input metadata could not be read.") from None
        resolved_sources[role] = resolved
    try:
        free_bytes = shutil.disk_usage(resolved_root).free
    except OSError:
        raise OSError("Restricted storage capacity could not be verified.") from None
    if free_bytes < total_bytes + SNAPSHOT_DISK_RESERVE_BYTES:
        raise OSError("Insufficient restricted storage for an input snapshot.")

    try:
        temporary_context = tempfile.TemporaryDirectory(
            prefix=SNAPSHOT_DIR_PREFIX, dir=resolved_root
        )
    except OSError:
        raise OSError("Restricted snapshot workspace could not be created.") from None
    try:
        temporary = temporary_context.__enter__()
    except OSError:
        raise OSError("Restricted snapshot workspace could not be created.") from None
    try:
        snapshot_dir = Path(temporary)
        snapshot_paths: dict[str, Path] = {}
        snapshot_hashes: dict[str, str] = {}
        for role, source in resolved_sources.items():
            destination = snapshot_dir / f"{role}.snapshot"
            snapshot_hashes[role] = _copy_and_hash_snapshot(source, destination)
            snapshot_paths[role] = destination
        with _lock_snapshot_files_read_only(snapshot_paths):
            _verify_snapshot_hashes(snapshot_paths, snapshot_hashes)
            yield snapshot_paths, snapshot_hashes
    except BaseException:
        active_exception = sys.exc_info()
        try:
            temporary_context.__exit__(*active_exception)
        except OSError:
            raise OSError("Restricted snapshot workspace cleanup failed.") from None
        raise
    else:
        try:
            temporary_context.__exit__(None, None, None)
        except OSError:
            raise OSError("Restricted snapshot workspace cleanup failed.") from None


@contextmanager
def _snapshot_restricted_inputs(
    block_id_file: Path,
    restricted_root: Path | None = None,
    *,
    mode: str = "run",
) -> Iterator[tuple[dict[str, Path], dict[str, str]]]:
    """Verify ACLs, then snapshot and lock every byte the experiment will consume.

    ``mode="run"`` requires that the single-use package has never been claimed.
    ``mode="finalize"`` additionally snapshots the consumption record and the
    run provenance record that produced the output being finalized.
    """
    if mode not in {"run", "finalize"}:
        raise ValueError("Snapshot mode is invalid.")
    selected_root = _selected_restricted_root(restricted_root)
    block_file = _resolve_under_root(block_id_file, selected_root, must_exist=True)
    inputs_dir = _resolve_under_root(selected_root / "Inputs", selected_root, must_exist=True)
    expected_block_file = _resolve_under_root(inputs_dir / "block_ids.txt", selected_root, must_exist=True)
    if os.path.normcase(str(block_file)) != os.path.normcase(str(expected_block_file)):
        raise ValueError("Block ID input must be the prepared package block_ids.txt file.")
    manifest_source = _resolve_under_root(
        inputs_dir / PREPARATION_MANIFEST_NAME, selected_root, must_exist=True,
    )
    preliminary_manifest = _read_preparation_json(manifest_source)
    preparation_id = preliminary_manifest.get("preparation_id")
    if not isinstance(preparation_id, str) or not HEX32.fullmatch(preparation_id):
        raise ValueError("Preparation manifest identity is invalid.")
    provenance_dir = _resolve_under_root(selected_root / "Provenance", selected_root, must_exist=True)
    consumption_path = provenance_dir / _consumption_record_name(preparation_id)
    extra_paths: dict[str, Path] = {}
    if mode == "run":
        if os.path.lexists(consumption_path):
            raise _PreparationConsumedError("Preparation package was already claimed or consumed.")
    else:
        consumption_path = _resolve_under_root(consumption_path, selected_root, must_exist=True)
        preliminary_consumption = _read_preparation_json(consumption_path, PROVENANCE_RECORD_MAX_BYTES)
        run_path = _resolve_under_root(
            provenance_dir / _run_record_name(preliminary_consumption.get("attempt_id")),
            selected_root,
            must_exist=True,
        )
        extra_paths = {"consumption_record": consumption_path, "source_run_record": run_path}
    _verify_windows_prepared_acl(
        selected_root, preparation_id, tuple(path.name for path in extra_paths.values()),
    )
    provenance_source = _resolve_under_root(
        provenance_dir / f"{PREPARATION_RECORD_PREFIX}{preparation_id}{PREPARATION_RECORD_SUFFIX}",
        selected_root,
        must_exist=True,
    )
    paths = {
        "block_id_file": block_file,
        **_restricted_source_paths(selected_root),
        "preparation_manifest": manifest_source,
        "preparation_record": provenance_source,
        **extra_paths,
    }
    with _snapshot_files(paths, selected_root) as snapshot:
        yield snapshot


def _read_bounded_bytes(path: Path, max_bytes: int) -> bytes:
    """Read at most ``max_bytes`` from one open handle; larger files fail closed.

    The size check uses the same handle as the read, and the read itself is
    capped, so a file that grows after the check cannot force a large allocation.
    """
    with Path(path).open("rb") as stream:
        if os.fstat(stream.fileno()).st_size > max_bytes:
            raise ValueError("File exceeds its size limit.")
        raw = stream.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise ValueError("File exceeds its size limit.")
    return raw


def _read_bounded_json(path: Path, max_bytes: int) -> Any:
    try:
        return json.loads(_read_bounded_bytes(path, max_bytes).decode("utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError):
        raise ValueError("Restricted JSON artifact is missing, oversized, or malformed.") from None


def _read_bounded_csv(path: Path, max_bytes: int) -> list[dict[str, str]]:
    text = _read_bounded_bytes(path, max_bytes).decode("utf-8-sig")
    return list(csv.DictReader(io.StringIO(text, newline="")))


def _read_raw_records(output_dir: Path, *, max_records: int) -> list[dict[str, Any]]:
    """Read the raw-response archive with a record-count and per-file size cap."""
    raw_dir = output_dir / "raw_responses"
    if not raw_dir.exists():
        return []
    if raw_dir.is_symlink() or not raw_dir.is_dir():
        raise ValueError("Raw-response archive is not a regular directory.")
    records: list[dict[str, Any]] = []
    for path in sorted(raw_dir.glob("*.json")):
        if len(records) >= max_records:
            raise ValueError("Raw-response archive has more records than attempts.")
        if path.is_symlink() or not path.is_file():
            raise ValueError("Raw-response archive entry is not a regular file.")
        value = _read_bounded_json(path, RAW_RECORD_MAX_BYTES)
        if not isinstance(value, dict):
            raise ValueError("Raw-response archive entry is malformed.")
        records.append(value)
    return records


def _read_preparation_json(
    path: Path, max_bytes: int = PREPARATION_METADATA_MAX_BYTES,
) -> dict[str, Any]:
    """Read small preparation metadata without exposing filesystem/parser details."""
    try:
        value = json.loads(_read_bounded_bytes(path, max_bytes).decode("utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError):
        raise ValueError("Preparation metadata is missing or malformed.") from None
    if not isinstance(value, dict):
        raise ValueError("Preparation metadata is missing or malformed.")
    return value


def _validate_utc_timestamp(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return False
    return parsed.tzinfo is not None and parsed.utcoffset() == timezone.utc.utcoffset(parsed)


def code_file_digest(path: Path) -> str:
    """SHA-256 of a source file, with CRLF normalized to LF.

    Line endings do not change what Python or PowerShell executes, so two
    checkouts of the same commit with different ``core.autocrlf`` settings
    produce the same digest. Every other byte counts.
    """
    data = _read_bounded_bytes(path, CODE_FILE_MAX_BYTES)
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def _code_module_name(relative: str) -> str | None:
    if not relative.endswith(".py"):
        return None
    parts = relative[:-len(".py")].split("/")
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _module_origin_without_import(module_name: str) -> str | None:
    """Locate the file that importing ``module_name`` would execute, without executing it.

    Modules that are already loaded report the file they were loaded from.
    For the rest, each package level is resolved with the standard path finder
    against the search locations of the level above, so no package
    ``__init__`` and no module body runs before its hash has been compared.
    ``importlib.util.find_spec`` is not used, because it imports parent
    packages. If a later import resolves differently (another meta-path
    finder), the post-import location check rejects it.
    """
    parts = module_name.split(".")
    search: list[str] | None = None
    origin: str | None = None
    for index in range(len(parts)):
        name = ".".join(parts[: index + 1])
        module = sys.modules.get(name)
        if module is not None:
            origin = getattr(module, "__file__", None)
            locations = getattr(module, "__path__", None)
        else:
            spec = importlib.machinery.PathFinder.find_spec(name, search)
            if spec is None:
                return None
            origin = spec.origin if spec.has_location else None
            locations = spec.submodule_search_locations
        search = list(locations) if locations is not None else None
    return origin


def _running_code_paths() -> dict[str, Path]:
    """Map each recorded code file to the file that is, or will be, executed.

    Paths come only from this repository's location, never from the manifest
    or the working directory. Nothing is imported here: a loaded module is
    identified by the file it was loaded from, and a module not yet loaded by
    the file the import system would load. Either must be the expected file
    in this repository; a shadowing copy elsewhere is rejected.

    Trust boundary: this runner and the modules it imports at start-up
    (``scripts/retry_failed_week3_llm_blocks.py``, ``src/__init__.py`` and
    ``src/privacy.py``) have already run when this check executes. A change
    to them is still detected and refused before any claim or model call,
    but their module-level code cannot be held back by an in-process check.
    """
    root = ROOT.resolve()
    paths: dict[str, Path] = {}
    for relative in CODE_INTEGRITY_FILES:
        expected = (root / relative).resolve()
        if relative == "scripts/run_token_limit_experiment.py":
            loaded: str | None = __file__
        elif (module_name := _code_module_name(relative)) is not None:
            try:
                loaded = _module_origin_without_import(module_name)
            except (ImportError, OSError, ValueError):
                loaded = None
            if loaded is None:
                raise ValueError("Token-limit code could not be loaded for verification.")
        else:
            loaded = str(expected)
        if not loaded or Path(loaded).resolve() != expected:
            raise ValueError("Token-limit code was loaded from an unexpected location.")
        paths[relative] = expected
    return paths


def current_code_hashes() -> dict[str, str]:
    """Hash the token-limit code that this process runs or will import."""
    paths = _running_code_paths()
    try:
        return {relative: code_file_digest(path) for relative, path in paths.items()}
    except (OSError, ValueError):
        raise ValueError("Token-limit code is missing, unreadable or oversized.") from None


def _load_verified_code() -> None:
    """Import the verified modules that are not loaded yet, and check where they came from."""
    root = ROOT.resolve()
    for relative in CODE_INTEGRITY_FILES:
        module_name = _code_module_name(relative)
        if module_name is None or relative == "scripts/run_token_limit_experiment.py":
            continue
        try:
            module = importlib.import_module(module_name)
        except Exception:
            raise ValueError("Token-limit code could not be loaded for verification.") from None
        loaded = getattr(module, "__file__", None)
        if not loaded or Path(loaded).resolve() != (root / relative).resolve():
            raise ValueError("Token-limit code was loaded from an unexpected location.")


def _verify_code_integrity(recorded: Any) -> None:
    """Fail closed unless the code to run is identical to the prepared code.

    Hashes are compared before any not-yet-loaded module is imported; only
    then are those modules imported, so their code never runs unverified.
    """
    if (
        not isinstance(recorded, dict) or set(recorded) != set(CODE_INTEGRITY_FILES)
        or any(not isinstance(value, str) or not HEX64.fullmatch(value) for value in recorded.values())
    ):
        raise ValueError("Preparation code metadata is invalid.")
    if current_code_hashes() != recorded:
        raise ValueError("Prepared code does not match the token-limit code that would run.")
    _load_verified_code()


def _validate_preparation_snapshot(
    snapshot_paths: Mapping[str, Path],
    snapshot_hashes: Mapping[str, str],
    *,
    restricted_root: Path,
) -> tuple[str, str]:
    """Require a complete, hash-matched READY package before any model call."""
    manifest = _read_preparation_json(snapshot_paths["preparation_manifest"])
    record = _read_preparation_json(snapshot_paths["preparation_record"])
    if set(manifest) != PREPARATION_MANIFEST_FIELDS:
        raise ValueError("Preparation manifest fields are invalid.")
    preparation_id = manifest.get("preparation_id")
    if (
        not isinstance(preparation_id, str)
        or not re.fullmatch(r"[0-9a-f]{32}", preparation_id)
        or manifest.get("schema_version") != 1
        or type(manifest.get("schema_version")) is not int
        or manifest.get("status") != "READY_TO_COMMIT"
        or not _validate_utc_timestamp(manifest.get("generated_at_utc"))
    ):
        raise ValueError("Preparation manifest state is invalid.")

    expected_source_names = {
        path.name for role, path in _restricted_source_paths(restricted_root).items()
        if role != "prior_success_failure_comparison"
    }
    source_hashes = manifest.get("source_sha256")
    source_sizes = manifest.get("source_sizes_bytes")
    if (
        not isinstance(source_hashes, dict) or set(source_hashes) != expected_source_names
        or any(not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value) for value in source_hashes.values())
        or not isinstance(source_sizes, dict) or set(source_sizes) != expected_source_names
        or any(type(value) is not int or value < 0 for value in source_sizes.values())
    ):
        raise ValueError("Preparation source metadata is invalid.")
    _verify_code_integrity(manifest.get("code_sha256"))
    archive = manifest.get("raw_response_archive")
    if (
        not isinstance(archive, dict) or set(archive) != {"file_count", "aggregate_sha256"}
        or type(archive.get("file_count")) is not int or archive["file_count"] != 20
        or not isinstance(archive.get("aggregate_sha256"), str)
        or not re.fullmatch(r"[0-9a-f]{64}", archive["aggregate_sha256"])
        or not isinstance(manifest.get("excluded_original_comparison_sha256"), str)
        or not re.fullmatch(r"[0-9a-f]{64}", manifest["excluded_original_comparison_sha256"])
        or manifest.get("raw_response_archive_copied") is not False
        or manifest.get("original_comparison_csv_copied") is not False
    ):
        raise ValueError("Preparation provenance metadata is invalid.")

    prepared_hashes = manifest.get("prepared_input_sha256")
    prepared_sizes = manifest.get("prepared_input_sizes_bytes")
    if (
        not isinstance(prepared_hashes, dict) or set(prepared_hashes) != PREPARED_INPUT_NAMES
        or any(not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value) for value in prepared_hashes.values())
        or not isinstance(prepared_sizes, dict) or set(prepared_sizes) != PREPARED_INPUT_NAMES
        or any(type(value) is not int or value < 0 for value in prepared_sizes.values())
    ):
        raise ValueError("Preparation input manifest is invalid.")
    derivation = manifest.get("derivation")
    expected_derivation_fields = {
        "block_ids_rule", "comparison_columns", "comparison_rows", "group_counts",
        "done_reason_counts", "parse_status_counts", "runner_filter_count", "group_rule",
        "done_reason_rule", "parse_rule", "historical_num_predict_512_verified_per_record",
    }
    if (
        not isinstance(derivation, dict) or set(derivation) != expected_derivation_fields
        or derivation.get("comparison_columns") != ["group", "done_reason", "json_parse_status"]
        or type(derivation.get("comparison_rows")) is not int or derivation["comparison_rows"] != 13
        or derivation.get("group_counts") != {"retry_success": 7, "retry_failure": 6}
        or derivation.get("done_reason_counts") != {"length": 7, "stop": 6}
        or derivation.get("parse_status_counts") != {"PASS": 7, "FAIL": 6}
        or type(derivation.get("runner_filter_count")) is not int or derivation["runner_filter_count"] != 1
        or derivation.get("historical_num_predict_512_verified_per_record") is not False
        or any(not isinstance(derivation.get(key), str) for key in (
            "block_ids_rule", "group_rule", "done_reason_rule", "parse_rule",
        ))
        or derivation.get("block_ids_rule") != "Final error-status retry targets, preserving source order; UTF-8, one identifier per line."
        or derivation.get("group_rule") != "Retry final status and attempt validation status."
        or derivation.get("done_reason_rule") != "Archived Ollama response metadata cross-checked with retry metadata."
        or derivation.get("parse_rule") != "Current parser/schema/evidence-index validation against stored evidence; failure class is limited to JSON parse failures."
    ):
        raise ValueError("Preparation derivation metadata is invalid.")
    evidence = manifest.get("evidence_validation")
    if (
        not isinstance(evidence, dict)
        or set(evidence) != {"target_count", "line_counts", "total_lines", "exact_historical_order_match", "max_lines_per_target"}
        or type(evidence.get("target_count")) is not int or evidence["target_count"] != 3
        or not isinstance(evidence.get("line_counts"), list) or len(evidence["line_counts"]) != 3
        or any(type(value) is not int or value < 1 or value > 100 for value in evidence["line_counts"])
        or type(evidence.get("total_lines")) is not int or evidence["total_lines"] != sum(evidence["line_counts"])
        or evidence["total_lines"] != 91
        or evidence.get("exact_historical_order_match") is not True
        or type(evidence.get("max_lines_per_target")) is not int or evidence["max_lines_per_target"] != 100
    ):
        raise ValueError("Preparation evidence metadata is invalid.")
    role_to_name = {
        "block_id_file": "block_ids.txt",
        **{role: path.name for role, path in _restricted_source_paths(restricted_root).items()},
    }
    if set(role_to_name) - set(snapshot_paths) or set(snapshot_paths) - {
        *role_to_name, "preparation_manifest", "preparation_record",
        "consumption_record", "source_run_record",
    }:
        raise ValueError("Preparation snapshot scope is invalid.")
    for role, name in role_to_name.items():
        try:
            metadata = snapshot_paths[role].stat()
        except OSError:
            raise ValueError("Preparation snapshot metadata could not be verified.") from None
        if (
            snapshot_hashes.get(role) != prepared_hashes[name]
            or metadata.st_size != prepared_sizes[name]
        ):
            raise ValueError("Preparation input hash or size does not match its manifest.")

    inputs_dir = _resolve_under_root(restricted_root / "Inputs", restricted_root, must_exist=True)
    try:
        entries = list(inputs_dir.iterdir())
    except OSError:
        raise ValueError("Prepared input package could not be enumerated.") from None
    if any(not entry.is_file() for entry in entries) or {entry.name for entry in entries} != {
        *PREPARED_INPUT_NAMES, PREPARATION_MANIFEST_NAME,
    }:
        raise ValueError("Prepared input package file set is invalid.")

    manifest_hash = snapshot_hashes.get("preparation_manifest")
    if (
        set(record) != PREPARATION_RECORD_FIELDS
        or record.get("preparation_id") != preparation_id
        or type(record.get("schema_version")) is not int or record.get("schema_version") != 1
        or record.get("status") != "READY"
        or record.get("manifest_sha256") != manifest_hash
        or not isinstance(manifest_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", manifest_hash)
        or not _validate_utc_timestamp(record.get("generated_at_utc"))
    ):
        raise ValueError("Preparation provenance is absent, invalid, or mismatched.")
    return preparation_id, manifest_hash


def _verify_snapshot_hashes(snapshot_paths: Mapping[str, Path], expected_hashes: Mapping[str, str]) -> None:
    if set(snapshot_paths) != set(expected_hashes):
        raise ValueError("Snapshot hash manifest does not match its files.")
    for role, path in snapshot_paths.items():
        if _sha256_file(path) != expected_hashes[role]:
            raise ValueError("A restricted input snapshot changed during the experiment.")


def _read_block_ids(path: Path) -> list[str]:
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError):
        raise ValueError("Block ID input could not be read as UTF-8.") from None
    lines = text.splitlines()
    if not lines:
        raise ValueError("Block ID input is empty.")
    if any(not line or line != line.strip() or not BLOCK_ID_PATTERN.fullmatch(line) for line in lines):
        raise ValueError("Block ID input contains an empty or malformed entry.")
    if len(lines) != len(set(lines)):
        raise ValueError("Block ID input contains duplicate entries.")
    return lines


class _VerificationScope:
    __slots__ = ("active",)

    def __init__(self) -> None:
        self.active = True


@dataclass(frozen=True, slots=True, init=False)
class _VerifiedPreparation:
    """Experiment inputs released only by the common provenance gate.

    Instances are issued by ``_verified_preparation`` after ACL, snapshot,
    manifest, READY-record and consumption-state validation. They are valid
    only while the gate's snapshot lock is held; ``_require_verified`` rejects
    forged, expired, or wrong-mode instances before any model call or write.
    """

    mode: str
    restricted_root: Path
    preparation_id: str
    manifest_sha256: str
    snapshot_paths: Mapping[str, Path]
    snapshot_hashes: Mapping[str, str]
    input_hashes: Mapping[str, str]
    rows: tuple[dict[str, Any], ...]
    baseline: Mapping[str, list[dict[str, Any]]]
    consumption: Mapping[str, Any] | None
    source_run: Mapping[str, Any] | None
    _scope: _VerificationScope = field(repr=False, compare=False)
    _capability: object = field(repr=False, compare=False)

    def __init__(self, *_args, **_kwargs) -> None:
        raise TypeError("Verified preparations are issued only by the provenance gate.")

    @classmethod
    def _issue(cls, *, capability: object, **values: Any) -> "_VerifiedPreparation":
        if capability is not _VERIFICATION_CAPABILITY:
            raise TypeError("Verified preparation could not be issued.")
        instance = object.__new__(cls)
        for name, value in values.items():
            object.__setattr__(instance, name, value)
        object.__setattr__(instance, "_capability", capability)
        return instance

    def copy_rows(self) -> list[dict[str, Any]]:
        return [copy.deepcopy(row) for row in self.rows]


def _require_verified(value: Any, mode: str) -> "_VerifiedPreparation":
    if (
        not isinstance(value, _VerifiedPreparation)
        or getattr(value, "_capability", None) is not _VERIFICATION_CAPABILITY
        or not isinstance(getattr(value, "_scope", None), _VerificationScope)
        or not value._scope.active
        or value.mode != mode
    ):
        raise ValueError("A verified, active preparation package is required.")
    return value


def _input_roles(restricted_root: Path) -> set[str]:
    return {
        "block_id_file", *_restricted_source_paths(restricted_root),
        "preparation_manifest", "preparation_record",
    }


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _validate_consumption_record(
    record: Any,
    *,
    preparation_id: str,
    manifest_sha256: str,
    expected_status: str | None = None,
) -> dict[str, Any]:
    if not isinstance(record, dict) or set(record) != CONSUMPTION_RECORD_FIELDS:
        raise ValueError("Preparation consumption record is invalid.")
    if (
        type(record["schema_version"]) is not int or record["schema_version"] != LOCKED_RECORD_SCHEMA
        or record["preparation_id"] != preparation_id
        or record["manifest_sha256"] != manifest_sha256
        or not isinstance(record["attempt_id"], str) or not HEX32.fullmatch(record["attempt_id"])
        or not isinstance(record["output_name"], str)
        or not OUTPUT_NAME_PATTERN.fullmatch(record["output_name"])
        or record["status"] not in CONSUMPTION_STATUSES
        or not _validate_utc_timestamp(record["claimed_at_utc"])
        or not _validate_utc_timestamp(record["updated_at_utc"])
    ):
        raise ValueError("Preparation consumption record is invalid.")
    if expected_status is not None and record["status"] != expected_status:
        raise ValueError("Preparation consumption state does not permit this operation.")
    return dict(record)


def _validate_source_run_record(
    record: Any,
    *,
    consumption: Mapping[str, Any],
    preparation_id: str,
    manifest_sha256: str,
    input_hashes: Mapping[str, str],
) -> dict[str, Any]:
    if (
        not isinstance(record, dict)
        or set(record) != PROVENANCE_RECORD_ALLOWED_FIELDS
        or type(record.get("schema_version")) is not int or record["schema_version"] != RUN_RECORD_SCHEMA
        or record.get("attempt_id") != consumption["attempt_id"]
        or record.get("operation") != "run"
        or record.get("source_attempt_id") is not None
        or record.get("status") != "complete"
        or record.get("error_category") is not None
        or record.get("preparation_id") != preparation_id
        or record.get("preparation_manifest_sha256") != manifest_sha256
        or record.get("input_sha256") != dict(input_hashes)
    ):
        raise ValueError("Source run provenance does not match the verified preparation.")
    try:
        _validate_artifact_manifest(
            record.get("artifacts"), role="source", directory_name=consumption["output_name"],
        )
    except ValueError:
        raise ValueError("Source run provenance does not bind its output artifacts.") from None
    return copy.deepcopy(record)


@contextmanager
def _verified_preparation(
    block_id_file: Path,
    restricted_root: Path,
    *,
    mode: str,
) -> Iterator[_VerifiedPreparation]:
    """The single mandatory gate for running or finalizing an experiment.

    It verifies NTFS ACLs and ownership, snapshots and locks every consumed
    input, validates the manifest and READY record against the snapshot bytes,
    enforces single-use consumption state, and loads rows and evidence only
    from the locked snapshot. Nothing is released to callers otherwise.
    """
    with _snapshot_restricted_inputs(block_id_file, restricted_root, mode=mode) as (paths, hashes):
        preparation_id, manifest_hash = _validate_preparation_snapshot(
            paths, hashes, restricted_root=restricted_root,
        )
        input_hashes = {role: hashes[role] for role in _input_roles(restricted_root)}
        consumption = source_run = None
        if mode == "finalize":
            consumption = _validate_consumption_record(
                _read_preparation_json(paths["consumption_record"], PROVENANCE_RECORD_MAX_BYTES),
                preparation_id=preparation_id,
                manifest_sha256=manifest_hash,
                expected_status="CONSUMED",
            )
            source_run = _validate_source_run_record(
                _read_preparation_json(paths["source_run_record"], PROVENANCE_RECORD_MAX_BYTES),
                consumption=consumption,
                preparation_id=preparation_id,
                manifest_sha256=manifest_hash,
                input_hashes=input_hashes,
            )
        rows, baseline = load_experiment_inputs(
            paths["block_id_file"], source_paths=paths, restricted_root=restricted_root,
        )
        _verify_evidence_without_details(rows, paths["raw_log"])
        if not rows or any(not row.get("log_lines") for row in rows):
            raise ValueError("Requested evidence is missing from the restricted raw log.")
        scope = _VerificationScope()
        verified = _VerifiedPreparation._issue(
            capability=_VERIFICATION_CAPABILITY,
            mode=mode,
            restricted_root=restricted_root,
            preparation_id=preparation_id,
            manifest_sha256=manifest_hash,
            snapshot_paths=dict(paths),
            snapshot_hashes=dict(hashes),
            input_hashes=input_hashes,
            rows=tuple(copy.deepcopy(rows)),
            baseline=copy.deepcopy(baseline),
            consumption=consumption,
            source_run=source_run,
            _scope=scope,
        )
        try:
            yield verified
        finally:
            scope.active = False


def _reverify_consumed_snapshot(verified: _VerifiedPreparation) -> None:
    """Prove the bytes consumed during the run still match the gate's hashes."""
    _verify_snapshot_hashes(verified.snapshot_paths, verified.snapshot_hashes)


def _claim_preparation(
    verified: _VerifiedPreparation, attempt_id: str, output_name: str,
) -> tuple[Path, dict[str, Any]]:
    """Atomically claim the single-use package before any model call.

    The claim is an exclusive create: exactly one runner can win it, and a
    claim left behind by an interrupted run keeps blocking replay. A new
    preparation package is required to run again.
    """
    _require_verified(verified, "run")
    if not isinstance(output_name, str) or not OUTPUT_NAME_PATTERN.fullmatch(output_name):
        raise ValueError("Experiment output name is not permitted.")
    root = verified.restricted_root
    provenance_dir = _resolve_under_root(root / "Provenance", root, must_exist=True)
    path = _resolve_under_root(
        provenance_dir / _consumption_record_name(verified.preparation_id), root, must_exist=False,
    )
    now = _utc_now()
    record = _validate_consumption_record(
        {
            "schema_version": LOCKED_RECORD_SCHEMA,
            "preparation_id": verified.preparation_id,
            "manifest_sha256": verified.manifest_sha256,
            "attempt_id": attempt_id,
            "output_name": output_name,
            "status": "CLAIMED",
            "claimed_at_utc": now,
            "updated_at_utc": now,
        },
        preparation_id=verified.preparation_id,
        manifest_sha256=verified.manifest_sha256,
    )
    try:
        _write_json_exclusive(path, record)
    except FileExistsError:
        raise _PreparationConsumedError("Preparation package was already claimed or consumed.") from None
    return path, record


def _write_json_exclusive(path: Path, record: Mapping[str, Any]) -> None:
    """Create ``path`` with ``record``; raise FileExistsError if it already exists."""
    payload = (json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOINHERIT", 0)
    descriptor = os.open(path, flags, 0o600)
    with os.fdopen(descriptor, "wb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def _set_consumption_status(path: Path, record: Mapping[str, Any], status: str) -> dict[str, Any]:
    if record.get("status") != "CLAIMED" or status not in {"CONSUMED", "FAILED"}:
        raise ValueError("Preparation consumption transition is invalid.")
    updated = _validate_consumption_record(
        dict(record, status=status, updated_at_utc=_utc_now()),
        preparation_id=record["preparation_id"],
        manifest_sha256=record["manifest_sha256"],
    )
    _write_json_atomic(path, updated)
    return updated


def _resolve_experiment_output_dir(path: Path, root: Path | None = None) -> Path:
    root = _selected_restricted_root(root)
    try:
        resolved_root = root.resolve(strict=True)
    except (OSError, RuntimeError, ValueError):
        raise ValueError("Restricted output root validation failed.") from None
    resolved = _resolve_under_root(path, root, must_exist=False)
    if resolved.parent != resolved_root:
        raise ValueError("Experiment output must be a direct child of the restricted area.")
    if resolved in {resolved_root / "Inputs", resolved_root / "Provenance"}:
        raise ValueError("Experiment output cannot target restricted input or provenance storage.")
    return resolved


def _select_experiment_inputs(
    requested_ids: list[str],
    all_prior_failures: list[dict[str, Any]],
    retry_results: list[dict[str, Any]],
    diagnostic_records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Select and cross-check requested synthetic or restricted records."""
    if not requested_ids:
        raise ValueError("Block ID input is empty.")
    requested = set(requested_ids)
    selected_rows = [row for row in all_prior_failures if row.get("block_id") in requested]
    selected = {row["block_id"]: row for row in selected_rows}
    if len(selected_rows) != len(selected) or set(selected) != requested:
        raise ValueError("Requested blocks are missing or duplicated in feature/label inputs.")
    required_fields = {
        "block_id", "model_prediction", "anomaly_score", "ground_truth_label",
        "raw_log_line_count", "previous_raw_log_lines",
    }
    if any(not required_fields.issubset(row) for row in selected.values()):
        raise ValueError("A requested block lacks required prediction or label fields.")

    retry_by_id: dict[str, dict[str, Any]] = {}
    for row in retry_results:
        if not isinstance(row, dict):
            continue
        block_id = row.get("block_id")
        if block_id in requested:
            if block_id in retry_by_id:
                raise ValueError("Retry input contains duplicate requested records.")
            retry_by_id[block_id] = row
    if set(retry_by_id) != requested:
        raise ValueError("Retry input does not contain every requested block.")
    for block_id, row in selected.items():
        retry = retry_by_id[block_id]
        if retry.get("status") != "error":
            raise ValueError("A requested baseline retry is not in the expected failure state.")
        try:
            predictions_match = int(retry["model_prediction"]) == row["model_prediction"]
            scores_match = float(retry["anomaly_score"]) == row["anomaly_score"]
        except (KeyError, TypeError, ValueError, OverflowError):
            raise ValueError("A requested baseline retry lacks valid comparison metadata.") from None
        if not predictions_match or not scores_match:
            raise ValueError("Baseline prediction metadata does not match the requested source records.")
        row["baseline_retry_result"] = retry

    baseline: dict[str, list[dict[str, Any]]] = {block_id: [] for block_id in requested_ids}
    diagnostic_fields = (
        "attempt_ordinal", "attempt_id", "done_reason", "eval_count",
        "prompt_eval_count", "generation_duration_seconds", "request_duration_seconds",
        "response_char_length", "response_utf8_byte_length", "json_parse_status",
        "json_parse_error_type", "json_parse_position", "json_parse_line",
        "json_parse_column", "ends_with_object_closing_brace",
    )
    for record in diagnostic_records:
        block_id = record.get("block_id")
        if block_id in baseline:
            baseline[block_id].append({key: record.get(key) for key in diagnostic_fields} | {
                "json_parse_error_message": None,
            })
    if any(len(baseline[block_id]) != REQUIRED_ATTEMPTS for block_id in requested_ids):
        raise ValueError("Diagnostic input lacks the required number of records for a requested block.")
    return [selected[block_id] for block_id in requested_ids], baseline


def _restricted_source_paths(restricted_root: Path | None = None) -> dict[str, Path]:
    inputs = _selected_restricted_root(restricted_root) / "Inputs"
    return {
        "selected_blocks": inputs / "selected_blocks.csv",
        "previous_explanations": inputs / "llm_explanations.json",
        "predictions": inputs / "test_predictions.csv",
        "raw_log": inputs / "HDFS.log",
        "retry_results": inputs / "retry_results.json",
        "baseline_diagnostics": inputs / "failed_attempt_diagnostics.csv",
        "prior_success_failure_comparison": inputs / "success_vs_failure_comparison.csv",
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@_safe_api_errors
def load_experiment_inputs(
    block_id_file: Path,
    *,
    source_paths: Mapping[str, Path] | None = None,
    restricted_root: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    selected_root = _selected_restricted_root(restricted_root)
    restricted_sources = _restricted_source_paths(selected_root)
    sources = restricted_sources if source_paths is None else {
        name: source_paths[name] for name in restricted_sources
    }
    block_id_path = _resolve_under_root(block_id_file, selected_root, must_exist=True)
    requested_ids = _read_block_ids(block_id_path)
    resolved = {
        name: _resolve_under_root(path, selected_root, must_exist=True)
        for name, path in sources.items()
    }
    try:
        all_prior_failures = load_failed_inputs(
            resolved["selected_blocks"], resolved["previous_explanations"], resolved["predictions"],
        )
    except Exception:
        raise ValueError("Restricted feature, label, or prediction input validation failed.") from None
    try:
        retry_results = json.loads(resolved["retry_results"].read_text(encoding="utf-8"))
        if not isinstance(retry_results, list):
            raise ValueError
        with resolved["baseline_diagnostics"].open("r", encoding="utf-8-sig", newline="") as stream:
            diagnostics = list(csv.DictReader(stream))
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError):
        raise ValueError("Restricted retry or diagnostic input is missing or malformed.") from None
    return _select_experiment_inputs(requested_ids, all_prior_failures, retry_results, diagnostics)


def _verify_evidence_without_details(rows: list[dict[str, Any]], raw_log: Path) -> None:
    try:
        verify_and_load_evidence(rows, raw_log)
    except Exception:
        raise ValueError("Restricted raw-log evidence validation failed.") from None


PROVENANCE_RECORD_ALLOWED_FIELDS = {
    "schema_version", "attempt_id", "operation", "source_attempt_id", "generated_at_utc",
    "status", "error_category", "input_sha256", "experiment_config", "runtime",
    "preparation_id", "preparation_manifest_sha256", "artifacts",
}
PROVENANCE_ERROR_CATEGORIES = frozenset({
    "output_conflict", "restricted_storage_failure", "input_or_validation_failure",
    "experiment_failure", "incomplete_or_invalid_results", "provenance_update_failure",
    "staging_cleanup_failure", "output_provenance_mismatch", "preparation_already_consumed",
    "operation_in_progress", "interrupted_operation", "source_artifact_mismatch",
})


def _build_provenance_record(
    attempt_id: str,
    input_sha256: dict[str, str],
    *,
    status: str,
    error_category: str | None = None,
    preparation_id: str | None = None,
    preparation_manifest_sha256: str | None = None,
    operation: str = "run",
    source_attempt_id: str | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": RUN_RECORD_SCHEMA,
        "attempt_id": attempt_id,
        "operation": operation,
        "source_attempt_id": source_attempt_id,
        "preparation_id": preparation_id,
        "preparation_manifest_sha256": preparation_manifest_sha256,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "error_category": error_category,
        "input_sha256": dict(input_sha256),
        "experiment_config": {
            "model_name": "qwen3:4b",
            "model_digest": "UNKNOWN",
            "baseline_num_predict": 512,
            "experiment_num_predict": NUM_PREDICT,
            "num_ctx": 4096,
            "temperature": 0.1,
            "required_attempts_per_block": REQUIRED_ATTEMPTS,
        },
        "runtime": {
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
        },
        "artifacts": None,
    }


def _safe_error_category(exc: Exception) -> str:
    if isinstance(exc, _OperationBusyError):
        return "operation_in_progress"
    if isinstance(exc, _PreparationConsumedError):
        return "preparation_already_consumed"
    if isinstance(exc, _SourceArtifactMismatch):
        return "source_artifact_mismatch"
    if isinstance(exc, _OutputProvenanceMismatch):
        return "output_provenance_mismatch"
    if isinstance(exc, _IncompleteExperimentError):
        return "incomplete_or_invalid_results"
    if isinstance(exc, _ProvenanceUpdateError):
        return "provenance_update_failure"
    if isinstance(exc, _StagingCleanupError):
        return "staging_cleanup_failure"
    if isinstance(exc, FileExistsError):
        return "output_conflict"
    if isinstance(exc, OSError):
        return "restricted_storage_failure"
    if isinstance(exc, ValueError):
        return "input_or_validation_failure"
    return "experiment_failure"


def _write_provenance_record(
    record: dict[str, Any],
    provenance_dir: Path | None = None,
    *,
    _test_allowed_root: Path | None = None,
    restricted_root: Path | None = None,
    record_path: Path | None = None,
) -> Path:
    if _test_allowed_root is not None:
        allowed_root = _test_allowed_root
    elif restricted_root is not None:
        allowed_root = restricted_root
    else:
        allowed_root = _selected_restricted_root()
    provenance_dir = allowed_root / "Provenance" if provenance_dir is None else provenance_dir
    if set(record) != PROVENANCE_RECORD_ALLOWED_FIELDS or record.get("status") not in {"running", "complete", "failed"}:
        raise ValueError("Provenance record does not match the restricted allowlist.")
    if type(record.get("schema_version")) is not int or record["schema_version"] != RUN_RECORD_SCHEMA:
        raise ValueError("Provenance schema version is invalid.")
    if not isinstance(record.get("attempt_id"), str) or not HEX32.fullmatch(record["attempt_id"]):
        raise ValueError("Provenance attempt identifier is invalid.")
    operation = record.get("operation")
    source_attempt_id = record.get("source_attempt_id")
    if operation not in {"run", "finalize"}:
        raise ValueError("Provenance operation is invalid.")
    if source_attempt_id is not None and (
        not isinstance(source_attempt_id, str) or not HEX32.fullmatch(source_attempt_id)
    ):
        raise ValueError("Provenance source attempt identifier is invalid.")
    if operation == "run" and source_attempt_id is not None:
        raise ValueError("Run provenance cannot reference a source attempt.")
    if (
        operation == "finalize" and record.get("status") in {"running", "complete"}
        and source_attempt_id is None
    ):
        raise ValueError("Finalize provenance requires its verified source attempt.")
    preparation_id = record.get("preparation_id")
    preparation_hash = record.get("preparation_manifest_sha256")
    if (preparation_id is None) != (preparation_hash is None):
        raise ValueError("Provenance preparation identity is incomplete.")
    if preparation_id is not None and (
        not isinstance(preparation_id, str) or not re.fullmatch(r"[0-9a-f]{32}", preparation_id)
        or not isinstance(preparation_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", preparation_hash)
    ):
        raise ValueError("Provenance preparation identity is invalid.")
    if record.get("status") in {"running", "complete"} and preparation_id is None:
        raise ValueError("Running experiments require a verified preparation package.")
    try:
        parsed_timestamp = datetime.fromisoformat(record["generated_at_utc"].replace("Z", "+00:00"))
    except (AttributeError, TypeError, ValueError):
        raise ValueError("Provenance timestamp is invalid.") from None
    if parsed_timestamp.tzinfo is None or parsed_timestamp.utcoffset() != timezone.utc.utcoffset(parsed_timestamp):
        raise ValueError("Provenance timestamp must be UTC.")
    category = record.get("error_category")
    if category is not None and category not in PROVENANCE_ERROR_CATEGORIES:
        raise ValueError("Provenance error category is invalid.")
    config = record.get("experiment_config")
    expected_config = {
        "model_name", "model_digest", "baseline_num_predict", "experiment_num_predict",
        "num_ctx", "temperature", "required_attempts_per_block",
    }
    if not isinstance(config, dict) or set(config) != expected_config:
        raise ValueError("Provenance experiment configuration is invalid.")
    if any(not isinstance(config[key], str) for key in ("model_name", "model_digest")):
        raise ValueError("Provenance model metadata is invalid.")
    if any(type(config[key]) is not int for key in (
        "baseline_num_predict", "experiment_num_predict", "num_ctx", "required_attempts_per_block",
    )) or type(config["temperature"]) not in {int, float}:
        raise ValueError("Provenance numeric configuration is invalid.")
    if (
        config["model_name"] != "qwen3:4b"
        or config["model_digest"] != "UNKNOWN" and not re.fullmatch(r"[0-9a-f]{64}", config["model_digest"])
        or config["baseline_num_predict"] != 512
        or config["experiment_num_predict"] != NUM_PREDICT
        or config["num_ctx"] != 4096
        or not math.isfinite(config["temperature"])
        or config["temperature"] != 0.1
        or config["required_attempts_per_block"] != REQUIRED_ATTEMPTS
    ):
        raise ValueError("Provenance configuration contains an unexpected value.")
    runtime = record.get("runtime")
    if not isinstance(runtime, dict) or set(runtime) != {"python_version", "platform"} or any(
        not isinstance(runtime[key], str) for key in runtime
    ):
        raise ValueError("Provenance runtime metadata is invalid.")
    if runtime["python_version"] != sys.version.split()[0] or runtime["platform"] != platform.platform():
        raise ValueError("Provenance runtime contains unexpected values.")
    hashes = record.get("input_sha256")
    permitted_hash_names = {
        "block_id_file", *_restricted_source_paths(allowed_root).keys(),
        "preparation_manifest", "preparation_record",
    }
    if not isinstance(hashes, dict) or any(
        key not in permitted_hash_names or not isinstance(value, str)
        or not re.fullmatch(r"[0-9a-f]{64}", value)
        for key, value in hashes.items()
    ) or (record["status"] in {"running", "complete"} and set(hashes) != permitted_hash_names):
        raise ValueError("Provenance input hashes are malformed.")
    artifacts = record.get("artifacts")
    if record["status"] == "complete":
        # A complete record is the only proof of what an operation published:
        # it must name every output file and its SHA-256.
        _validate_artifact_manifest(artifacts, role="source" if operation == "run" else "derived")
    elif artifacts is not None:
        raise ValueError("Only complete provenance may describe output artifacts.")
    resolved_dir = _resolve_under_root(provenance_dir, allowed_root, must_exist=True)
    expected_dir = allowed_root.resolve(strict=True) / "Provenance"
    if not resolved_dir.is_dir() or resolved_dir != expected_dir:
        raise ValueError("Restricted provenance directory is unavailable.")
    path = record_path or (resolved_dir / _run_record_name(record["attempt_id"]))
    path = _resolve_under_root(path, resolved_dir, must_exist=record_path is not None)
    if record_path is None and path.exists():
        raise FileExistsError("Provenance attempt already exists.")
    try:
        _write_json_atomic(path, record)
    except OSError:
        raise OSError("Restricted provenance could not be written.") from None
    return path


def _write_provenance_state(
    record: dict[str, Any], *, restricted_root: Path, record_path: Path | None = None,
) -> Path:
    try:
        return _write_provenance_record(
            record, restricted_root=restricted_root, record_path=record_path,
        )
    except Exception:
        raise _ProvenanceUpdateError("Provenance state could not be updated.") from None


SNAPSHOT_CLEANUP_WARNING = (
    "Token-limit output was published, but its snapshot workspace could not be removed; "
    "run --recover-interrupted."
)
ARTIFACT_SET_MISMATCH = "Output artifacts do not match their recorded manifest."
ARTIFACT_READ_FAILURE = "Restricted JSON artifact is missing, oversized, or malformed."


def _artifact_size_limit(relative: str) -> int:
    if relative.startswith(f"{RAW_ARTIFACT_DIR}/"):
        return RAW_RECORD_MAX_BYTES
    if relative == "experiment_summary.json":
        return SUMMARY_JSON_MAX_BYTES
    return RESULTS_JSON_MAX_BYTES


def _validate_artifact_manifest(
    manifest: Any,
    *,
    role: str,
    directory_name: str | None = None,
    max_raw_files: int | None = None,
) -> dict[str, Any]:
    """Check the shape of an output artifact manifest; it never reads files.

    Only the fixed output names and, for source artifacts, raw-response
    records directly inside ``raw_responses/`` are accepted. No other path,
    separator or traversal can be expressed.
    """
    keys = {"schema_version", "role", "directory", "files"}
    if role == "derived":
        keys |= {"source_attempt_id", "source_artifacts_sha256"}
    elif role != "source":
        raise ValueError("Output artifact manifest is invalid.")
    if (
        not isinstance(manifest, dict) or set(manifest) != keys
        or type(manifest["schema_version"]) is not int or manifest["schema_version"] != ARTIFACT_MANIFEST_SCHEMA
        or manifest["role"] != role
        or not isinstance(manifest["directory"], str)
        or not isinstance(manifest["files"], dict)
    ):
        raise ValueError("Output artifact manifest is invalid.")
    directory = manifest["directory"]
    if role == "source":
        valid_directory = OUTPUT_NAME_PATTERN.fullmatch(directory) is not None and not directory.startswith(".token-limit-")
    else:
        suffix = directory[len(FINALIZED_OUTPUT_PREFIX):]
        valid_directory = directory.startswith(FINALIZED_OUTPUT_PREFIX) and HEX32.fullmatch(suffix) is not None
        if (
            not isinstance(manifest["source_attempt_id"], str) or not HEX32.fullmatch(manifest["source_attempt_id"])
            or not isinstance(manifest["source_artifacts_sha256"], str)
            or not HEX64.fullmatch(manifest["source_artifacts_sha256"])
        ):
            raise ValueError("Output artifact manifest is invalid.")
    if not valid_directory or (directory_name is not None and directory != directory_name):
        raise ValueError("Output artifact manifest is invalid.")
    files = manifest["files"]
    raw_names = [name for name in files if name not in OUTPUT_ARTIFACT_FILES]
    if (
        any(name not in files for name in OUTPUT_ARTIFACT_FILES)
        or any(not isinstance(value, str) or not HEX64.fullmatch(value) for value in files.values())
        or (role == "derived" and raw_names)
        or any(
            not isinstance(name, str) or not name.startswith(f"{RAW_ARTIFACT_DIR}/")
            or not RAW_ARTIFACT_NAME.fullmatch(name[len(RAW_ARTIFACT_DIR) + 1:])
            for name in raw_names
        )
        or (max_raw_files is not None and len(raw_names) > max_raw_files)
    ):
        raise ValueError("Output artifact manifest is invalid.")
    return manifest


def _artifact_manifest_digest(manifest: Mapping[str, Any]) -> str:
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()


def _list_artifact_files(directory: Path, *, allow_raw: bool) -> list[str]:
    """List an output directory against the fixed allowlist; reject anything else.

    Links, junctions and other reparse points are never followed. An entry
    outside the allowlist (an added file, a marker, a subdirectory) fails.
    """
    def plain(metadata: os.stat_result, *, directory_expected: bool) -> bool:
        if _is_reparse_or_link(metadata):
            return False
        return stat.S_ISDIR(metadata.st_mode) if directory_expected else stat.S_ISREG(metadata.st_mode)

    try:
        if not plain(directory.lstat(), directory_expected=True):
            raise ValueError(ARTIFACT_SET_MISMATCH)
        names: list[str] = []
        with os.scandir(directory) as entries:
            for entry in entries:
                metadata = entry.stat(follow_symlinks=False)
                if entry.name in OUTPUT_ARTIFACT_FILES and plain(metadata, directory_expected=False):
                    names.append(entry.name)
                elif allow_raw and entry.name == RAW_ARTIFACT_DIR and plain(metadata, directory_expected=True):
                    with os.scandir(entry.path) as raw_entries:
                        for raw in raw_entries:
                            if (
                                not RAW_ARTIFACT_NAME.fullmatch(raw.name)
                                or not plain(raw.stat(follow_symlinks=False), directory_expected=False)
                            ):
                                raise ValueError(ARTIFACT_SET_MISMATCH)
                            names.append(f"{RAW_ARTIFACT_DIR}/{raw.name}")
                else:
                    raise ValueError(ARTIFACT_SET_MISMATCH)
    except OSError:
        raise ValueError(ARTIFACT_SET_MISMATCH) from None
    if any(name not in names for name in OUTPUT_ARTIFACT_FILES):
        raise ValueError(ARTIFACT_SET_MISMATCH)
    return sorted(names)


def _read_artifact_bytes(directory: Path, names: list[str]) -> dict[str, bytes]:
    contents: dict[str, bytes] = {}
    for name in names:
        try:
            contents[name] = _read_bounded_bytes(directory.joinpath(*name.split("/")), _artifact_size_limit(name))
        except (OSError, ValueError):
            raise ValueError(ARTIFACT_READ_FAILURE) from None
    return contents


def _build_artifact_manifest(
    directory: Path,
    *,
    role: str,
    directory_name: str,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Hash every allowed file of a directory this process has just written."""
    names = _list_artifact_files(directory, allow_raw=role == "source")
    contents = _read_artifact_bytes(directory, names)
    manifest = {
        "schema_version": ARTIFACT_MANIFEST_SCHEMA,
        "role": role,
        "directory": directory_name,
        "files": {name: hashlib.sha256(data).hexdigest() for name, data in contents.items()},
        **(dict(extra) if extra else {}),
    }
    return _validate_artifact_manifest(manifest, role=role, directory_name=directory_name)


def _load_verified_artifacts(directory: Path, manifest: Mapping[str, Any]) -> dict[str, bytes]:
    """Return the exact bytes of every manifest file, or fail without side effects.

    The file set must equal the manifest's set exactly (no missing, added or
    substituted entry), and every byte returned is the byte that was hashed,
    so later parsing cannot see content other than the verified content.
    """
    expected = sorted(manifest["files"])
    allow_raw = manifest["role"] == "source"
    if _list_artifact_files(directory, allow_raw=allow_raw) != expected:
        raise ValueError(ARTIFACT_SET_MISMATCH)
    contents = _read_artifact_bytes(directory, expected)
    if any(hashlib.sha256(data).hexdigest() != manifest["files"][name] for name, data in contents.items()):
        raise ValueError(ARTIFACT_SET_MISMATCH)
    if _list_artifact_files(directory, allow_raw=allow_raw) != expected:
        raise ValueError(ARTIFACT_SET_MISMATCH)
    return contents


def _validate_staged_outputs(output_dir: Path, summary: Mapping[str, Any]) -> bool:
    """Validate generated files and summary consistency before publishing a run."""
    required = (
        "experiment_results.json", "experiment_results.csv",
        "comparison_512_vs_1024.csv", "experiment_summary.json", "experiment_report.md",
    )
    for name in required:
        candidate = _resolve_under_root(output_dir / name, output_dir, must_exist=True)
        if not candidate.is_file() or candidate.stat().st_size == 0:
            raise ValueError("Staged experiment output is incomplete.")
    try:
        results = _read_bounded_json(output_dir / "experiment_results.json", RESULTS_JSON_MAX_BYTES)
        saved_summary = _read_bounded_json(output_dir / "experiment_summary.json", SUMMARY_JSON_MAX_BYTES)
        csv_results = _read_bounded_csv(output_dir / "experiment_results.csv", RESULTS_JSON_MAX_BYTES)
        csv_comparison = _read_bounded_csv(output_dir / "comparison_512_vs_1024.csv", RESULTS_JSON_MAX_BYTES)
    except (OSError, UnicodeError, csv.Error, json.JSONDecodeError, ValueError):
        raise ValueError("Staged experiment output is malformed.") from None
    if not isinstance(results, list) or not isinstance(saved_summary, dict) or saved_summary != dict(summary):
        raise ValueError("Staged experiment output does not match its run summary.")
    count_fields = ("target_block_count", "completed_block_count", "attempts_expected", "attempts_recorded", "valid_block_count")
    if any(type(summary.get(key)) is not int or summary[key] < 0 for key in count_fields):
        raise ValueError("Staged experiment summary has invalid counts.")
    if len(results) != summary["completed_block_count"]:
        raise ValueError("Staged experiment result count does not match its summary.")
    result_ids = [row.get("block_id") for row in results if isinstance(row, dict)]
    target_ids = summary.get("target_block_ids")
    if (
        len(result_ids) != len(results)
        or not isinstance(target_ids, list)
        or result_ids != target_ids
        or len(csv_results) != len(results)
        or len(csv_comparison) != len(results)
    ):
        raise ValueError("Staged experiment outputs are not mutually consistent.")
    return (
        summary["target_block_count"] > 0
        and summary["completed_block_count"] == summary["target_block_count"]
        and summary["valid_block_count"] == summary["target_block_count"]
        and summary["attempts_recorded"] == summary["attempts_expected"]
    )


def _write_invalid_marker(directory: Path, marker_name: str) -> None:
    try:
        (directory / marker_name).write_text(
            "This output was not published as a complete verified experiment.\n",
            encoding="utf-8",
        )
    except OSError:
        pass


def _remove_owned_staging(
    directory: Path, restricted_root: Path, expected_identity: tuple[int, int] | None,
) -> None:
    safe_directory = _resolve_experiment_output_dir(directory, restricted_root)
    if not safe_directory.name.startswith(RUN_STAGING_PREFIX):
        raise _StagingCleanupError("Owned staging directory could not be verified.") from None
    if not safe_directory.exists():
        return
    try:
        metadata = safe_directory.stat()
    except OSError:
        raise _StagingCleanupError("Staging ownership could not be checked.") from None
    if (
        not safe_directory.is_dir()
        or expected_identity is None
        or (int(metadata.st_dev), int(metadata.st_ino)) != expected_identity
    ):
        raise _StagingCleanupError("Staging ownership could not be verified.") from None
    try:
        shutil.rmtree(safe_directory)
    except OSError:
        _write_invalid_marker(safe_directory, "INVALID_STAGING")
        raise _StagingCleanupError("Staging cleanup failed.") from None


def _remove_owned_published_output(
    directory: Path, restricted_root: Path, expected_identity: tuple[int, int] | None,
) -> None:
    try:
        safe_directory = _resolve_experiment_output_dir(directory, restricted_root)
    except Exception:
        raise _OutputProvenanceMismatch("Published output location could not be verified.") from None
    if expected_identity is None:
        raise _OutputProvenanceMismatch("Published output ownership could not be verified.") from None
    try:
        metadata = safe_directory.stat()
        if not safe_directory.is_dir() or (int(metadata.st_dev), int(metadata.st_ino)) != expected_identity:
            raise _OutputProvenanceMismatch("Published output ownership changed.") from None
    except _OutputProvenanceMismatch:
        raise
    except OSError:
        raise _OutputProvenanceMismatch("Published output ownership could not be checked.") from None
    try:
        shutil.rmtree(safe_directory)
    except _OutputProvenanceMismatch:
        raise
    except OSError:
        _write_invalid_marker(safe_directory, "INVALID_OUTPUT")
        raise _OutputProvenanceMismatch("Output/provenance state could not be reconciled.") from None


def _sanitize_explanation(explanation: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value for key, value in explanation.items()
        if key not in {"evidence"}
    } | {"evidence_count": len(explanation.get("evidence", []))}


def _redact_row_evidence(
    rows: list[dict[str, Any]],
) -> tuple[EvidenceRedactor, tuple[RedactedBlockEvidence, ...]]:
    """Redact one batch and retain its private alias scope for result text."""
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


def _create_analyzer(
    diagnostic_sink: Callable[[dict[str, Any]], None],
    raw_response_sink: Callable[[dict[str, Any]], None] | None,
) -> Any:
    """Create the experiment analyzer; the only place the Ollama client is built."""
    from src.llm.analyzer import HDFSLogAnalyzer
    from src.llm.client import OllamaClient

    return HDFSLogAnalyzer(
        client=OllamaClient(model="qwen3:4b", num_predict=NUM_PREDICT),
        diagnostics_sink=diagnostic_sink,
        raw_response_sink=raw_response_sink,
    )


def _execute_verified(
    verified: _VerifiedPreparation,
    output_dir: Path,
    *,
    store_raw_responses: bool = False,
    _claimed_output: object | None = None,
) -> dict[str, Any]:
    """Make the model calls for one verified, claimed preparation package.

    Rows, baseline diagnostics and the prior comparison come exclusively from
    the gate's locked snapshot; callers cannot supply their own records.
    """
    verified = _require_verified(verified, "run")
    allowed_output_root = verified.restricted_root
    rows = verified.copy_rows()
    baseline = copy.deepcopy(dict(verified.baseline))
    prior_comparison_path = verified.snapshot_paths["prior_success_failure_comparison"]
    output_dir = _resolve_experiment_output_dir(output_dir, allowed_output_root)
    if output_dir.exists():
        if _claimed_output is not _OUTPUT_CLAIM or not output_dir.is_dir() or any(output_dir.iterdir()):
            raise FileExistsError("Refusing to overwrite existing token-limit experiment output.")
    elif _claimed_output is _OUTPUT_CLAIM:
        raise FileNotFoundError("Claimed token-limit output directory is unavailable.")
    redactor, redacted_evidence = _redact_row_evidence(rows)
    if _claimed_output is not _OUTPUT_CLAIM:
        output_dir.mkdir(parents=True, exist_ok=False)
    raw_dir = output_dir / "raw_responses"
    if store_raw_responses:
        secure_raw_response_directory(raw_dir)
        if not raw_dir.is_dir():
            raise RuntimeError("Raw-response ACL setup did not create a verified directory.")

    start_utc = datetime.now(timezone.utc).isoformat()
    started = time.perf_counter()
    results: list[dict[str, Any]] = []
    persistence_failures: list[dict[str, str]] = []

    for row, evidence in zip(rows, redacted_evidence, strict=True):
        block_id = row["block_id"]
        attempts: list[dict[str, Any]] = []
        valid_explanations: list[dict[str, Any]] = []

        def diagnostic_sink(record: dict[str, Any]) -> None:
            summary = {
                key: value for key, value in record.items()
                if key not in {"raw_response", "content", "original_error"}
            }
            summary["attempt_ordinal"] = ordinal
            summary["num_predict"] = NUM_PREDICT
            if record.get("status") == "success":
                summary.update({
                    "json_parse_status": "pass", "schema_validation_status": "pass",
                    "evidence_index_validation_status": "pass",
                })
            else:
                kind = record.get("error_kind")
                summary.update({
                    "json_parse_status": "fail" if kind == "json_parse" else "not_run",
                    "schema_validation_status": "not_run" if kind == "json_parse" else "fail" if kind == "schema_validation" else "not_run",
                    "evidence_index_validation_status": "not_run" if kind in {"json_parse", "schema_validation"} else "fail" if kind == "evidence_index_validation" else "not_run",
                })
            attempts.append(summary)

        def raw_response_sink(record: dict[str, Any]) -> None:
            attempt_id = record.get("attempt_id") or str(uuid.uuid4())
            name = f"{attempt_id}.json"
            raw_record = {
                key: value for key, value in record.items()
                if key not in {"content", "original_error"}
            }
            raw_record.update({"attempt_ordinal": ordinal, "num_predict": NUM_PREDICT})
            failure_type = None
            try:
                _write_json_atomic(raw_dir / name, raw_record)
            except Exception as exc:
                failure_type = type(exc).__name__
            if failure_type is not None:
                persistence_failures.append({
                    "attempt_id": str(attempt_id), "error_type": failure_type,
                })
                raw_record.clear()
                del raw_record, record
                raise DiagnosticPersistenceError("Raw diagnostic write failed.")
            if attempts and attempts[-1].get("attempt_id") == attempt_id:
                attempts[-1]["raw_response_file"] = f"raw_responses/{name}"

        analyzer = _create_analyzer(
            diagnostic_sink, raw_response_sink if store_raw_responses else None,
        )

        for ordinal in range(1, REQUIRED_ATTEMPTS + 1):
            try:
                explanation = analyzer.explain_redacted_block(
                    evidence=evidence,
                    prediction=row["model_prediction"],
                    anomaly_score=row["anomaly_score"],
                )
                explanation, redaction_count = redactor.redact_additional_value(explanation)
                explanation["privacy_redaction_applied"] = redaction_count > 0
                valid_explanations.append(_sanitize_explanation(explanation))
                attempts[-1]["generation_status"] = "success"
            except DiagnosticPersistenceError:
                _append_result(results, row, attempts, valid_explanations, baseline, "diagnostic_persistence_error")
                _persist_outputs(
                    output_dir, results, rows, baseline, start_utc, started, persistence_failures,
                    complete=False, prior_comparison_path=prior_comparison_path,
                )
                raise
            except Exception as exc:
                if not attempts or attempts[-1].get("attempt_ordinal") != ordinal:
                    attempts.append({
                        "attempt_id": None,
                        "attempt_ordinal": ordinal, "num_predict": NUM_PREDICT,
                        "generation_status": "error", "error_type": type(exc).__name__,
                        "error_message": "Explanation failed; details omitted.", "diagnostic_status": "missing",
                    })
                else:
                    attempts[-1]["generation_status"] = "error"
                    attempts[-1]["exception_class"] = type(exc).__name__
                    attempts[-1].setdefault("error_message", "Explanation failed; details omitted.")

        _append_result(results, row, attempts, valid_explanations, baseline, "completed")
        _persist_outputs(
            output_dir, results, rows, baseline, start_utc, started, persistence_failures,
            complete=False, prior_comparison_path=prior_comparison_path,
        )

    summary = _persist_outputs(
        output_dir, results, rows, baseline, start_utc, started, persistence_failures,
        complete=True, prior_comparison_path=prior_comparison_path,
    )
    return summary


def _append_result(results, row, attempts, explanations, baseline, status):
    block_id = row["block_id"]
    results.append({
        "block_id": block_id,
        "model_prediction": row["model_prediction"],
        "anomaly_score": row["anomaly_score"],
        "ground_truth_label": row["ground_truth_label"],
        "baseline_512_attempts": baseline[block_id],
        "attempt_count": len(attempts),
        "valid_explanation_count": len(explanations),
        "status": status if status != "completed" else ("success" if explanations else "error"),
        "explanations": explanations,
        "attempts": attempts,
    })


def _csv_rows(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value for key, value in row.items()} for row in results]


def _persist_outputs(
    output_dir, results, rows, baseline, start_utc, started, persistence_failures,
    *, complete, prior_comparison_path: Path | None = None,
):
    if prior_comparison_path is None:
        prior_comparison_path = _restricted_source_paths()["prior_success_failure_comparison"]
    result_fields = ["block_id", "model_prediction", "anomaly_score", "ground_truth_label", "attempt_count", "valid_explanation_count", "status", "explanations", "attempts"]
    _write_json_atomic(output_dir / "experiment_results.json", results)
    _write_csv(output_dir / "experiment_results.csv", _csv_rows(results), result_fields)

    comparison = _comparison_rows(results)
    _write_csv(output_dir / "comparison_512_vs_1024.csv", _csv_rows(comparison), list(comparison[0].keys()) if comparison else ["block_id"])

    successful_blocks = sum(result["status"] == "success" for result in results)
    raw_records = _read_raw_records(output_dir, max_records=len(rows) * REQUIRED_ATTEMPTS)
    all_attempts = [attempt for result in results for attempt in result["attempts"]]
    reasons = {}
    errors = {}
    for record in all_attempts:
        reason = record.get("done_reason") or "not_provided"
        reasons[reason] = reasons.get(reason, 0) + 1
        kind = record.get("error_kind")
        if kind:
            key = f"{kind}:{record.get('error_type', 'unknown')}"
            errors[key] = errors.get(key, 0) + 1
    length_valid = sum(record.get("done_reason") == "length" and record.get("generation_status") == "success" for record in all_attempts)
    summary = {
        "started_at_utc": start_utc,
        "finished_at_utc": datetime.now(timezone.utc).isoformat() if complete else None,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "num_predict_baseline": 512,
        "num_predict_experiment": NUM_PREDICT,
        "num_ctx": 4096,
        "temperature": 0.1,
        "model": "qwen3:4b",
        "target_block_ids": [row["block_id"] for row in rows],
        "target_block_count": len(rows),
        "completed_block_count": len(results),
        "attempts_expected": len(rows) * REQUIRED_ATTEMPTS,
        "attempts_recorded": sum(result["attempt_count"] for result in results),
        "valid_block_count": successful_blocks,
        "failed_block_count": sum(result["status"] == "error" for result in results),
        "diagnostic_record_count": len(all_attempts),
        "raw_response_archive_record_count": len(raw_records),
        "raw_response_storage": "Explicitly enabled; per-attempt raw model responses are stored in the ACL-restricted archive." if (output_dir / "raw_responses").exists() else "disabled",
        "diagnostic_persistence_failures": persistence_failures,
        "done_reason_counts": reasons,
        "error_category_counts": errors,
        "experiment_length_valid_response_count": length_valid,
        "experiment_length_response_count": reasons.get("length", 0),
        "prior_512_context_length_valid_success_count": _prior_512_length_valid_count(prior_comparison_path),
        "baseline_512_request_duration_seconds": round(sum(float(a.get("request_duration_seconds") or 0) for r in results for a in r["baseline_512_attempts"]), 3),
        "experiment_1024_request_duration_seconds": round(sum(float(a.get("request_duration_seconds") or 0) for r in results for a in r["attempts"]), 3),
        "baseline_512_generation_duration_seconds": round(sum(float(a.get("generation_duration_seconds") or 0) for r in results for a in r["baseline_512_attempts"]), 3),
        "experiment_1024_generation_duration_seconds": round(sum(float(a.get("generation_duration_seconds") or 0) for r in results for a in r["attempts"]), 3),
        "ground_truth_sent_to_prompt": False,
        "default_num_predict_unchanged": True,
        "prompt_schema_validator_evidence_method_changed": False,
        "overwrite_protection": "Existing experiment output path rejected before run.",
    }
    summary["request_duration_delta_seconds"] = round(summary["experiment_1024_request_duration_seconds"] - summary["baseline_512_request_duration_seconds"], 3)
    summary["generation_duration_delta_seconds"] = round(summary["experiment_1024_generation_duration_seconds"] - summary["baseline_512_generation_duration_seconds"], 3)
    summary["request_duration_delta_percent"] = round(100 * summary["request_duration_delta_seconds"] / summary["baseline_512_request_duration_seconds"], 2) if summary["baseline_512_request_duration_seconds"] else None
    summary["generation_duration_delta_percent"] = round(100 * summary["generation_duration_delta_seconds"] / summary["baseline_512_generation_duration_seconds"], 2) if summary["baseline_512_generation_duration_seconds"] else None
    _write_json_atomic(output_dir / "experiment_summary.json", summary)
    if complete:
        (output_dir / "experiment_report.md").write_text(_render_report(summary, results), encoding="utf-8", newline="\n")
    return summary


def _comparison_rows(results):
    comparison = []
    for result in results:
        new_attempts = result["attempts"]
        comparison.append({
            "block_id": result["block_id"],
            "baseline_num_predict": 512,
            "experiment_num_predict": NUM_PREDICT,
            "baseline_attempts": result["baseline_512_attempts"],
            "experiment_attempts": new_attempts,
            "baseline_valid_attempts": sum(a.get("json_parse_status") == "PASS" for a in result["baseline_512_attempts"]),
            "experiment_valid_attempts": sum(a.get("json_parse_status") == "pass" and a.get("schema_validation_status") == "pass" and a.get("evidence_index_validation_status") == "pass" for a in new_attempts),
            "baseline_successful_block": any(a.get("json_parse_status") == "PASS" for a in result["baseline_512_attempts"]),
            "experiment_successful_block": result["status"] == "success",
        })
    return comparison


@_safe_api_errors
def finalize_existing_outputs(
    output_dir: Path,
    block_id_file: Path,
    *,
    restricted_root: Path | None = None,
) -> dict[str, Any]:
    """Derive the final comparison for a verified, consumed run; make no LLM calls.

    The same provenance gate as ``run_experiment`` is mandatory. The output must
    be the one recorded by the package's CONSUMED record, whose run provenance
    must be complete, bound to the same preparation and input hashes, and carry
    the SHA-256 manifest of the run's output artifacts.

    The run's outputs are immutable source artifacts: they are verified file by
    file against that manifest before anything is derived, only the verified
    bytes are used, and they are never written. Derived outputs are published in
    their own ``.token-limit-finalized-<finalize attempt>`` directory, and the
    finalize provenance record binds them to their own manifest and to the
    source manifest. Finalize can run again; every run gets its own record and
    its own directory, and earlier derived outputs are never reused as input.
    """
    selected_root = _selected_restricted_root(restricted_root)
    _resolve_under_root(selected_root / "Provenance", selected_root, must_exist=True)
    output_dir = _resolve_experiment_output_dir(output_dir, selected_root)
    if output_dir.is_symlink() or not output_dir.is_dir():
        raise FileNotFoundError("Experiment output to finalize is unavailable.")
    block_path = _resolve_under_root(block_id_file, selected_root, must_exist=True)
    attempt_id = uuid.uuid4().hex
    record = _build_provenance_record(attempt_id, {}, status="failed", operation="finalize")
    record_path: Path | None = None
    staging: Path | None = None
    staging_claimed = False
    staging_identity: tuple[int, int] | None = None
    published: Path | None = None
    published_identity: tuple[int, int] | None = None
    committed = False
    operation_lock = ExitStack()
    try:
        operation_lock.enter_context(_operation_lock(selected_root))
        with _verified_preparation(block_path, selected_root, mode="finalize") as verified:
            consumption = verified.consumption
            if os.path.normcase(consumption["output_name"]) != os.path.normcase(output_dir.name):
                raise _OutputProvenanceMismatch("Output is not the one recorded for this preparation.")
            record.update({
                "input_sha256": dict(verified.input_hashes),
                "preparation_id": verified.preparation_id,
                "preparation_manifest_sha256": verified.manifest_sha256,
                "source_attempt_id": consumption["attempt_id"],
                "status": "running",
            })
            record_path = _write_provenance_state(record, restricted_root=selected_root)
            staging = _resolve_experiment_output_dir(
                selected_root / f"{RUN_STAGING_PREFIX}{attempt_id}", selected_root,
            )
            staging.mkdir(parents=False, exist_ok=False)
            staging_claimed = True
            staging_stat = staging.stat()
            staging_identity = (int(staging_stat.st_dev), int(staging_stat.st_ino))
            summary = _finalize_verified(verified, output_dir, staging)
            _reverify_consumed_snapshot(verified)
            source_manifest = verified.source_run["artifacts"]
            derived_name = f"{FINALIZED_OUTPUT_PREFIX}{attempt_id}"
            derived_manifest = _build_artifact_manifest(
                staging, role="derived", directory_name=derived_name,
                extra={
                    "source_attempt_id": consumption["attempt_id"],
                    "source_artifacts_sha256": _artifact_manifest_digest(source_manifest),
                },
            )
            # The sources must still be exactly the verified bytes when the
            # derived output is published.
            _verify_source_artifacts(output_dir, source_manifest)
            published = _resolve_experiment_output_dir(selected_root / derived_name, selected_root)
            if os.path.lexists(published):
                raise FileExistsError("Refusing to overwrite an existing finalized output.")
            os.rename(staging, published)
            staging_claimed = False
            published_stat = published.stat()
            published_identity = (int(published_stat.st_dev), int(published_stat.st_ino))
            _load_verified_artifacts(published, derived_manifest)
            record.update({"status": "complete", "error_category": None, "artifacts": derived_manifest})
            _write_provenance_state(record, restricted_root=selected_root, record_path=record_path)
            committed = True
    except Exception as exc:
        if committed:
            # As in a run: keep the recorded output, report the leftover.
            return dict(summary, cleanup_required="snapshot_workspace")
        cleanup_error: Exception | None = None
        if staging_claimed and staging is not None:
            try:
                _remove_owned_staging(staging, selected_root, staging_identity)
            except Exception as cleanup_exc:
                cleanup_error = cleanup_exc
        if published_identity is not None and published is not None:
            try:
                _remove_owned_published_output(published, selected_root, published_identity)
            except Exception as cleanup_exc:
                cleanup_error = cleanup_exc
        record.update({
            "status": "failed",
            "error_category": _safe_error_category(cleanup_error or exc),
            "artifacts": None,
        })
        try:
            _write_provenance_state(record, restricted_root=selected_root, record_path=record_path)
        except Exception:
            pass
        raise
    finally:
        operation_lock.close()
    return summary


@_safe_api_errors
def verify_finalized_output(
    finalized_dir: Path, *, restricted_root: Path | None = None,
) -> dict[str, Any]:
    """Check a finalized output against the finalize record that published it.

    The directory must be a ``.token-limit-finalized-<attempt>`` child of the
    restricted area, its record must be a complete finalize record, and its
    file set and every SHA-256 must equal that record's manifest. A derived
    file changed after publication fails here. Nothing is written.
    """
    selected_root = _selected_restricted_root(restricted_root)
    provenance = _resolve_under_root(selected_root / "Provenance", selected_root, must_exist=True)
    directory = _resolve_experiment_output_dir(finalized_dir, selected_root)
    attempt_id = directory.name[len(FINALIZED_OUTPUT_PREFIX):]
    if not directory.name.startswith(FINALIZED_OUTPUT_PREFIX) or not HEX32.fullmatch(attempt_id):
        raise ValueError("Finalized output location is invalid.")
    record_path = _resolve_under_root(provenance / _run_record_name(attempt_id), selected_root, must_exist=True)
    if not _is_single_regular_file(record_path):
        raise ValueError("Finalize provenance is not a regular file.")
    record = _read_preparation_json(record_path, PROVENANCE_RECORD_MAX_BYTES)
    if (
        set(record) != PROVENANCE_RECORD_ALLOWED_FIELDS
        or type(record.get("schema_version")) is not int or record["schema_version"] != RUN_RECORD_SCHEMA
        or record.get("attempt_id") != attempt_id
        or record.get("operation") != "finalize"
        or record.get("status") != "complete"
    ):
        raise ValueError("Finalize provenance does not vouch for this output.")
    manifest = _validate_artifact_manifest(
        record.get("artifacts"), role="derived", directory_name=directory.name,
    )
    if manifest["source_attempt_id"] != record.get("source_attempt_id"):
        raise ValueError("Finalize provenance does not vouch for this output.")
    _load_verified_artifacts(directory, manifest)
    source_manifest = _verify_finalize_source_chain(selected_root, provenance, record, manifest)
    return {
        "status": "verified",
        "finalize_attempt_id": attempt_id,
        "source_attempt_id": manifest["source_attempt_id"],
        "file_count": len(manifest["files"]),
        "source_file_count": len(source_manifest["files"]),
    }


def _is_single_regular_file(path: Path) -> bool:
    """A plain file with one link: no symlink, junction, reparse point or hard-link alias."""
    try:
        metadata = path.lstat()
    except OSError:
        return False
    return (
        not _is_reparse_or_link(metadata) and stat.S_ISREG(metadata.st_mode) and metadata.st_nlink == 1
    )


def _verify_finalize_source_chain(
    root: Path, provenance: Path, record: Mapping[str, Any], manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """Re-prove, from the records on disk now, what the finalize record claims.

    A finalize record names its source run and a digest of that run's source
    manifest. This walks the chain again instead of trusting the claim:
    the source run record must still be the complete run record of the same
    preparation and inputs, its manifest digest must equal the one the derived
    manifest carries, the preparation's consumption record must still be
    CONSUMED by that run for that output, and the source output directory must
    still hold exactly the source manifest's bytes.
    """
    source_attempt_id = manifest["source_attempt_id"]
    preparation_id = record.get("preparation_id")
    manifest_sha256 = record.get("preparation_manifest_sha256")
    input_hashes = record.get("input_sha256")
    if (
        not isinstance(preparation_id, str) or not HEX32.fullmatch(preparation_id)
        or not isinstance(manifest_sha256, str) or not HEX64.fullmatch(manifest_sha256)
        or not isinstance(input_hashes, dict) or not input_hashes
    ):
        raise ValueError("Finalize provenance does not vouch for this output.")
    try:
        source_path = _resolve_under_root(
            provenance / _run_record_name(source_attempt_id), root, must_exist=True,
        )
        if not _is_single_regular_file(source_path):
            raise ValueError
        source_record = _read_preparation_json(source_path, PROVENANCE_RECORD_MAX_BYTES)
    except ValueError:
        raise ValueError("Source run provenance for this finalized output is missing or invalid.") from None
    try:
        consumption_path = _resolve_under_root(
            provenance / _consumption_record_name(preparation_id), root, must_exist=True,
        )
        if not _is_single_regular_file(consumption_path):
            raise ValueError
        consumption = _validate_consumption_record(
            _read_preparation_json(consumption_path, PROVENANCE_RECORD_MAX_BYTES),
            preparation_id=preparation_id, manifest_sha256=manifest_sha256, expected_status="CONSUMED",
        )
    except ValueError:
        raise ValueError("Preparation consumption does not vouch for the source run.") from None
    if consumption["attempt_id"] != source_attempt_id:
        raise ValueError("Preparation consumption does not vouch for the source run.")
    try:
        source_record = _validate_source_run_record(
            source_record, consumption=consumption, preparation_id=preparation_id,
            manifest_sha256=manifest_sha256, input_hashes=input_hashes,
        )
    except ValueError:
        raise ValueError("Source run provenance does not match the finalize record.") from None
    source_manifest = source_record["artifacts"]
    if _artifact_manifest_digest(source_manifest) != manifest["source_artifacts_sha256"]:
        raise ValueError("Source artifact manifest digest does not match the finalized output.")
    try:
        source_dir = _resolve_experiment_output_dir(root / source_manifest["directory"], root)
        _load_verified_artifacts(source_dir, source_manifest)
    except ValueError:
        raise ValueError("Source artifacts no longer match their recorded manifest.") from None
    return source_manifest


def _verify_source_artifacts(source_dir: Path, manifest: Mapping[str, Any]) -> dict[str, bytes]:
    try:
        return _load_verified_artifacts(source_dir, manifest)
    except ValueError as exc:
        raise _SourceArtifactMismatch(str(exc)) from None


def _parse_artifact_json(data: bytes) -> Any:
    try:
        return json.loads(data.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError, ValueError):
        raise ValueError(ARTIFACT_READ_FAILURE) from None


def _finalize_verified(
    verified: _VerifiedPreparation, source_dir: Path, staging_dir: Path | None = None,
) -> dict[str, Any]:
    """Derive outputs into ``staging_dir`` from verified source bytes only."""
    verified = _require_verified(verified, "finalize")
    if staging_dir is None:
        raise ValueError("Finalize requires its own staging directory.")
    rows = verified.copy_rows()
    source_manifest = verified.source_run["artifacts"]
    try:
        _validate_artifact_manifest(
            source_manifest, role="source", directory_name=source_dir.name,
            max_raw_files=len(rows) * REQUIRED_ATTEMPTS,
        )
    except ValueError as exc:
        raise _SourceArtifactMismatch(str(exc)) from None
    source = _verify_source_artifacts(source_dir, source_manifest)
    baseline = copy.deepcopy(dict(verified.baseline))
    prior_comparison_path = verified.snapshot_paths["prior_success_failure_comparison"]
    results = _parse_artifact_json(source["experiment_results.json"])
    summary = _parse_artifact_json(source["experiment_summary.json"])
    if (
        not isinstance(results, list)
        or not isinstance(summary, dict)
        or len(results) != len(rows)
        or any(not isinstance(result, dict) or not isinstance(result.get("attempts"), list) for result in results)
        or [result.get("block_id") for result in results] != [row["block_id"] for row in rows]
        or summary.get("target_block_ids") != [row["block_id"] for row in rows]
    ):
        raise ValueError("Existing token-limit result file is incomplete or malformed.")
    raw_records = [
        _parse_artifact_json(data) for name, data in sorted(source.items())
        if name.startswith(f"{RAW_ARTIFACT_DIR}/")
    ]
    if any(not isinstance(record, dict) for record in raw_records):
        raise ValueError("Raw-response archive entry is malformed.")
    for result in results:
        result["baseline_512_attempts"] = baseline[result["block_id"]]
    summary.update({
        "baseline_512_request_duration_seconds": round(sum(float(a.get("request_duration_seconds") or 0) for r in results for a in r["baseline_512_attempts"]), 3),
        "experiment_1024_request_duration_seconds": round(sum(float(a.get("request_duration_seconds") or 0) for r in results for a in r["attempts"]), 3),
        "baseline_512_generation_duration_seconds": round(sum(float(a.get("generation_duration_seconds") or 0) for r in results for a in r["baseline_512_attempts"]), 3),
        "experiment_1024_generation_duration_seconds": round(sum(float(a.get("generation_duration_seconds") or 0) for r in results for a in r["attempts"]), 3),
    })
    summary["experiment_length_valid_response_count"] = sum(d.get("done_reason") == "length" and d.get("status") == "success" for d in raw_records)
    summary["experiment_length_response_count"] = sum(d.get("done_reason") == "length" for d in raw_records)
    summary["prior_512_context_length_valid_success_count"] = _prior_512_length_valid_count(prior_comparison_path)
    summary["request_duration_delta_seconds"] = round(summary["experiment_1024_request_duration_seconds"] - summary["baseline_512_request_duration_seconds"], 3)
    summary["generation_duration_delta_seconds"] = round(summary["experiment_1024_generation_duration_seconds"] - summary["baseline_512_generation_duration_seconds"], 3)
    summary["request_duration_delta_percent"] = round(100 * summary["request_duration_delta_seconds"] / summary["baseline_512_request_duration_seconds"], 2) if summary["baseline_512_request_duration_seconds"] else None
    summary["generation_duration_delta_percent"] = round(100 * summary["generation_duration_delta_seconds"] / summary["baseline_512_generation_duration_seconds"], 2) if summary["baseline_512_generation_duration_seconds"] else None
    _write_json_atomic(staging_dir / "experiment_results.json", results)
    result_fields = ["block_id", "model_prediction", "anomaly_score", "ground_truth_label", "attempt_count", "valid_explanation_count", "status", "explanations", "attempts"]
    _write_csv(staging_dir / "experiment_results.csv", _csv_rows(results), result_fields)
    comparison = _comparison_rows(results)
    _write_csv(staging_dir / "comparison_512_vs_1024.csv", _csv_rows(comparison), list(comparison[0].keys()))
    _write_json_atomic(staging_dir / "experiment_summary.json", summary)
    (staging_dir / "experiment_report.md").write_text(_render_report(summary, results), encoding="utf-8", newline="\n")
    return summary


def _prior_512_length_valid_count(path: Path | None = None) -> int:
    path = _restricted_source_paths()["prior_success_failure_comparison"] if path is None else path
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            return sum(
                row.get("group") == "retry_success"
                and row.get("done_reason") == "length"
                and row.get("json_parse_status") == "PASS"
                for row in csv.DictReader(stream)
            )
    except OSError:
        raise OSError("Restricted comparison input could not be read.") from None


def _render_report(summary, results):
    lines = [
        "# Kontrollü num_predict Karşılaştırması", "",
        f"- Koşul: `{summary['num_predict_baseline']}` → `{summary['num_predict_experiment']}`; diğer ayarlar aynı.",
        f"- Model: {summary['model']}; temperature: {summary['temperature']}; num_ctx: {summary['num_ctx']}.",
        f"- Block: {summary['target_block_count']}; Ollama isteği: {summary['attempts_recorded']}/{summary['attempts_expected']}.",
        f"- Geçerli block açıklaması: {summary['valid_block_count']}/{summary['completed_block_count']}.",
        f"- Süre: {summary['elapsed_seconds']} saniye.",
        f"- Ollama istemci süresi toplamı (512 → 1024): {summary.get('baseline_512_request_duration_seconds', 0)} → {summary.get('experiment_1024_request_duration_seconds', 0)} sn.",
        f"- Model üretim süresi toplamı (512 → 1024): {summary.get('baseline_512_generation_duration_seconds', 0)} → {summary.get('experiment_1024_generation_duration_seconds', 0)} sn.",
        f"- Süre farkı (istemci / üretim): {summary.get('request_duration_delta_seconds', 0)} sn ({summary.get('request_duration_delta_percent', 0)}%) / {summary.get('generation_duration_delta_seconds', 0)} sn ({summary.get('generation_duration_delta_percent', 0)}%). Negatif değer daha kısa süredir.",
        f"- `done_reason=length` yanıtları: 1024 koşulunda {summary.get('experiment_length_response_count', 0)}; bunlardan valid JSON/schema/evidence geçen {summary.get('experiment_length_valid_response_count', 0)}. Önceki 512 batchindeki yedi başarılı karşılaştırma yanıtında length ile bitmesine rağmen valid olan {summary.get('prior_512_context_length_valid_success_count', 0)} yanıt vardı.",
        f"- done_reason dağılımı: `{json.dumps(summary['done_reason_counts'], ensure_ascii=False, sort_keys=True)}`.",
        f"- Hata kategorileri: `{json.dumps(summary['error_category_counts'], ensure_ascii=False, sort_keys=True)}`.", "",
        "## Block bazında sonuç", "", "| Block | 512 valid deneme | 1024 valid deneme | 1024 done_reason | 1024 eval_count | JSON/schema/evidence sonucu |", "|---|---:|---:|---|---|---|",
    ]
    for result in results:
        baseline_valid = sum(a.get("json_parse_status") == "PASS" for a in result["baseline_512_attempts"])
        current_valid = sum(a.get("json_parse_status") == "pass" and a.get("schema_validation_status") == "pass" and a.get("evidence_index_validation_status") == "pass" for a in result["attempts"])
        reasons = ", ".join(str(a.get("done_reason")) for a in result["attempts"])
        eval_counts = ", ".join(str(a.get("eval_count")) for a in result["attempts"])
        validation = "; ".join(f"{a.get('json_parse_status')}/{a.get('schema_validation_status')}/{a.get('evidence_index_validation_status')}" for a in result["attempts"])
        lines.append(f"| {result['block_id']} | {baseline_valid}/2 | {current_valid}/2 | {reasons} | {eval_counts} | {validation} |")
    lines += [
        "", "## Karşılaştırma yorumu", "",
        "Başarı, en az bir denemenin JSON parse, schema ve evidence-index doğrulamalarının tümünü geçmesidir. `done_reason=length` ile geçerli JSON üretilen denemeler ayrı olarak CSV/JSON artifact’lerinde görünür. Ham yanıt arşivi yalnızca `--store-raw-responses` ile etkinleştirilir ve ACL-kısıtlı `raw_responses/` klasöründe tutulur; arşiv hassas içerik barındırabilir.",
        "", f"Kalıcı `num_predict` değişikliği için karar yalnızca bu {summary['target_block_count']} block ve toplam {summary['attempts_expected']} istek gözlemine dayanmalıdır; sonuç genellenebilirlik kanıtı değildir.", "",
    ]
    return "\n".join(lines)


@dataclass(frozen=True)
class _PipelineOutcome:
    exit_code: int
    summary: dict[str, Any] | None = None
    category: str | None = None
    message: str | None = None


def _run_pipeline(
    block_id_file: Path,
    output_candidate: Path,
    restricted_root: Path,
    *,
    store_raw_responses: bool,
) -> _PipelineOutcome:
    """Gate, claim, execute, validate, publish, and record one experiment run."""
    attempt_id = uuid.uuid4().hex
    provenance_record = _build_provenance_record(attempt_id, {}, status="failed")
    provenance_path: Path | None = None
    staging_output: Path | None = None
    staging_output_claimed = False
    staging_identity: tuple[int, int] | None = None
    published_output = False
    published_identity: tuple[int, int] | None = None
    output_path: Path | None = None
    consumption_path: Path | None = None
    consumption_record: dict[str, Any] | None = None
    # Set once the output, its complete record and CONSUMED are all on disk.
    # Nothing that fails after that point may undo them.
    committed = False
    summary: dict[str, Any] | None = None
    provenance_dir = restricted_root / "Provenance"
    operation_lock = ExitStack()

    def mark_failed_consumption() -> None:
        # Best effort: a claim that cannot be marked FAILED stays CLAIMED, which
        # still blocks replay. Either way a new Prepare is required.
        if consumption_path is not None and consumption_record is not None and consumption_record["status"] == "CLAIMED":
            try:
                _set_consumption_status(consumption_path, consumption_record, "FAILED")
            except Exception:
                pass

    try:
        _resolve_under_root(provenance_dir, restricted_root, must_exist=True)
        output_path = _resolve_experiment_output_dir(output_candidate, restricted_root)
        if output_path.name.startswith(".token-limit-"):
            raise ValueError("Experiment output name is reserved.")
        if output_path.exists():
            raise FileExistsError("Refusing to overwrite existing restricted output.")
        block_id_path = _resolve_under_root(block_id_file, restricted_root, must_exist=True)
        # Held until cleanup below has finished, so recovery can never mistake
        # this run's snapshot, staging directory or claim for an abandoned one.
        operation_lock.enter_context(_operation_lock(restricted_root))
        with _verified_preparation(block_id_path, restricted_root, mode="run") as verified:
            provenance_record["input_sha256"] = dict(verified.input_hashes)
            provenance_record["preparation_id"] = verified.preparation_id
            provenance_record["preparation_manifest_sha256"] = verified.manifest_sha256
            consumption_path, consumption_record = _claim_preparation(
                verified, attempt_id, output_path.name,
            )
            provenance_record["status"] = "running"
            provenance_path = _write_provenance_state(
                provenance_record, restricted_root=restricted_root
            )
            staging_output = restricted_root / f"{RUN_STAGING_PREFIX}{attempt_id}"
            staging_output = _resolve_experiment_output_dir(staging_output, restricted_root)
            staging_output.mkdir(parents=False, exist_ok=False)
            staging_output_claimed = True
            staging_stat = staging_output.stat()
            staging_identity = (int(staging_stat.st_dev), int(staging_stat.st_ino))
            summary = _execute_verified(
                verified, staging_output,
                store_raw_responses=store_raw_responses,
                _claimed_output=_OUTPUT_CLAIM,
            )
            complete = _validate_staged_outputs(staging_output, summary)
            _reverify_consumed_snapshot(verified)
            if not complete:
                provenance_record["status"] = "failed"
                provenance_record["error_category"] = "incomplete_or_invalid_results"
                _write_provenance_state(
                    provenance_record,
                    restricted_root=restricted_root,
                    record_path=provenance_path,
                )
                _remove_owned_staging(staging_output, restricted_root, staging_identity)
                staging_output_claimed = False
                mark_failed_consumption()
                return _PipelineOutcome(1, category="incomplete_or_invalid_results")
            # Bind the exact output bytes to this run before they are published.
            source_manifest = _build_artifact_manifest(
                staging_output, role="source", directory_name=output_path.name,
            )
            if output_path.exists():
                raise FileExistsError("Refusing to overwrite existing restricted output.")
            os.rename(staging_output, output_path)
            staging_output_claimed = False
            published_output = True
            output_stat = output_path.stat()
            published_identity = (int(output_stat.st_dev), int(output_stat.st_ino))
            _load_verified_artifacts(output_path, source_manifest)
            provenance_record["status"] = "complete"
            provenance_record["error_category"] = None
            provenance_record["artifacts"] = source_manifest
            _write_provenance_state(
                provenance_record,
                restricted_root=restricted_root,
                record_path=provenance_path,
            )
            try:
                consumption_record = _set_consumption_status(consumption_path, consumption_record, "CONSUMED")
            except Exception:
                raise _ProvenanceUpdateError("Preparation consumption could not be recorded.") from None
            committed = True
    except Exception as exc:
        if committed and summary is not None:
            # Only releasing the locked snapshot can fail here. The published
            # output stays; recovery removes the leftover snapshot directory.
            return _PipelineOutcome(
                0, summary=dict(summary, cleanup_required="snapshot_workspace"),
                message=SNAPSHOT_CLEANUP_WARNING,
            )
        cleanup_error: Exception | None = None
        if staging_output_claimed and staging_output is not None:
            try:
                _remove_owned_staging(staging_output, restricted_root, staging_identity)
                staging_output_claimed = False
            except Exception as cleanup_exc:
                cleanup_error = cleanup_exc
        if published_output and output_path is not None:
            try:
                _remove_owned_published_output(output_path, restricted_root, published_identity)
                published_output = False
            except Exception as cleanup_exc:
                cleanup_error = cleanup_exc
        mark_failed_consumption()
        provenance_record["status"] = "failed"
        provenance_record["artifacts"] = None
        category = _safe_error_category(cleanup_error or exc)
        provenance_record["error_category"] = category
        provenance_update_failed = False
        try:
            provenance_path = _write_provenance_state(
                provenance_record,
                restricted_root=restricted_root,
                record_path=provenance_path,
            )
        except Exception:
            provenance_update_failed = True
        messages = []
        if isinstance(cleanup_error, _StagingCleanupError):
            messages.append("Token-limit cleanup failed: staging_cleanup_failure; staging is invalid and requires review.")
        elif isinstance(cleanup_error, _OutputProvenanceMismatch):
            messages.append("Token-limit output/provenance mismatch: output_provenance_mismatch; manual review is required.")
        if provenance_update_failed:
            messages.append("Token-limit provenance update failed: provenance_update_failure; recorded state requires review.")
        elif isinstance(exc, _OperationBusyError):
            messages.append("Token-limit experiment stopped: operation_in_progress; another run, finalize or recovery is active.")
        elif isinstance(exc, _ProvenanceUpdateError):
            messages.append("Token-limit provenance update failed: provenance_update_failure; output was not accepted as complete.")
        elif isinstance(exc, _PreparationConsumedError):
            messages.append("Token-limit experiment stopped: preparation_already_consumed; run a new Prepare.")
        else:
            messages.append(f"Token-limit experiment stopped: {type(exc).__name__}; details omitted.")
        return _PipelineOutcome(2, category=category, message="\n".join(messages))
    finally:
        operation_lock.close()
    return _PipelineOutcome(0, summary=summary)


@_safe_api_errors
def run_experiment(
    block_id_file: Path,
    output_dir: Path,
    *,
    restricted_root: Path | None = None,
    store_raw_responses: bool = False,
) -> dict[str, Any]:
    """Run the 1024-token experiment for one prepared, unconsumed package.

    Rows, baseline diagnostics and evidence are never accepted from callers:
    they are loaded inside the common provenance gate from the ACL-verified,
    hash-locked snapshot of the READY package. The package is claimed
    exclusively before any model call and is CONSUMED only after the output and
    its provenance are published. Failures raise ``TokenLimitExperimentError``.
    """
    selected_root = _selected_restricted_root(restricted_root)
    outcome = _run_pipeline(
        block_id_file, output_dir, selected_root, store_raw_responses=store_raw_responses,
    )
    if outcome.exit_code != 0 or outcome.summary is None:
        raise TokenLimitExperimentError(outcome.category or "experiment_failure")
    return outcome.summary


RECOVERY_DIRECTORY_KINDS = (
    (SNAPSHOT_DIR_PREFIX, "snapshot_workspace"),
    (RUN_STAGING_PREFIX, "run_staging"),
    (RETIRED_INPUTS_PREFIX, "retired_inputs"),
)


def _is_reparse_or_link(metadata: os.stat_result) -> bool:
    return stat.S_ISLNK(metadata.st_mode) or bool(
        getattr(metadata, "st_file_attributes", 0) & WINDOWS_FILE_ATTRIBUTE_REPARSE_POINT
    )


def _tree_is_plain(directory: Path) -> bool:
    """Return True when nothing under ``directory`` is a link or reparse point."""
    pending = [directory]
    while pending:
        current = pending.pop()
        try:
            with os.scandir(current) as entries:
                for entry in entries:
                    metadata = entry.stat(follow_symlinks=False)
                    if _is_reparse_or_link(metadata):
                        return False
                    if stat.S_ISDIR(metadata.st_mode):
                        pending.append(Path(entry.path))
        except OSError:
            return False
    return True


def _remove_abandoned_tree(directory: Path) -> None:
    def clear_read_only(function, path, _error):
        os.chmod(path, stat.S_IWRITE)
        function(path)

    shutil.rmtree(directory, onexc=clear_read_only)


def _recovery_item(kind: str, name: str, outcome: str) -> dict[str, str]:
    return {"kind": kind, "name": name, "outcome": outcome}


def _recover_abandoned_directories(root: Path, *, apply: bool) -> list[dict[str, str]]:
    items = []
    with os.scandir(root) as entries:
        candidates = sorted(entries, key=lambda entry: entry.name)
    for entry in candidates:
        legacy = next((kind for prefix, kind in LEGACY_DIR_PREFIXES if entry.name.startswith(prefix)), None)
        if legacy is not None:
            # Written by an earlier runner that may not have held the operation
            # lock: the lock cannot prove that its owner has ended, so it is never
            # removed here.
            items.append(_recovery_item(legacy, entry.name, "manual_review_required"))
            continue
        kind = next((kind for prefix, kind in RECOVERY_DIRECTORY_KINDS if entry.name.startswith(prefix)), None)
        if kind is None:
            continue
        try:
            metadata = entry.stat(follow_symlinks=False)
        except OSError:
            items.append(_recovery_item(kind, entry.name, "manual_review_required"))
            continue
        path = Path(entry.path)
        if _is_reparse_or_link(metadata) or not stat.S_ISDIR(metadata.st_mode) or not _tree_is_plain(path):
            # Never traverse or delete through a link: a manual review decides.
            items.append(_recovery_item(kind, entry.name, "manual_review_required"))
            continue
        if not apply:
            items.append(_recovery_item(kind, entry.name, "would_remove"))
            continue
        try:
            _remove_abandoned_tree(path)
        except OSError:
            _write_invalid_marker(path, "INVALID_STAGING")
            items.append(_recovery_item(kind, entry.name, "cleanup_failed"))
            continue
        items.append(_recovery_item(kind, entry.name, "removed"))
    return items


def _recover_claimed_preparations(root: Path, provenance: Path, *, apply: bool) -> list[dict[str, str]]:
    items = []
    for path in sorted(provenance.glob(f"{CONSUMPTION_RECORD_PREFIX}*.json")):
        preparation_id = path.name[len(CONSUMPTION_RECORD_PREFIX):-len(".json")]
        try:
            if _is_reparse_or_link(path.lstat()) or not HEX32.fullmatch(preparation_id):
                raise ValueError
            raw = _read_preparation_json(path, PROVENANCE_RECORD_MAX_BYTES)
            if raw.get("schema_version") == LEGACY_RECORD_SCHEMA and type(raw.get("schema_version")) is int:
                # A claim from an earlier runner (possibly without the lock) may still be
                # live; it already blocks replay, so it is only reported.
                if raw.get("status") == "CLAIMED":
                    items.append(_recovery_item("legacy_consumption_record", path.name, "manual_review_required"))
                continue
            manifest_hash = raw.get("manifest_sha256")
            if not isinstance(manifest_hash, str) or not HEX64.fullmatch(manifest_hash):
                raise ValueError
            record = _validate_consumption_record(
                raw, preparation_id=preparation_id, manifest_sha256=manifest_hash,
            )
        except (OSError, ValueError):
            items.append(_recovery_item("consumption_record", path.name, "manual_review_required"))
            continue
        if record["status"] != "CLAIMED":
            continue
        if not apply:
            items.append(_recovery_item("consumption_record", path.name, "would_mark_failed"))
        else:
            # CLAIMED only ever moves to FAILED here: the package stays spent
            # and a new Prepare is required to run again.
            try:
                _set_consumption_status(path, record, "FAILED")
            except Exception:
                items.append(_recovery_item("consumption_record", path.name, "update_failed"))
            else:
                items.append(_recovery_item("consumption_record", path.name, "marked_failed"))
        output = root / record["output_name"]
        if os.path.lexists(output):
            # A crash between publish and CONSUMED leaves an unverified output.
            # It can never be finalized (the claim is not CONSUMED); it is
            # marked and kept for review rather than deleted.
            if apply:
                try:
                    plain = not _is_reparse_or_link(output.lstat()) and output.is_dir()
                except OSError:
                    plain = False
                if plain:
                    _write_invalid_marker(output, "INVALID_OUTPUT")
            items.append(_recovery_item("unverified_output", record["output_name"], "manual_review_required"))
    return items


def _recover_running_provenance(root: Path, provenance: Path, *, apply: bool) -> list[dict[str, str]]:
    items = []
    for path in sorted(provenance.glob(f"{RUN_RECORD_PREFIX}*.json")):
        attempt_id = path.name[len(RUN_RECORD_PREFIX):-len(".json")]
        try:
            if _is_reparse_or_link(path.lstat()) or not HEX32.fullmatch(attempt_id):
                raise ValueError
            record = _read_preparation_json(path, PROVENANCE_RECORD_MAX_BYTES)
        except (OSError, ValueError):
            items.append(_recovery_item("operation_record", path.name, "manual_review_required"))
            continue
        if record.get("status") != "running":
            continue
        if record.get("schema_version") != RUN_RECORD_SCHEMA or type(record.get("schema_version")) is not int:
            # A running record from an earlier runner (possibly without the lock) is
            # never rewritten: its process may still be alive.
            items.append(_recovery_item("legacy_operation_record", path.name, "manual_review_required"))
            continue
        if record.get("attempt_id") != attempt_id:
            items.append(_recovery_item("operation_record", path.name, "manual_review_required"))
            continue
        if not apply:
            items.append(_recovery_item("operation_record", path.name, "would_mark_failed"))
            continue
        try:
            _write_provenance_record(
                dict(record, status="failed", error_category="interrupted_operation"),
                restricted_root=root, record_path=path,
            )
        except Exception:
            items.append(_recovery_item("operation_record", path.name, "update_failed"))
        else:
            items.append(_recovery_item("operation_record", path.name, "marked_failed"))
    return items


def _recover_finalized_outputs(root: Path, provenance: Path, *, apply: bool) -> list[dict[str, str]]:
    """Report finalized outputs that no complete finalize record vouches for.

    A finalize interrupted between publishing its directory and recording it
    as complete leaves output that nothing binds. It is never trusted or
    deleted automatically: it is marked INVALID_OUTPUT and left for review.
    """
    items = []
    with os.scandir(root) as entries:
        candidates = sorted(
            (entry for entry in entries if entry.name.startswith(FINALIZED_OUTPUT_PREFIX)),
            key=lambda entry: entry.name,
        )
    for entry in candidates:
        attempt_id = entry.name[len(FINALIZED_OUTPUT_PREFIX):]
        trusted = False
        try:
            record_path = provenance / _run_record_name(attempt_id)
            if not _is_reparse_or_link(record_path.lstat()):
                record = _read_preparation_json(record_path, PROVENANCE_RECORD_MAX_BYTES)
                _validate_artifact_manifest(record.get("artifacts"), role="derived", directory_name=entry.name)
                trusted = (
                    type(record.get("schema_version")) is int and record["schema_version"] == RUN_RECORD_SCHEMA
                    and record.get("attempt_id") == attempt_id
                    and record.get("operation") == "finalize"
                    and record.get("status") == "complete"
                )
        except (OSError, ValueError):
            trusted = False
        if trusted:
            continue
        if apply:
            try:
                plain = not _is_reparse_or_link(entry.stat(follow_symlinks=False)) and entry.is_dir(follow_symlinks=False)
            except OSError:
                plain = False
            if plain:
                _write_invalid_marker(Path(entry.path), "INVALID_OUTPUT")
        items.append(_recovery_item("unverified_finalize_output", entry.name, "manual_review_required"))
    return items


RECOVERY_FAILURE_OUTCOMES = frozenset({"manual_review_required", "cleanup_failed", "update_failed"})


def _recover_interrupted(restricted_root: Path | None, *, apply: bool) -> dict[str, Any]:
    """Find and, when ``apply`` is set, retire work left by an ended process.

    Nothing is examined or changed unless the restricted-root operation lock
    can be taken, which proves that no run, finalize or recovery is alive.
    Order matters for a recovery that is itself interrupted: claims are
    retired before any directory is removed, and every step is idempotent.
    """
    selected_root = _selected_restricted_root(restricted_root)
    root = _resolve_under_root(selected_root, selected_root.parent, must_exist=True)
    provenance = _resolve_under_root(root / "Provenance", root, must_exist=True)
    try:
        lock = _operation_lock(root)
        lock.__enter__()
    except _OperationBusyError:
        return {"status": "active_operation", "applied": False, "items": []}
    try:
        items = (
            _recover_claimed_preparations(root, provenance, apply=apply)
            + _recover_running_provenance(root, provenance, apply=apply)
            + _recover_finalized_outputs(root, provenance, apply=apply)
            + _recover_abandoned_directories(root, apply=apply)
        )
        needs_review = any(item["outcome"] in RECOVERY_FAILURE_OUTCOMES for item in items)
        if not items:
            status = "clean"
        elif needs_review:
            status = "requires_manual_review"
        else:
            status = "recovered" if apply else "recovery_available"
        report = {"status": status, "applied": apply, "items": items}
        if apply and items:
            recovery_id = uuid.uuid4().hex
            record = {
                "schema_version": 1,
                "recovery_id": recovery_id,
                "generated_at_utc": _utc_now(),
                "status": status,
                "items": items,
            }
            record_path = _resolve_under_root(
                provenance / f"{RECOVERY_RECORD_PREFIX}{recovery_id}.json", root, must_exist=False,
            )
            try:
                _write_json_atomic(record_path, record)
            except OSError:
                report["status"] = "requires_manual_review"
                report["record_write_failed"] = True
            else:
                report["recovery_record"] = record_path.name
        return report
    finally:
        lock.__exit__(None, None, None)


@_safe_api_errors
def inspect_interrupted_operations(restricted_root: Path | None = None) -> dict[str, Any]:
    """Report abandoned claims, running records and work directories; change nothing."""
    return _recover_interrupted(restricted_root, apply=False)


@_safe_api_errors
def recover_interrupted_operations(restricted_root: Path | None = None) -> dict[str, Any]:
    """Retire work left by a process that ended inside a run or finalize.

    CLAIMED packages become FAILED (never READY), running records become
    failed with ``interrupted_operation``, and plain snapshot and staging
    directories are removed. Anything that is not provably safe to change is
    reported as ``manual_review_required`` and left untouched.
    """
    return _recover_interrupted(restricted_root, apply=True)



def _verify_ready_record(provenance: Path, preparation_id: str, manifest_sha256: str) -> None:
    """The package's READY record must exist and name exactly this manifest."""
    path = provenance / f"{PREPARATION_RECORD_PREFIX}{preparation_id}{PREPARATION_RECORD_SUFFIX}"
    if not os.path.lexists(path) or _is_reparse_or_link(path.lstat()):
        raise ValueError("Preparation provenance is absent, invalid, or mismatched.")
    record = _read_preparation_json(path, PROVENANCE_RECORD_MAX_BYTES)
    if (
        set(record) != PREPARATION_RECORD_FIELDS
        or record.get("preparation_id") != preparation_id
        or type(record.get("schema_version")) is not int or record.get("schema_version") != 1
        or record.get("status") != "READY"
        or record.get("manifest_sha256") != manifest_sha256
        or not _validate_utc_timestamp(record.get("generated_at_utc"))
    ):
        raise ValueError("Preparation provenance is absent, invalid, or mismatched.")


def _package_consumption_state(provenance: Path, preparation_id: str, manifest_sha256: str) -> str | None:
    """Return CLAIMED, CONSUMED, FAILED or LEGACY_CLAIMED; None if never claimed.

    The record must name the same manifest as the package in Inputs; any
    mismatch, malformed record or link raises ValueError.
    """
    path = provenance / _consumption_record_name(preparation_id)
    if not os.path.lexists(path):
        return None
    if _is_reparse_or_link(path.lstat()):
        raise ValueError("Preparation consumption record is not a regular file.")
    raw = _read_preparation_json(path, PROVENANCE_RECORD_MAX_BYTES)
    if raw.get("schema_version") == LEGACY_RECORD_SCHEMA and type(raw.get("schema_version")) is int:
        status = raw.get("status")
        if (
            set(raw) != CONSUMPTION_RECORD_FIELDS or status not in CONSUMPTION_STATUSES
            or raw.get("preparation_id") != preparation_id
            or raw.get("manifest_sha256") != manifest_sha256
        ):
            raise ValueError("Preparation consumption record is invalid.")
        return "LEGACY_CLAIMED" if status == "CLAIMED" else status
    record = _validate_consumption_record(
        raw, preparation_id=preparation_id, manifest_sha256=manifest_sha256,
    )
    return record["status"]


def _retire_inputs_locked(root: Path, provenance: Path, *, include_unused: bool) -> dict[str, Any]:
    inputs = root / "Inputs"
    try:
        metadata = inputs.lstat()
    except FileNotFoundError:
        return {"status": "no_inputs"}
    except OSError:
        return {"status": "requires_manual_review", "reason": "inputs_unreadable"}
    if _is_reparse_or_link(metadata) or not stat.S_ISDIR(metadata.st_mode) or not _tree_is_plain(inputs):
        return {"status": "requires_manual_review", "reason": "inputs_not_plain_directory"}
    try:
        manifest_path = inputs / PREPARATION_MANIFEST_NAME
        preparation_id = _read_preparation_json(manifest_path).get("preparation_id")
        if not isinstance(preparation_id, str) or not HEX32.fullmatch(preparation_id):
            raise ValueError
        manifest_hash = _sha256_file(manifest_path)
    except (OSError, ValueError):
        return {"status": "requires_manual_review", "reason": "inputs_unidentified"}
    result: dict[str, Any] = {"preparation_id": preparation_id}
    # Provenance must describe exactly this package before anything is removed.
    try:
        _verify_ready_record(provenance, preparation_id, manifest_hash)
    except (OSError, ValueError):
        return {**result, "status": "requires_manual_review", "reason": "preparation_record_mismatch"}
    try:
        state = _package_consumption_state(provenance, preparation_id, manifest_hash)
    except (OSError, ValueError):
        return {**result, "status": "requires_manual_review", "reason": "consumption_record_invalid"}
    if state == "CLAIMED":
        return {**result, "status": "refused", "reason": "package_claimed_run_recovery_first"}
    if state == "LEGACY_CLAIMED":
        return {**result, "status": "requires_manual_review", "reason": "legacy_claim"}
    if state is None:
        if not include_unused:
            return {**result, "status": "refused", "reason": "package_unused"}
        # Spend the unused package before removing it, so it can never run,
        # even if its Inputs were restored from a backup.
        now = _utc_now()
        try:
            _write_json_exclusive(
                provenance / _consumption_record_name(preparation_id),
                _validate_consumption_record(
                    {
                        "schema_version": LOCKED_RECORD_SCHEMA, "preparation_id": preparation_id,
                        "manifest_sha256": manifest_hash, "attempt_id": uuid.uuid4().hex,
                        "output_name": "retired-unused-inputs", "status": "FAILED",
                        "claimed_at_utc": now, "updated_at_utc": now,
                    },
                    preparation_id=preparation_id, manifest_sha256=manifest_hash,
                ),
            )
        except FileExistsError:
            return {**result, "status": "refused", "reason": "package_state_changed"}
        except (OSError, ValueError):
            return {**result, "status": "requires_manual_review", "reason": "unused_package_not_spent"}
        state = "UNUSED_SPENT"
    result["package_state"] = state
    retired = root / f"{RETIRED_INPUTS_PREFIX}{preparation_id}"
    if os.path.lexists(retired):
        return {**result, "status": "requires_manual_review", "reason": "retired_name_in_use"}
    try:
        os.rename(inputs, retired)
    except OSError:
        return {**result, "status": "requires_manual_review", "reason": "inputs_rename_failed"}
    try:
        _remove_abandoned_tree(retired)
        removed = True
    except OSError:
        _write_invalid_marker(retired, "INVALID_STAGING")
        removed = False
    result.update(
        status="retired" if removed else "requires_manual_review",
        inputs_removed=removed,
        retired_directory=None if removed else retired.name,
    )
    record = {
        "record_type": RETIREMENT_RECORD_TYPE,
        "schema_version": LOCKED_RECORD_SCHEMA,
        "preparation_id": preparation_id,
        "manifest_sha256": manifest_hash,
        "package_state": state,
        "generated_at_utc": _utc_now(),
        "inputs_removed": removed,
    }
    try:
        _write_json_exclusive(
            provenance / f"{RETIREMENT_RECORD_PREFIX}{preparation_id}-{uuid.uuid4().hex}.json", record,
        )
    except OSError:
        result.update(status="requires_manual_review", record_write_failed=True)
    return result


@_safe_api_errors
def retire_inputs(restricted_root: Path | None = None, *, include_unused: bool = False) -> dict[str, Any]:
    """Remove a finished package's Inputs so that a new Prepare can publish.

    Runs only while holding both the operation lock (no run, finalize or
    recovery is active) and the preparer's lock (no Prepare is active). The
    package must be CONSUMED or FAILED. A CLAIMED package is refused until
    ``--recover-interrupted`` has retired the claim, and a claim from a runner
    that may not have held the operation lock is left for manual review. An unused READY
    package is removed only with ``include_unused``, and it is first recorded
    as FAILED so that it can never run. Nothing under Provenance or any
    published output is removed.
    """
    selected_root = _selected_restricted_root(restricted_root)
    root = _resolve_under_root(selected_root, selected_root.parent, must_exist=True)
    provenance = _resolve_under_root(root / "Provenance", root, must_exist=True)
    locks = ExitStack()
    try:
        try:
            locks.enter_context(_operation_lock(root))
            locks.enter_context(_operation_lock(root, PREPARATION_LOCK_NAME))
        except _OperationBusyError:
            return {"status": "active_operation"}
        return _retire_inputs_locked(root, provenance, include_unused=include_unused)
    finally:
        locks.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--evaluation-root",
        type=Path,
        default=None,
        help="Evaluation root; relative paths are resolved from the current working directory.",
    )
    parser.add_argument(
        "--block-id-file",
        type=Path,
        default=None,
        help="UTF-8 file with one block ID per line; relative paths use the current working directory and must resolve inside the selected Restricted area. Required for a run.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Experiment output directory; relative paths use the current working directory and must resolve inside Restricted.",
    )
    parser.add_argument("--store-raw-responses", action="store_true", help="Persist raw model replies in the ACL-restricted archive.")
    recovery = parser.add_mutually_exclusive_group()
    recovery.add_argument(
        "--inspect-interrupted", action="store_true",
        help="Report work left by an ended run or finalize; change nothing.",
    )
    recovery.add_argument(
        "--recover-interrupted", action="store_true",
        help="Retire work left by an ended run or finalize. Refused while any operation is active.",
    )
    recovery.add_argument(
        "--retire-inputs", action="store_true",
        help="Remove a CONSUMED or FAILED package's Inputs so a new Prepare can run.",
    )
    parser.add_argument(
        "--include-unused", action="store_true",
        help="With --retire-inputs: also retire a never-used READY package (it is recorded as FAILED first).",
    )
    args = parser.parse_args(argv)
    recovery_mode = args.inspect_interrupted or args.recover_interrupted or args.retire_inputs
    if recovery_mode and (args.block_id_file is not None or args.output is not None or args.store_raw_responses):
        parser.error("recovery options cannot be combined with run options")
    if args.include_unused and not args.retire_inputs:
        parser.error("--include-unused requires --retire-inputs")
    if not recovery_mode and args.block_id_file is None:
        parser.error("--block-id-file is required for a run")
    try:
        evaluation_root = _resolve_evaluation_root(args.evaluation_root)
    except Exception as exc:
        print(
            f"Token-limit experiment stopped: {type(exc).__name__}; details omitted.",
            file=sys.stderr,
        )
        return 2

    if args.retire_inputs:
        try:
            report = retire_inputs(evaluation_root / "Restricted", include_unused=args.include_unused)
        except Exception as exc:
            print(f"Token-limit Inputs retirement stopped: {type(exc).__name__}; details omitted.", file=sys.stderr)
            return 2
        print(json.dumps(report, indent=2))
        if report["status"] == "active_operation":
            print("Token-limit Inputs retirement refused: operation_in_progress; nothing was changed.", file=sys.stderr)
            return 3
        if report["status"] not in {"retired", "no_inputs"}:
            print(f"Token-limit Inputs retirement not completed: {report.get('reason', report['status'])}.", file=sys.stderr)
            return 4
        return 0

    if recovery_mode:
        operation = recover_interrupted_operations if args.recover_interrupted else inspect_interrupted_operations
        try:
            report = operation(evaluation_root / "Restricted")
        except Exception as exc:
            print(f"Token-limit recovery stopped: {type(exc).__name__}; details omitted.", file=sys.stderr)
            return 2
        print(json.dumps(report, indent=2))
        if report["status"] == "active_operation":
            print("Token-limit recovery refused: operation_in_progress; nothing was changed.", file=sys.stderr)
            return 3
        if report["status"] == "requires_manual_review":
            print("Token-limit recovery incomplete: manual review is required.", file=sys.stderr)
            return 4
        return 0

    restricted_root = evaluation_root / "Restricted"
    output_candidate = (
        restricted_root / "TokenLimitExperiment"
        if args.output is None
        else args.output
    )
    outcome = _run_pipeline(
        args.block_id_file, output_candidate, restricted_root,
        store_raw_responses=args.store_raw_responses,
    )
    if outcome.message:
        print(outcome.message, file=sys.stderr)
    if outcome.exit_code == 0 and outcome.summary is not None:
        safe_summary = {key: value for key, value in outcome.summary.items() if key != "target_block_ids"}
        print(json.dumps(safe_summary, ensure_ascii=False, indent=2))
    return outcome.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
