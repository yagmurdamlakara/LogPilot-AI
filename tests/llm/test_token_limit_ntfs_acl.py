"""Real Windows NTFS ACL tests for the token-limit preparer and runner.

Nothing here replaces the ACL probe. Restricted trees are built with the
preparer's own PowerShell helpers (dot-sourced from its AST), and the runner's
real ``_verify_windows_prepared_acl`` probe must accept or reject them. All
content is synthetic; no Ollama call is made.
"""

import base64
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from scripts import run_token_limit_experiment as experiment
from tests.llm.test_token_limit_experiment import (
    FakeAnalyzer,
    _baseline,
    _rejection_reason,
    _row,
    _write_test_preparation_package,
)

pytestmark = pytest.mark.skipif(os.name != "nt", reason="Real NTFS ACL behavior is Windows-only.")

REPO_ROOT = Path(__file__).resolve().parents[2]
PREPARER = REPO_ROOT / "scripts" / "prepare_token_limit_inputs.ps1"
PREPARER_HELPERS = (
    "Get-TrustedAclSids", "New-RestrictedDirectorySecurity", "New-RestrictedDirectory",
    "Assert-ExpectedAcl", "Assert-NoReparsePointInPath", "Publish-PreparedInputs",
)
PREPARATION_ID = "a" * 32


def _ps_literal(value) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def _run_powershell(body: str) -> str:
    """Run ``body`` in Windows PowerShell 5.1 with the real preparer helpers loaded."""
    names = ",".join(_ps_literal(name) for name in PREPARER_HELPERS)
    script = f"""
$ErrorActionPreference = 'Stop'
$tokens = $null
$parseErrors = $null
$ast = [System.Management.Automation.Language.Parser]::ParseFile({_ps_literal(PREPARER)}, [ref]$tokens, [ref]$parseErrors)
if ($parseErrors.Count -ne 0) {{ throw 'PREPARER_PARSE_FAILED' }}
foreach ($name in @({names})) {{
    $definition = $ast.FindAll({{
        param($node)
        $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -eq $name
    }}, $true) | Select-Object -First 1
    if ($null -eq $definition) {{ throw 'PREPARER_HELPER_MISSING' }}
    . ([scriptblock]::Create($definition.Extent.Text))
}}
function Set-DaclOnly {{
    param([string]$Path, [scriptblock]$Change)
    $item = Get-Item -LiteralPath $Path -Force
    $acl = $item.GetAccessControl('Access')
    & $Change $acl
    $item.SetAccessControl($acl)
}}
function New-SyntheticRule {{
    param([string]$Sid, [string]$Inheritance = 'None')
    New-Object System.Security.AccessControl.FileSystemAccessRule(
        (New-Object System.Security.Principal.SecurityIdentifier($Sid)),
        [Security.AccessControl.FileSystemRights]::ReadAndExecute,
        [Security.AccessControl.InheritanceFlags]$Inheritance,
        [Security.AccessControl.PropagationFlags]::None,
        [Security.AccessControl.AccessControlType]::Allow
    )
}}
{body}
"""
    powershell = experiment.windows_powershell_executable()
    completed = subprocess.run(
        [
            powershell, "-NoLogo", "-NoProfile", "-NonInteractive",
            "-EncodedCommand", base64.b64encode(script.encode("utf-16le")).decode("ascii"),
        ],
        capture_output=True,
        check=False,
        timeout=120,
        env=experiment.windows_powershell_environment(powershell),
    )
    assert completed.returncode == 0, completed.stderr.decode("utf-8", errors="replace")
    return completed.stdout.decode("utf-8", errors="replace")


def _write_synthetic_sources(directory: Path) -> Path:
    """Write the synthetic prepared input set into a staging directory."""
    names = {path.name for path in experiment._restricted_source_paths(directory.parent).values()}
    for name in names:
        (directory / name).write_text("synthetic source", encoding="utf-8")
    (directory / "HDFS.log").write_text("synthetic log evidence", encoding="utf-8")
    block_file = directory / "block_ids.txt"
    block_file.write_text("blk_test\n", encoding="utf-8")
    return block_file


def _build_package(tmp_path: Path, *, legacy_unprotected_staging: bool = False) -> Path:
    evaluation = tmp_path / "evaluation"
    evaluation.mkdir()
    restricted = evaluation / "Restricted"
    stage = restricted / ".token-limit-prep-staging-33333333333333333333333333333333"
    create_stage = (
        f"[void][IO.Directory]::CreateDirectory({_ps_literal(stage)})"
        if legacy_unprotected_staging
        else f"New-RestrictedDirectory -Path {_ps_literal(stage)}"
    )
    _run_powershell(f"""
New-RestrictedDirectory -Path {_ps_literal(restricted)}
New-RestrictedDirectory -Path {_ps_literal(restricted / 'Provenance')}
{create_stage}
""")
    _write_synthetic_sources(stage)
    _run_powershell(
        f"Publish-PreparedInputs -StageDirectory {_ps_literal(stage)} "
        f"-InputsDirectory {_ps_literal(restricted / 'Inputs')}"
    )
    _write_test_preparation_package(restricted, restricted / "Inputs" / "block_ids.txt")
    return restricted


@pytest.fixture
def ntfs_tmp_path(tmp_path):
    if shutil.disk_usage(tmp_path).total <= 0:
        pytest.skip("Temporary storage is unavailable.")
    import ctypes

    name = ctypes.create_unicode_buffer(64)
    root = os.path.splitdrive(str(tmp_path))[0] + "\\"
    if not ctypes.windll.kernel32.GetVolumeInformationW(root, None, 0, None, None, None, name, len(name)):
        pytest.skip("Temporary volume information is unavailable.")
    if name.value != "NTFS":
        pytest.skip("Temporary storage is not NTFS.")
    return tmp_path


def _install_synthetic_run(monkeypatch):
    monkeypatch.setattr(
        experiment, "load_experiment_inputs",
        lambda *_args, **_kwargs: ([_row()], _baseline()),
    )
    monkeypatch.setattr(experiment, "_verify_evidence_without_details", lambda *_args: None)
    monkeypatch.setattr(experiment, "_create_analyzer", lambda d, r: FakeAnalyzer(d, r))


def test_preparer_built_package_passes_the_real_runner_probe(ntfs_tmp_path):
    restricted = _build_package(ntfs_tmp_path)
    experiment._verify_windows_prepared_acl(restricted, PREPARATION_ID)


def test_real_acl_gate_runs_consumes_and_finalizes_once(ntfs_tmp_path, monkeypatch):
    restricted = _build_package(ntfs_tmp_path)
    _install_synthetic_run(monkeypatch)
    block_file = restricted / "Inputs" / "block_ids.txt"
    output = restricted / "ntfs-run"

    summary = experiment.run_experiment(block_file, output, restricted_root=restricted)
    assert summary["valid_block_count"] == 1
    consumption = restricted / "Provenance" / f"{experiment.CONSUMPTION_RECORD_PREFIX}{PREPARATION_ID}.json"
    assert json.loads(consumption.read_text(encoding="utf-8"))["status"] == "CONSUMED"

    # Finalize re-verifies the real DACLs, including the consumption and run records,
    # verifies every source artifact against the run's manifest and never writes them.
    source_before = {path.name: path.read_bytes() for path in output.iterdir()}
    finalized = experiment.finalize_existing_outputs(output, block_file, restricted_root=restricted)
    assert finalized["target_block_ids"] == summary["target_block_ids"]
    assert {path.name: path.read_bytes() for path in output.iterdir()} == source_before
    [derived] = restricted.glob(experiment.FINALIZED_OUTPUT_PREFIX + "*")
    assert experiment.verify_finalized_output(derived, restricted_root=restricted)["status"] == "verified"

    # A changed source artifact is refused under real DACLs too.
    with (output / "experiment_results.csv").open("a", encoding="utf-8") as stream:
        stream.write("forged\n")
    with pytest.raises(ValueError):
        experiment.finalize_existing_outputs(output, block_file, restricted_root=restricted)
    assert len(list(restricted.glob(experiment.FINALIZED_OUTPUT_PREFIX + "*"))) == 1

    with pytest.raises(experiment.TokenLimitExperimentError) as error:
        experiment.run_experiment(block_file, restricted / "ntfs-replay", restricted_root=restricted)
    assert error.value.category == "preparation_already_consumed"


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (
            "Set-DaclOnly -Path {inputs} -Change {{ param($acl) $acl.AddAccessRule((New-SyntheticRule 'S-1-5-32-545' 'ContainerInherit, ObjectInherit')) }}",
            "ACE count",
        ),
        (
            "Set-DaclOnly -Path {provenance} -Change {{ param($acl) $acl.SetAccessRuleProtection($false, $true) }}",
            "DACL inheritance policy",
        ),
        (
            "Set-DaclOnly -Path {raw_log} -Change {{ param($acl) $acl.AddAccessRule((New-SyntheticRule 'S-1-5-32-545')) }}",
            "ACE count",
        ),
        (
            "Set-DaclOnly -Path {record} -Change {{ param($acl) $acl.SetAccessRuleProtection($true, $true) }}",
            "DACL inheritance policy",
        ),
    ],
    ids=["inputs-extra-principal", "provenance-unprotected", "input-file-explicit-ace", "ready-record-protected"],
)
def test_real_probe_rejects_weakened_package_acls(ntfs_tmp_path, mutation, message):
    restricted = _build_package(ntfs_tmp_path)
    paths = {
        "inputs": restricted / "Inputs",
        "provenance": restricted / "Provenance",
        "raw_log": restricted / "Inputs" / "HDFS.log",
        "record": restricted / "Provenance" / f"{experiment.PREPARATION_RECORD_PREFIX}{PREPARATION_ID}.json",
    }
    _run_powershell(mutation.format(**{key: _ps_literal(value) for key, value in paths.items()}))
    with pytest.raises(ValueError, match=message):
        experiment._verify_windows_prepared_acl(restricted, PREPARATION_ID)


def test_real_probe_rejects_legacy_unprotected_staging(ntfs_tmp_path):
    # Reproduces the old preparer, which created staging without a DACL.
    restricted = _build_package(ntfs_tmp_path, legacy_unprotected_staging=True)
    with pytest.raises(ValueError, match="DACL inheritance policy"):
        experiment._verify_windows_prepared_acl(restricted, PREPARATION_ID)


def test_weakened_consumption_record_acl_blocks_finalize(ntfs_tmp_path, monkeypatch):
    restricted = _build_package(ntfs_tmp_path)
    _install_synthetic_run(monkeypatch)
    block_file = restricted / "Inputs" / "block_ids.txt"
    output = restricted / "ntfs-run"
    experiment.run_experiment(block_file, output, restricted_root=restricted)
    consumption = restricted / "Provenance" / f"{experiment.CONSUMPTION_RECORD_PREFIX}{PREPARATION_ID}.json"
    _run_powershell(
        f"Set-DaclOnly -Path {_ps_literal(consumption)} -Change "
        "{ param($acl) $acl.AddAccessRule((New-SyntheticRule 'S-1-5-32-545')) }"
    )
    before = (output / "experiment_summary.json").read_bytes()
    with pytest.raises(ValueError, match="Token-limit input or validation failed") as error:
        experiment.finalize_existing_outputs(output, block_file, restricted_root=restricted)
    kind, reason = _rejection_reason(error)
    assert kind == "ValueError" and "ACE count" in reason
    assert (output / "experiment_summary.json").read_bytes() == before


def test_real_gate_runs_with_a_path_that_lacks_windows_powershell(ntfs_tmp_path, monkeypatch):
    restricted = _build_package(ntfs_tmp_path)
    monkeypatch.setenv("PATH", str(ntfs_tmp_path))
    experiment._verify_windows_prepared_acl(restricted, PREPARATION_ID)


def _poisoned_module_path(directory: Path) -> str:
    """A PSModulePath like the one PowerShell 7 hands to its child processes.

    Its Microsoft.PowerShell.Security targets PowerShell 7 only, so Windows
    PowerShell 5.1 cannot load it; a second module would leave a marker file
    if anything imported it.
    """
    security = directory / "Microsoft.PowerShell.Security"
    security.mkdir(parents=True)
    (security / "Microsoft.PowerShell.Security.psd1").write_text(
        "@{ ModuleVersion = '7.0.0.0'; GUID = 'a94c8c7e-9810-47c0-b8af-65089c13a35a'; "
        "CompatiblePSEditions = @('Core'); PowerShellVersion = '7.0'; CmdletsToExport = @('Get-Acl') }",
        encoding="utf-8",
    )
    planted = directory / "Planted"
    planted.mkdir()
    marker = directory / "planted-module-ran.txt"
    (planted / "Planted.psm1").write_text(
        f"Set-Content -LiteralPath {_ps_literal(marker)} -Value 'ran'\nfunction ConvertTo-Json {{ '{{}}' }}\n",
        encoding="utf-8",
    )
    return str(directory)


def test_real_gate_ignores_an_inherited_powershell_7_module_path(ntfs_tmp_path, monkeypatch):
    """GitHub Actions runs steps in pwsh, whose PSModulePath reaches Python."""
    restricted = _build_package(ntfs_tmp_path)
    modules = ntfs_tmp_path / "ps7-modules"
    monkeypatch.setenv("PSModulePath", _poisoned_module_path(modules) + os.pathsep + os.environ.get("PSModulePath", ""))
    experiment._verify_windows_prepared_acl(restricted, PREPARATION_ID)
    assert not (modules / "planted-module-ran.txt").exists()
    # The weakened-ACL rejection still comes from the real probe, not from a load failure.
    _run_powershell(
        f"Set-DaclOnly -Path {_ps_literal(restricted / 'Inputs')} "
        "-Change { param($acl) $acl.AddAccessRule((New-SyntheticRule 'S-1-5-32-545' 'ContainerInherit, ObjectInherit')) }"
    )
    with pytest.raises(ValueError, match="ACE count"):
        experiment._verify_windows_prepared_acl(restricted, PREPARATION_ID)


def test_powershell_environment_replaces_only_the_module_path(monkeypatch):
    monkeypatch.setenv("PSModulePath", r"C:\Program Files\PowerShell\7\Modules")
    monkeypatch.setenv("LOGPILOT_SYNTHETIC_MARKER", "kept")
    powershell = experiment.windows_powershell_executable()
    environment = experiment.windows_powershell_environment(powershell)
    assert [key for key in environment if key.upper() == "PSMODULEPATH"] == ["PSModulePath"]
    assert environment["PSModulePath"] == str(Path(powershell).parent / "Modules")
    assert environment["LOGPILOT_SYNTHETIC_MARKER"] == "kept"


@pytest.mark.parametrize("target", ["inputs", "raw_log"])
def test_real_probe_rejects_an_untrusted_owner_or_skips_without_privilege(ntfs_tmp_path, target):
    """Real ownership check. Assigning another owner needs SeRestorePrivilege.

    The same owner rule is covered without privilege by the logic-level
    ``test_acl_policy_rejects_an_untrusted_owner_on_any_target`` tests.
    """
    restricted = _build_package(ntfs_tmp_path)
    path = restricted / "Inputs" if target == "inputs" else restricted / "Inputs" / "HDFS.log"
    result = _run_powershell(f"""
try {{
    $item = Get-Item -LiteralPath {_ps_literal(path)} -Force
    $acl = $item.GetAccessControl('Owner')
    $acl.SetOwner((New-Object System.Security.Principal.SecurityIdentifier('S-1-5-32-545')))
    $item.SetAccessControl($acl)
    'OWNER_SET'
}} catch {{
    'OWNER_DENIED'
}}
""")
    if "OWNER_SET" not in result:
        pytest.skip("This account cannot assign a different owner (SeRestorePrivilege required).")
    with pytest.raises(ValueError) as error:
        experiment._verify_windows_prepared_acl(restricted, PREPARATION_ID)
    assert str(error.value) == "Restricted ACL owner is not trusted."


def test_real_acl_crash_is_recovered_and_replay_stays_blocked(ntfs_tmp_path, monkeypatch):
    """A run that is really killed under real DACLs, then recovered."""
    from tests.llm.test_token_limit_recovery import _assert_recovered, _start_child, _state

    restricted = _build_package(ntfs_tmp_path)
    child = _start_child(ntfs_tmp_path, restricted, "block", real_acl=True)
    try:
        assert experiment.recover_interrupted_operations(restricted)["status"] == "active_operation"
    finally:
        child.kill()
        child.wait(timeout=60)
    assert _state(restricted)["consumption"] == "CLAIMED"
    # Snapshot and staging directories inherited the protected DACL and are
    # still removable by the owning account.
    _assert_recovered(restricted, experiment.recover_interrupted_operations(restricted))
    # The real gate still accepts the package ACLs, and still refuses replay.
    experiment._verify_windows_prepared_acl(restricted, PREPARATION_ID)
    _install_synthetic_run(monkeypatch)
    with pytest.raises(experiment.TokenLimitExperimentError) as error:
        experiment.run_experiment(
            restricted / "Inputs" / "block_ids.txt", restricted / "ntfs-replay", restricted_root=restricted,
        )
    assert error.value.category == "preparation_already_consumed"


def test_real_acl_gate_rejects_changed_code_before_claim(ntfs_tmp_path, monkeypatch):
    restricted = _build_package(ntfs_tmp_path)
    _install_synthetic_run(monkeypatch)
    real = experiment.current_code_hashes()
    monkeypatch.setattr(experiment, "current_code_hashes", lambda: {**real, "src/llm/prompts.py": "0" * 64})
    with pytest.raises(experiment.TokenLimitExperimentError) as error:
        experiment.run_experiment(
            restricted / "Inputs" / "block_ids.txt", restricted / "ntfs-run", restricted_root=restricted,
        )
    assert error.value.category == "input_or_validation_failure"
    assert not (restricted / "Provenance" / f"{experiment.CONSUMPTION_RECORD_PREFIX}{PREPARATION_ID}.json").exists()


def test_real_acl_inputs_retirement_allows_a_new_publish(ntfs_tmp_path, monkeypatch):
    """Run, retire Inputs under real DACLs, then publish a new package with the preparer's helpers."""
    restricted = _build_package(ntfs_tmp_path)
    _install_synthetic_run(monkeypatch)
    experiment.run_experiment(
        restricted / "Inputs" / "block_ids.txt", restricted / "ntfs-run", restricted_root=restricted,
    )
    report = experiment.retire_inputs(restricted)
    assert report["status"] == "retired" and report["package_state"] == "CONSUMED"
    assert not (restricted / "Inputs").exists()
    stage = restricted / ".token-limit-prep-staging-44444444444444444444444444444444"
    _run_powershell(f"New-RestrictedDirectory -Path {_ps_literal(stage)}")
    _write_synthetic_sources(stage)
    _run_powershell(
        f"Publish-PreparedInputs -StageDirectory {_ps_literal(stage)} "
        f"-InputsDirectory {_ps_literal(restricted / 'Inputs')}"
    )
    _write_test_preparation_package(restricted, restricted / "Inputs" / "block_ids.txt")
    # The newly published Inputs carries the exact policy the runner's real probe requires.
    experiment._verify_windows_prepared_acl(restricted, PREPARATION_ID)
