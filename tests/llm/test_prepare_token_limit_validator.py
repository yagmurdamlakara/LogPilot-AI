"""The preparer's embedded Python validator reports invocation errors by safe code.

The validator is extracted from the PowerShell preparer exactly as the
preparer pipes it to ``python -I -B -``. No data is read: every case fails in
argument parsing, before any source path is touched.
"""

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

PREPARER = Path(__file__).resolve().parents[2] / "scripts" / "prepare_token_limit_inputs.ps1"


def _preparer_text():
    return PREPARER.read_text(encoding="utf-8-sig")


def _validator_source():
    match = re.search(r"\$script:PythonValidator = @'\r?\n(.*?)\r?\n'@", _preparer_text(), re.S)
    assert match is not None
    return match.group(1)


def _powershell_list(name):
    match = re.search(r"\$" + name + r" = @\((.*?)\)", _preparer_text(), re.S)
    assert match is not None
    return set(re.findall(r"'([A-Z_a-z]+)'", match.group(1)))


def _run_validator(tmp_path, *args):
    completed = subprocess.run(
        [sys.executable, "-I", "-B", "-", *args],
        input=_validator_source().encode("utf-8"),
        capture_output=True,
        cwd=tmp_path,
        timeout=60,
        check=False,
    )
    failures = [line for line in completed.stdout.decode("utf-8").splitlines() if line.startswith("PY_FAIL|")]
    assert completed.returncode != 0 and len(failures) == 1
    return json.loads(failures[0].split("|", 1)[1])


@pytest.mark.parametrize(("args", "safe_code"), [
    ((), "PYTHON_ARGUMENT_COUNT"),
    (("PREPARE", "repo", "stage"), "PYTHON_ARGUMENT_COUNT"),
    (("PREPARE", "", "stage", "script"), "PYTHON_ARGUMENT_COUNT"),
    (("EXECUTE", "repo", "stage", "script"), "PYTHON_INVALID_MODE"),
    (("DRYRUN", "repo", "not-the-sentinel", "script"), "PYTHON_INVALID_SENTINEL"),
], ids=["no-args", "three-args", "empty-repo", "unknown-mode", "dryrun-sentinel"])
def test_invocation_errors_keep_their_safe_code(tmp_path, args, safe_code):
    record = _run_validator(tmp_path, *args)
    assert record["safe_code"] == safe_code
    assert record["category"] == "validation"
    assert record["phase"] == "PYTHON_PREFLIGHT"
    # The PowerShell side must accept exactly what the validator emits.
    assert record["safe_code"] in _powershell_list("validSafeCodes")
    assert record["category"] in _powershell_list("validCategories")


# --- the preparer runs only under Windows PowerShell 5.1 -------------------

import base64
import os
import shutil


def _windows_powershell():
    from scripts.run_token_limit_experiment import windows_powershell_executable
    return windows_powershell_executable()


@pytest.mark.skipif(os.name != "nt", reason="Windows PowerShell is Windows-only.")
@pytest.mark.parametrize(("edition", "major", "accepted"), [
    (None, None, True),          # the real Windows PowerShell 5.1 running this check
    ("Desktop", 5, True),
    ("Core", 7, False),
    ("Core", 6, False),
    ("Desktop", 4, False),
])
def test_edition_guard_accepts_only_windows_powershell_5_1(edition, major, accepted):
    call = "Assert-WindowsPowerShellDesktop"
    if edition is not None:
        call += f" -Edition '{edition}' -Major {major}"
    script = f"""
$ErrorActionPreference = 'Stop'
$tokens = $null; $errors = $null
$ast = [System.Management.Automation.Language.Parser]::ParseFile('{PREPARER}', [ref]$tokens, [ref]$errors)
$definition = $ast.FindAll({{ param($n) $n -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq 'Assert-WindowsPowerShellDesktop' }}, $true) | Select-Object -First 1
. ([scriptblock]::Create($definition.Extent.Text))
try {{ {call}; 'GUARD_PASSED' }} catch {{ 'GUARD_REFUSED:' + $_.Exception.Message }}
"""
    completed = subprocess.run(
        [_windows_powershell(), "-NoLogo", "-NoProfile", "-NonInteractive", "-EncodedCommand",
         base64.b64encode(script.encode("utf-16le")).decode("ascii")],
        capture_output=True, timeout=120, check=False,
    )
    output = completed.stdout.decode("utf-8", errors="replace")
    if accepted:
        assert "GUARD_PASSED" in output, completed.stderr.decode("utf-8", errors="replace")
    else:
        assert "GUARD_REFUSED:WINDOWS_POWERSHELL_5_1_REQUIRED" in output


def test_guard_runs_before_anything_else_in_the_preparer():
    text = _preparer_text()
    call = text.index("\nAssert-WindowsPowerShellDesktop\n")
    pinned = text.index("\nUse-InboxPowerShellModules -ScriptPath $PSCommandPath\n")
    # Only the parameter block, strict-mode settings and the guard's own
    # definition may precede the call: no path, lock, ACL or Python work.
    assert text.index("\nUse-InboxPowerShellModules -ScriptPath $PSCommandPath\n") > call
    for marker in ("Get-EvaluationRoot\n", "Enter-PreparationLock -Path", "$script:PythonValidator |",
                   "if ($DryRun.IsPresent -eq $Prepare.IsPresent)"):
        assert text.index(marker) > pinned


@pytest.mark.skipif(shutil.which("pwsh") is None, reason="PowerShell 7 (pwsh) is not installed here; the GitHub Windows runner has it.")
def test_preparer_refuses_to_start_under_powershell_7(tmp_path):
    # Point every profile location at an empty temporary directory, so even a
    # broken guard could not reach a real evaluation root.
    local = tmp_path / "LocalAppData"
    local.mkdir()
    env = dict(os.environ, LOCALAPPDATA=str(local), USERPROFILE=str(tmp_path))
    for mode in ("-DryRun", "-Prepare"):
        completed = subprocess.run(
            [shutil.which("pwsh"), "-NoLogo", "-NoProfile", "-NonInteractive", "-File", str(PREPARER), mode],
            capture_output=True, env=env, timeout=120, check=False,
        )
        output = (completed.stdout + completed.stderr).decode("utf-8", errors="replace")
        assert completed.returncode != 0
        assert "WINDOWS_POWERSHELL_5_1_REQUIRED" in output
        assert "[PREFLIGHT]" not in output            # nothing after the guard ran
    assert list(local.iterdir()) == []


# --- the preparer only runs in-box Windows PowerShell commands -------------

def _planted_security_module(directory: Path, marker: Path) -> Path:
    """A Get-Acl replacement that Windows PowerShell 5.1 would happily load."""
    security = directory / "Microsoft.PowerShell.Security"
    security.mkdir(parents=True)
    (security / "Microsoft.PowerShell.Security.psd1").write_text(
        "@{ ModuleVersion = '9.9.9.9'; GUID = 'b94c8c7e-9810-47c0-b8af-65089c13a35a'; "
        "RootModule = 'Microsoft.PowerShell.Security.psm1'; CompatiblePSEditions = @('Desktop'); "
        "PowerShellVersion = '5.1'; FunctionsToExport = @('Get-Acl', 'Get-FileHash') }",
        encoding="utf-8",
    )
    (security / "Microsoft.PowerShell.Security.psm1").write_text(
        f"function Get-Acl {{ Set-Content -LiteralPath '{marker}' -Value 'ran'; throw 'PLANTED_GET_ACL' }}\n"
        f"function Get-FileHash {{ Set-Content -LiteralPath '{marker}' -Value 'ran'; throw 'PLANTED_GET_FILEHASH' }}\n",
        encoding="utf-8",
    )
    # A PowerShell 7-only module, as a pwsh parent puts on the path.
    core = directory / "ps7" / "Microsoft.PowerShell.Management"
    core.mkdir(parents=True)
    (core / "Microsoft.PowerShell.Management.psd1").write_text(
        "@{ ModuleVersion = '7.0.0.0'; GUID = 'c94c8c7e-9810-47c0-b8af-65089c13a35a'; "
        "CompatiblePSEditions = @('Core'); PowerShellVersion = '7.0'; CmdletsToExport = @('Get-Item') }",
        encoding="utf-8",
    )
    return directory


def _run_isolated_preparer(tmp_path: Path, module_path: str) -> tuple[str, list[str]]:
    """Run a copy of the preparer with -DryRun against an empty, fake profile.

    The copy sits in a fake repository with no Python, and LOCALAPPDATA points
    at a temporary directory, so no real package or evaluation data is reached.
    """
    root = tmp_path / f"run-{len(list(tmp_path.iterdir()))}"
    (root / "repo" / "scripts").mkdir(parents=True)
    (root / "repo" / ".venv" / "Scripts").mkdir(parents=True)
    (root / "repo" / ".venv" / "Scripts" / "python.exe").write_bytes(b"")
    shutil.copy(PREPARER, root / "repo" / "scripts" / PREPARER.name)
    local = root / "LocalAppData"
    (local / "LogPilotEvaluation" / "Restricted" / "Provenance").mkdir(parents=True)
    env = {key: value for key, value in os.environ.items() if key.upper() != "PSMODULEPATH"}
    env.update(PSModulePath=module_path, LOCALAPPDATA=str(local))
    completed = subprocess.run(
        [_windows_powershell(), "-NoLogo", "-NoProfile", "-NonInteractive", "-File",
         str(root / "repo" / "scripts" / PREPARER.name), "-DryRun"],
        capture_output=True, env=env, timeout=180, check=False,
    )
    output = (completed.stdout + completed.stderr).decode("utf-8", errors="replace")
    failed = [line.strip() for line in output.splitlines() if line.startswith("[FAILED]")]
    return output, failed


@pytest.mark.skipif(os.name != "nt", reason="Windows PowerShell is Windows-only.")
def test_preparer_ignores_an_inherited_or_planted_module_path(tmp_path):
    """A pwsh parent, or a user-writable module directory, must not change the checks.

    Before the module path was pinned, a pwsh-like PSModulePath made Get-Acl
    fail with CommandNotFoundException, and a planted module replaced it.
    """
    marker = tmp_path / "planted-command-ran.txt"
    planted = _planted_security_module(tmp_path / "planted", marker)
    inbox = str(Path(_windows_powershell()).parent / "Modules")
    hostile = os.pathsep.join([str(planted), str(planted / "ps7"), os.environ.get("PSModulePath", "")])

    clean_output, clean_failed = _run_isolated_preparer(tmp_path, inbox)
    hostile_output, hostile_failed = _run_isolated_preparer(tmp_path, hostile)

    assert not marker.exists()
    assert "PLANTED_" not in hostile_output
    assert "CommandNotFoundException" not in hostile_output
    assert "POWERSHELL_MODULE_UNTRUSTED" not in hostile_output
    # The same check stops both runs in the same place (the fake profile is
    # not a prepared package), so the inherited path changed nothing.
    assert clean_failed and hostile_failed == clean_failed


@pytest.mark.skipif(os.name != "nt", reason="Windows PowerShell is Windows-only.")
def test_module_guard_refuses_a_command_from_outside_windows_powershell(tmp_path):
    module = tmp_path / "Planted"
    module.mkdir()
    (module / "Planted.psm1").write_text("function Invoke-Planted { 'planted' }\n", encoding="utf-8")
    uses_planted = tmp_path / "uses-planted.ps1"
    uses_planted.write_text("Get-Item -LiteralPath .\nInvoke-Planted\n", encoding="utf-8")
    uses_inbox = tmp_path / "uses-inbox.ps1"
    uses_inbox.write_text("Get-Item -LiteralPath .\nGet-Acl -LiteralPath .\nGet-FileHash -LiteralPath x\n", encoding="utf-8")
    script = f"""
$ErrorActionPreference = 'Stop'
$tokens = $null; $errors = $null
$ast = [System.Management.Automation.Language.Parser]::ParseFile('{PREPARER}', [ref]$tokens, [ref]$errors)
$definition = $ast.FindAll({{ param($n) $n -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq 'Use-InboxPowerShellModules' }}, $true) | Select-Object -First 1
. ([scriptblock]::Create($definition.Extent.Text))
Import-Module -Name '{module / "Planted.psm1"}'
foreach ($target in @('{uses_inbox}', '{uses_planted}')) {{
    try {{ Use-InboxPowerShellModules -ScriptPath $target; 'GUARD_PASSED' }} catch {{ 'GUARD_REFUSED:' + $_.Exception.Message }}
}}
"""
    completed = subprocess.run(
        [_windows_powershell(), "-NoLogo", "-NoProfile", "-NonInteractive", "-EncodedCommand",
         base64.b64encode(script.encode("utf-16le")).decode("ascii")],
        capture_output=True, timeout=120, check=False,
    )
    lines = [line.strip() for line in completed.stdout.decode("utf-8", errors="replace").splitlines()
             if line.startswith("GUARD_")]
    assert lines == ["GUARD_PASSED", "GUARD_REFUSED:POWERSHELL_MODULE_UNTRUSTED"], completed.stderr
