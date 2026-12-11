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
