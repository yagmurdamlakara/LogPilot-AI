"""Check which Windows security tests really ran, from a pytest junit report.

Usage: check_windows_security_junit.py <junit.xml>

Required tests must have run and passed on this runner. A skipped or missing
required test fails the job. Tests that need a Windows privilege the runner may
not grant (symlinks, assigning an owner) may skip; they are reported as
"not verified on this runner", never as passed.
"""
from __future__ import annotations

import os
import sys
import xml.etree.ElementTree as ET

REQUIRED = {
    "test_prepare_token_limit_validator": [
        "test_preparer_refuses_to_start_under_powershell_7",
        "test_edition_guard_accepts_only_windows_powershell_5_1",
        "test_guard_runs_before_anything_else_in_the_preparer",
        "test_preparer_ignores_an_inherited_or_planted_module_path",
        "test_module_guard_refuses_a_command_from_outside_windows_powershell",
    ],
    "test_token_limit_ntfs_acl": [
        "test_real_gate_ignores_an_inherited_powershell_7_module_path",
        "test_powershell_environment_replaces_only_the_module_path",
    ],
    "test_token_limit_experiment": [
        "test_junction_escape_is_rejected_or_skipped_when_unavailable",
        "test_evaluation_root_rejects_junction",
    ],
    "test_token_limit_finalize_integrity": [
        "test_junction_in_source_area_is_rejected_and_not_followed",
        "test_verifier_rejects_hard_linked_provenance_records",
    ],
}
# Files in which no test may skip, apart from the privilege-dependent ones.
STRICT_FILES = {"test_prepare_token_limit_validator", "test_token_limit_ntfs_acl", "test_token_limit_finalize_integrity"}
PRIVILEGE_DEPENDENT = {
    ("test_token_limit_ntfs_acl", "test_real_probe_rejects_an_untrusted_owner_or_skips_without_privilege"):
        "assigning another owner needs SeRestorePrivilege",
    ("test_token_limit_experiment", "test_symlink_escape_is_rejected_or_skipped_when_creation_is_unavailable"):
        "creating a directory symlink needs the symlink privilege",
    ("test_token_limit_experiment", "test_evaluation_root_rejects_symlink_or_skips_when_unavailable"):
        "creating a directory symlink needs the symlink privilege",
}


def main(path: str) -> int:
    cases = []
    for case in ET.parse(path).getroot().iter("testcase"):
        module = case.get("classname", "").rsplit(".", 1)[-1]
        name = case.get("name", "")
        base = name.split("[", 1)[0]
        if case.find("failure") is not None or case.find("error") is not None:
            outcome, detail = "FAILED", ""
        elif case.find("skipped") is not None:
            outcome, detail = "SKIPPED", case.find("skipped").get("message", "")
        else:
            outcome, detail = "PASSED", ""
        cases.append((module, base, name, outcome, detail))

    problems: list[str] = []
    lines = ["| Outcome | File | Test | Note |", "|---|---|---|---|"]
    print("=== Windows security tests: what ran on this runner ===")
    for module, base, name, outcome, detail in cases:
        privileged = PRIVILEGE_DEPENDENT.get((module, base))
        label = outcome
        if outcome == "SKIPPED" and privileged:
            label = "NOT VERIFIED (runner privilege)"
            print(f"::warning title=Not verified on this runner::{module}::{name}: {detail}")
        elif outcome == "SKIPPED" and module in STRICT_FILES:
            problems.append(f"{module}::{name} was skipped: {detail}")
        elif outcome == "FAILED":
            problems.append(f"{module}::{name} failed")
        print(f"{label:34} {module}::{name}" + (f"  [{detail}]" if detail else ""))
        lines.append(f"| {label} | {module} | {name} | {privileged or detail} |")

    results = {(m, b): o for m, b, _n, o, _d in cases}
    for module, names in REQUIRED.items():
        for base in names:
            outcome = results.get((module, base))
            if outcome is None:
                problems.append(f"required test missing from the report: {module}::{base}")
            elif outcome == "SKIPPED":
                problems.append(f"required test was skipped: {module}::{base}")
    for key in PRIVILEGE_DEPENDENT:
        if key not in results:
            problems.append(f"privilege-dependent test missing from the report: {key[0]}::{key[1]}")

    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as handle:
            handle.write("### Windows security tests (pytest)\n\n" + "\n".join(lines) + "\n")
    passed = sum(1 for c in cases if c[3] == "PASSED")
    skipped = sum(1 for c in cases if c[3] == "SKIPPED")
    print(f"passed={passed} skipped={skipped} total={len(cases)}")
    for problem in problems:
        print(f"::error::{problem}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
