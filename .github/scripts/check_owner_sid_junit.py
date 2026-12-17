"""Report whether the real-NTFS owner SID rejection was verified.

Usage: check_owner_sid_junit.py <junit.xml>

Exit 0 only when both real-NTFS owner tests (Inputs directory and raw_log file)
ran and passed. A skipped test means the account could not assign another
owner (SeRestorePrivilege), so the rule was NOT verified: that is reported and
the exit code is 1. A failure means an untrusted owner was accepted.
"""
from __future__ import annotations

import os
import sys
import xml.etree.ElementTree as ET

TEST = "test_real_probe_rejects_an_untrusted_owner_or_skips_without_privilege"
TARGETS = ("inputs", "raw_log")


def main(path: str) -> int:
    outcomes: dict[str, str] = {}
    details: dict[str, str] = {}
    for case in ET.parse(path).getroot().iter("testcase"):
        name = case.get("name", "")
        if not name.startswith(TEST + "["):
            continue
        target = name[len(TEST) + 1:-1]
        if case.find("failure") is not None or case.find("error") is not None:
            outcomes[target] = "FAILED"
        elif case.find("skipped") is not None:
            outcomes[target], details[target] = "SKIPPED", case.find("skipped").get("message", "")
        else:
            outcomes[target] = "PASSED"
    rows = ["| Target | Result | Meaning |", "|---|---|---|"]
    meaning = {
        "PASSED": "VERIFIED on real NTFS: an untrusted owner was rejected",
        "SKIPPED": "NOT VERIFIED: this account cannot assign another owner (SeRestorePrivilege)",
        "FAILED": "FAILED: an untrusted owner was not rejected as expected",
    }
    problems = 0
    for target in TARGETS:
        outcome = outcomes.get(target, "MISSING")
        text = meaning.get(outcome, "test missing from the report")
        print(f"{outcome:8} owner SID rejection: {target} - {text}")
        rows.append(f"| {target} | {outcome} | {text} |")
        if outcome != "PASSED":
            problems += 1
            print(f"::error title=Owner SID rejection not verified ({target})::{text} {details.get(target, '')}".rstrip())
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as handle:
            handle.write("### Owner SID rejection on real NTFS\n\n" + "\n".join(rows) + "\n")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
