"""Run a command with SeRestorePrivilege enabled in this process's own token.

Usage: run_with_restore_privilege.py -- <command> [args...]

Only for the owner SID verification on a disposable GitHub-hosted VM, where the
runner account holds the privilege but has it disabled. It refuses to do
anything elsewhere. No security policy or system setting is changed: child
processes get a copy of this token, and the privilege ends with the process.
"""
from __future__ import annotations

import ctypes
import os
import subprocess
import sys

PRIVILEGE = "SeRestorePrivilege"


def _on_github_hosted_runner() -> bool:
    return (
        os.name == "nt"
        and os.environ.get("GITHUB_ACTIONS") == "true"
        and os.environ.get("RUNNER_ENVIRONMENT") == "github-hosted"
    )


def _enable_privilege(name: str) -> None:
    from ctypes import wintypes

    class LUID(ctypes.Structure):
        _fields_ = [("LowPart", wintypes.DWORD), ("HighPart", wintypes.LONG)]

    class LuidAndAttributes(ctypes.Structure):
        _fields_ = [("Luid", LUID), ("Attributes", wintypes.DWORD)]

    class TokenPrivileges(ctypes.Structure):
        _fields_ = [("PrivilegeCount", wintypes.DWORD), ("Privileges", LuidAndAttributes * 1)]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    advapi32.OpenProcessToken.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE)]
    advapi32.LookupPrivilegeValueW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR, ctypes.POINTER(LUID)]
    advapi32.AdjustTokenPrivileges.argtypes = [
        wintypes.HANDLE, wintypes.BOOL, ctypes.POINTER(TokenPrivileges), wintypes.DWORD,
        ctypes.c_void_p, ctypes.c_void_p,
    ]

    token = wintypes.HANDLE()
    # TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY
    if not advapi32.OpenProcessToken(kernel32.GetCurrentProcess(), 0x0020 | 0x0008, ctypes.byref(token)):
        raise OSError(ctypes.get_last_error(), "OpenProcessToken failed")
    try:
        luid = LUID()
        if not advapi32.LookupPrivilegeValueW(None, name, ctypes.byref(luid)):
            raise OSError(ctypes.get_last_error(), "LookupPrivilegeValueW failed")
        state = TokenPrivileges(1, (LuidAndAttributes * 1)(LuidAndAttributes(luid, 0x00000002)))  # ENABLED
        ctypes.set_last_error(0)
        succeeded = advapi32.AdjustTokenPrivileges(token, False, ctypes.byref(state), 0, None, None)
        # The call also "succeeds" when the token does not hold the privilege;
        # only the last error (ERROR_NOT_ALL_ASSIGNED) tells the two apart.
        error = ctypes.get_last_error()
        if not succeeded or error != 0:
            raise OSError(error, "the privilege could not be enabled")
    finally:
        kernel32.CloseHandle(token)


def main(argv: list[str]) -> int:
    if len(argv) < 2 or argv[0] != "--":
        print("usage: run_with_restore_privilege.py -- <command> [args...]")
        return 2
    if not _on_github_hosted_runner():
        print("Refusing: this helper only runs on a GitHub-hosted Windows runner.")
        return 2
    try:
        _enable_privilege(PRIVILEGE)
    except OSError as error:
        print(f"::error title=Owner SID rejection not verified::NOT VERIFIED: {PRIVILEGE} could not be enabled ({error})")
        return 1
    print(f"::notice title=Privilege for this verification::{PRIVILEGE} enabled in-process on a disposable hosted VM")
    sys.stdout.flush()
    return subprocess.run(argv[1:], check=False).returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
