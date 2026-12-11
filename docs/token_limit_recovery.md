# Token-limit experiment: interrupted-run recovery

This procedure applies to `scripts/run_token_limit_experiment.py`. It covers a run
or finalize that ended without cleaning up, for example after a crash, a forced
termination or a power loss.

## How an interrupted run is detected

- Every run, finalize and recovery holds `Restricted\.token-limit-operation.lock`
  for its whole duration. The file is opened with no sharing.
- Windows closes the handle when the process ends, including a hard crash. So if
  the lock can be taken, no token-limit operation is alive on that root. If it
  cannot be taken, one is, and recovery changes nothing.
- An interrupted run leaves the following behind:
  - `Provenance\token-limit-input-consumption-<prep>.json` with status `CLAIMED`.
  - `Provenance\token_limit_<attempt>.json` with status `running`.
  - A `Restricted\.token-limit-snapshot-*` directory, which holds copies of restricted inputs.
  - A `Restricted\.token-limit-run-staging-<attempt>` directory.

  A crash while the snapshot is being taken can leave only the snapshot directory.
- A `CLAIMED` package already blocks replay. Data cannot be reused, whether or
  not recovery has run.

## Automatic recovery

1. Inspect without changing anything:

   ```powershell
   .\.venv\Scripts\python.exe scripts\run_token_limit_experiment.py --inspect-interrupted
   ```

2. Recover:

   ```powershell
   .\.venv\Scripts\python.exe scripts\run_token_limit_experiment.py --recover-interrupted
   ```

Add `--evaluation-root <path>` if the default root is not used.

Exit codes:

| Code | Meaning |
|---|---|
| 0 | Nothing to do, or recovery completed. |
| 2 | Recovery stopped with an error. Details are omitted. |
| 3 | An operation is active. Nothing was changed. Wait for it to finish and do not delete anything. |
| 4 | Manual review is required. See below. |

What recovery does, in this order. Every step is safe to repeat.

1. `CLAIMED` becomes `FAILED`. Recovery never sets a package back to `READY` and
   never deletes a consumption record. A new Prepare is always required to run again.
2. `running` operation records become `failed` with `error_category: interrupted_operation`.
3. Snapshot and run-staging directories are removed. A directory is removed only
   if it is a plain directory and nothing inside it is a symlink, junction or
   other reparse point.
4. A `Provenance\token-limit-recovery-<id>.json` record lists each item as kind,
   name and outcome. The record holds no data content.

Recovery never touches:

- the preparer's `.token-limit-prep-staging-*` directories and its lock;
- `Inputs`;
- published output directories;
- any other entry.

## Manual review (exit code 4)

Read the newest `Provenance\token-limit-recovery-*.json` and handle each item by
its outcome. Before any step, run `--inspect-interrupted`. If it exits with 3, stop.

| Kind / outcome | Cause | Action |
|---|---|---|
| `snapshot_workspace` or `run_staging`, `manual_review_required` | The entry is a link, junction or reparse point, or contains one. | Do not use recursive delete. Inspect the entry with `Get-Item -Force` and remove only the link itself, for example `[IO.Directory]::Delete(<link>)` for a junction. Never delete through it. Then run `--recover-interrupted` again. |
| `snapshot_workspace` or `run_staging`, `cleanup_failed` | Removal failed, usually because of a lock or an access error. An `INVALID_STAGING` marker was written into it. | Find the cause (antivirus, open handle, ACL). Then run `--recover-interrupted` again. The directory holds copies of restricted data, so do not move it out of `Restricted`. |
| `consumption_record`, `manual_review_required` | The record is malformed or unreadable. | Treat the package as spent. Keep the file for audit and do not edit it to `READY`. Run a new Prepare. |
| `consumption_record`, `update_failed` | `CLAIMED` could not be rewritten. | The package still blocks replay. Fix the storage issue and run recovery again. |
| `operation_record`, `manual_review_required` or `update_failed` | The record is malformed, or was written by a different Python version or platform. | Keep it for audit. It does not affect single-use safety. |
| `unverified_output`, `manual_review_required` | The process ended after publishing the output but before `CONSUMED` was written. An `INVALID_OUTPUT` marker was added. | The output can never be finalized. Review it, then archive it inside `Restricted` or delete it. |

## Invariants

- A package that has been claimed once is never runnable again. Only a new Prepare
  produces a runnable package.
- Nothing is removed while any token-limit operation holds the lock.
- Recovery deletes only inside `Restricted`, only entries with the two runner
  prefixes, and never through a reparse point.
- A process from a runner version older than the operation lock does not hold the
  lock. Do not run recovery while an older-version run might still be active.
