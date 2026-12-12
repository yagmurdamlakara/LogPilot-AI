# Token-limit experiment: recovery, re-Prepare and code integrity

This document covers `scripts/run_token_limit_experiment.py` and `scripts/prepare_token_limit_inputs.ps1`:

- a run or finalize that ended without cleaning up (a crash, a forced termination or a power loss);
- leftovers from runners that predate the operation lock;
- removing a finished package so that Prepare can run again;
- why a package only runs with the exact code it was prepared with.

## Starting the preparer: Windows PowerShell 5.1 only

The preparer uses .NET Framework APIs, for example `Directory.CreateDirectory(string, DirectorySecurity)`, which PowerShell 7 (`pwsh`) does not provide. Its first statement refuses any other host with `WINDOWS_POWERSHELL_5_1_REQUIRED`, before it reads, locks or creates anything.

Start it with Windows PowerShell from the system directory, from any shell, including a `pwsh` terminal:

```powershell
& "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -File .\scripts\prepare_token_limit_inputs.ps1 -DryRun
```

Do not use `pwsh -File`, and do not dot-source the script into a `pwsh` session. The Python runner already starts Windows PowerShell 5.1 from the system directory for its ACL checks, with that host's own module path.

A `pwsh` parent passes its own `PSModulePath` to `powershell.exe`. The preparer therefore pins `PSModulePath` to `$PSHOME\Modules` and imports the in-box Management, Utility and Security modules by full path. It then checks that every command it calls comes from Windows PowerShell itself. A module elsewhere on the path, including a user-writable one, cannot replace `Get-Acl` or `Get-FileHash`; such a command stops the preparer with `POWERSHELL_MODULE_UNTRUSTED`.

## Locks

| Lock file (in `Restricted`) | Held by | Purpose |
|---|---|---|
| `.token-limit-operation.lock` | Every run, finalize, recovery and Inputs retirement | Proves whether any token-limit operation is alive. |
| `.token-limit-input-preparation.lock` | Prepare, and Inputs retirement | Proves whether a Prepare is alive. |

Both locks work the same way:

- The file is opened with no sharing. Windows closes the handle when its process ends, including after a crash.
- The handle is not inherited by child processes.
- A lock that can be acquired proves that no such process is alive. The file staying on disk means nothing; that is intentional.

## How an interrupted run is detected

A lock-aware run that ended early leaves the following behind:

- `Provenance\token-limit-input-consumption-<prep>.json` with `schema_version: 2` and status `CLAIMED`;
- `Provenance\token_limit_<attempt>.json` with `schema_version: 3` and status `running`;
- a `.token-limit-locked-snapshot-*` directory, which holds copies of restricted inputs;
- a `.token-limit-locked-staging-<attempt>` directory.

A `CLAIMED` package already blocks replay, whether or not recovery has run.

A run or finalize whose output is already recorded as complete is not undone when only the snapshot workspace cannot be removed afterwards (for example because another program holds a copy open). The output stays, the summary carries `cleanup_required: snapshot_workspace`, and the command prints a warning. Run `--recover-interrupted` to remove the leftover.

## Automatic recovery

To inspect without changing anything:

```powershell
.\.venv\Scripts\python.exe scripts\run_token_limit_experiment.py --inspect-interrupted
```

To recover:

```powershell
.\.venv\Scripts\python.exe scripts\run_token_limit_experiment.py --recover-interrupted
```

Add `--evaluation-root <path>` if the default root is not used.

| Exit code | Meaning |
|---|---|
| 0 | Nothing to do, or recovery completed. |
| 2 | Stopped with an error. Details are omitted. |
| 3 | An operation is active. Nothing was changed. |
| 4 | Manual review is required. |

Recovery acts only while it holds the operation lock. It takes these steps in order, and each step is safe to repeat:

1. Schema 2 `CLAIMED` becomes `FAILED`. It never goes back to `READY`.
2. Schema 3 `running` run and finalize records become `failed` with `interrupted_operation`.
3. A `.token-limit-finalized-*` directory without a complete finalize record that names it gets an `INVALID_OUTPUT` marker and is reported as `unverified_finalize_output`. It is never deleted or trusted.
4. It removes plain `.token-limit-locked-snapshot-*`, `.token-limit-locked-staging-*` and `.token-limit-retired-inputs-*` directories. Anything that is, or contains, a link or reparse point is never traversed or removed.
5. It writes `Provenance\token-limit-recovery-<id>.json`.

## Leftovers of runners without the operation lock

Runners from before commit `17faa33` did not hold the operation lock. The runner in `17faa33` held it but wrote schema 1 records. Their leftovers look the same: both wrote schema 1 records and used the old directory prefixes. A leftover cannot be attributed to one of them, so the lock cannot prove that its process has ended.

If recovery ran while such a run was alive, it could:

- set the claim to `FAILED`, after which the old run could overwrite it with `CONSUMED` from its in-memory copy;
- delete the staging directory from under the live run;
- rewrite a `running` record that the old run then overwrites again.

Single use would still hold, because the package never becomes `READY` again. The live run, however, could lose data and leave inconsistent records.

The new runner recognizes these leftovers and never changes them. It reports them as `manual_review_required`:

| Leftover | Reported as |
|---|---|
| `.token-limit-snapshot-*` and `.token-limit-run-staging-*` directories (old prefixes) | `legacy_snapshot_workspace`, `legacy_run_staging` |
| A schema 1 consumption record with `CLAIMED` | `legacy_consumption_record` |
| A `running` run or finalize record of schema 1 or 2 (written before artifact manifests) | `legacy_operation_record` |

Schema 1 records in a final state (`CONSUMED`, `FAILED`, `complete`, `failed`) need no action. A `complete` schema 1 or 2 run record can never be finalized, because it has no artifact manifest.

**Manual procedure for legacy items.** No real token-limit run has been made yet, so none of these items is expected.

1. Make sure no old runner process is alive:

   ```powershell
   Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'run_token_limit_experiment' }
   ```

   Rebooting also guarantees it.
2. Remove a legacy directory only after you have checked that nothing inside it is a junction or link (`Get-ChildItem -Recurse -Force -Attributes ReparsePoint`). Keep it inside `Restricted`.
3. Never edit a legacy claim back to `READY`. Keep legacy records for audit. A new Prepare is always required.

## Re-Prepare: retiring a finished package

Prepare refuses to run while `Restricted\Inputs` exists (`INPUTS_TARGET_ALREADY_EXISTS`):

- It publishes atomically by renaming its staging directory to `Inputs`, and a rename cannot replace an existing directory.
- Overwriting would mix two packages.
- Overwriting would destroy the inputs of a package that might still be running or awaiting finalize.

To retire a finished package:

```powershell
.\.venv\Scripts\python.exe scripts\run_token_limit_experiment.py --retire-inputs
```

Retirement runs only while it holds both the operation lock and the preparation lock, so no run, finalize, recovery or Prepare is active.

Before anything is removed, provenance must describe exactly the package in `Inputs`:

- the package's READY record must exist, be a valid READY record for that preparation id, and name the SHA-256 of the manifest in `Inputs`;
- an existing consumption record must be valid for that preparation id and name the same manifest SHA-256. This applies to schema 1 records too.

A missing, malformed or mismatched record stops retirement with `requires_manual_review` (`preparation_record_mismatch` or `consumption_record_invalid`), and nothing is changed. It then decides by package state:

| Package state | Result |
|---|---|
| `CONSUMED` or `FAILED` | `Inputs` is renamed to `.token-limit-retired-inputs-<prep>` and removed. |
| `CLAIMED` | Refused. Run `--recover-interrupted` first. |
| Schema 1 `CLAIMED` | Manual review; see the legacy procedure. |
| Never claimed (`READY`, unused) | Refused, unless `--include-unused` is given. In that case the package is first recorded as `FAILED` with an exclusive create, so it can never run, even if its `Inputs` is restored from a backup. |
| Invalid record, unidentified `Inputs`, or a link or junction inside `Inputs` | Manual review. Nothing is changed. |

Retirement never removes anything under `Provenance` or any published output. It writes `Provenance\token-limit-input-retirement-<prep>-<id>.json` with `record_type: token_limit_input_retirement`, `schema_version: 2` (written only by lock-aware runners) and the manifest SHA-256. Recovery never reads these records as consumption or run records.

If the removal fails, the renamed directory is marked `INVALID_STAGING`. `--recover-interrupted` removes it later. `Inputs` is already gone at that point, so Prepare can run.

Finalize needs the package's `Inputs`. Retire a package only after any finalize you want to run.

| Exit code | Meaning |
|---|---|
| 0 | Retired, or there was no `Inputs`. |
| 3 | An operation or a Prepare is active. |
| 4 | Refused, or manual review is required. |

## Code integrity

Prepare records `code_sha256` for every file in `CODE_INTEGRITY_FILES` in the runner:

- the preparer;
- the runner;
- the retry runner;
- every project module the runner imports, such as the prompts, client, analyzer, schemas, privacy, evidence extraction and log parser.

The preparer computes these hashes by importing the runner's own `current_code_hashes()`, so there is one list and one digest.

The runner's gate applies these checks before any claim, snapshot use or model call. They apply to finalize too.

- The manifest's file set must equal the list exactly.
- Every hash must equal the hash of the code that is about to run. Otherwise the gate fails with `Prepared code does not match the token-limit code that would run.`
- Paths are derived only from the runner's own repository location, never from the manifest or the working directory.
- A module that is already loaded is identified by the file it was loaded from. A module that is not loaded yet is located with the standard path finder, level by level, without running any package `__init__` or module body. Either must be the expected file in this repository; a shadowing copy elsewhere is rejected.
- Modules that are not loaded yet are imported only after every hash has matched, and each is checked again after import to have come from the expected file. A changed analyzer, client, prompt or evidence module therefore never runs, not even its module-level code.
- The digest normalizes CRLF to LF, so checkouts of the same commit with different `core.autocrlf` settings are accepted. Any other byte change is rejected.

**Trust boundary.** The runner itself and the modules it imports at start-up (`scripts/retry_failed_week3_llm_blocks.py`, `src/__init__.py` and `src/privacy.py`) have already run when the check executes. A change to them is still detected and refused before any claim or model call, but their module-level code cannot be held back by a check inside the same process. Holding them back as well would need a separate launcher that hashes before starting Python, which is a larger architectural change.

Consequences:

- After any change to these files, an existing READY package cannot run. Retire it with `--retire-inputs --include-unused` and run Prepare again.
- Prepare and run must use the same commit. Run both from `main` after the PRs are merged.
- Uncommitted edits to a listed file count too (for example `src/llm/__init__.py`). Before Prepare, `git status --short` should show none of the listed files as modified; otherwise committing or reverting that edit later makes the package unusable.

Limits:

- Third-party packages in `.venv` are not hashed.
- Bytecode caches are not checked separately.
- A file changed between the check and its later import, or changed and restored around the check, would not be noticed.

All three need write access to the repository or the virtual environment, which is outside this control's threat model.

## Run outputs and finalize

### What a run publishes

A successful run publishes `Restricted\<output>\` once, by renaming its staging directory. It contains exactly the fixed allowlist:

- `experiment_results.json`, `experiment_results.csv`, `comparison_512_vs_1024.csv`, `experiment_summary.json` and `experiment_report.md`;
- with `--store-raw-responses`, `raw_responses\<attempt>.json` records.

Before the rename, the runner hashes every file. After the rename, it checks the published copy against those hashes. Only then does it mark its run record `complete`. The record (`schema_version: 3`) carries the manifest in its `artifacts` field:

| Field | Meaning |
|---|---|
| `schema_version` | Artifact manifest schema, `1`. |
| `role` | `source`. |
| `directory` | The output name; it must equal the CONSUMED record's `output_name`. |
| `files` | Relative path → SHA-256, for exactly the files above. |

The record's own `attempt_id` ties the manifest to the run attempt. A failed or running record has `artifacts: null`.

These files are the run's **source artifacts**. No token-limit operation writes them afterwards.

### What finalize checks

Finalize holds the operation lock and passes the same provenance gate as a run, with the consumption and run records in the locked snapshot. Before anything is derived:

1. The CONSUMED record and the complete run record must match the verified preparation and input hashes.
2. The run record must carry a valid source manifest for exactly this output directory. Records without one, including every schema 2 record written before manifests existed, are rejected.
3. The output directory must hold exactly the manifest's files: no missing file, no added file, marker or subdirectory, no link or junction.
4. Every file is read once, within its size limit, and its SHA-256 must equal the manifest. Finalize parses only these verified bytes, so a file changed after the check cannot reach the derivation.

Any failure stops finalize with `source_artifact_mismatch` (or the gate's own reason). No source file is written, and no derived output is published.

### What finalize publishes

Derived outputs are written to `.token-limit-locked-staging-<finalize attempt>`. After the sources are checked once more, the staging directory is renamed to `Restricted\.token-limit-finalized-<finalize attempt>\`. Its copy is then checked against its own manifest, and the finalize record is marked `complete` with:

- a `derived` manifest of the five files;
- `source_attempt_id`, which names the run;
- `source_artifacts_sha256`, a digest of the run's source manifest.

To check a finalized directory later:

```powershell
.\.venv\Scripts\python.exe -c "from pathlib import Path; from scripts.run_token_limit_experiment import verify_finalized_output as v; print(v(Path(r'<Restricted>\.token-limit-finalized-<id>'), restricted_root=Path(r'<Restricted>')))"
```

The check reads only; it writes nothing. It does not trust what the finalize record says about its source and proves the chain again from the files on disk now:

1. The finalize record is complete and is a single-link regular file. The derived files match its manifest exactly.
2. The source run record named by `source_attempt_id` still exists as a single-link regular file. It is the complete schema 3 `run` record of the same preparation, manifest and input hashes, and it carries a valid source manifest.
3. The digest of that source manifest equals the derived manifest's `source_artifacts_sha256`.
4. The preparation's consumption record is still `CONSUMED` by that run, for that output directory.
5. The source output directory still holds exactly the source manifest's files and bytes.

A deleted, failed, rewritten or hard-linked record, a changed consumption record, or a changed source file makes the check fail.

### Repeating finalize

Finalize may run any number of times for a CONSUMED package while its `Inputs` exist. Every run has its own attempt, provenance record and `.token-limit-finalized-<attempt>` directory. Earlier derived outputs are never overwritten and never used as input; every finalize derives again from the verified source artifacts.

### Interrupted finalize

| Interrupted | Left behind | Recovery |
|---|---|---|
| Before publish | A `running` finalize record and a `.token-limit-locked-staging-*` directory | Marks the record `failed` and removes the staging directory. |
| After publish, before `complete` | A `running` finalize record and an untrusted `.token-limit-finalized-*` directory | Marks the record `failed`, marks the directory `INVALID_OUTPUT` and reports it for review. |

In both cases the source artifacts are untouched, and finalize can run again.

### Limits

- The manifests make changes detectable. They do not prevent them. Someone who can write `Restricted\Provenance` can change a result file and its manifest hash together. Nothing in a single-machine store can stop that; the NTFS DACLs on `Provenance` are the control for that case. The derived output then records a different `source_artifacts_sha256` than the original run, but only a copy of the original record kept elsewhere can reveal it.
- Source artifacts are not made read-only on disk. Their integrity rests on the manifest check, not on file attributes.

## Manual review reference

| Kind and outcome | Action |
|---|---|
| `snapshot_workspace`, `run_staging` or `retired_inputs` with `manual_review_required` | The entry is, or contains, a link or junction. Remove only the link itself, for example `[IO.Directory]::Delete(<junction>)`, never through it. Then run recovery again. |
| Any directory with `cleanup_failed` | Find the cause: antivirus, an open handle or ACLs. Run recovery again. Do not move the directory out of `Restricted`. |
| `consumption_record` with `manual_review_required` | Treat the package as spent. Keep the file and never edit it to `READY`. Run a new Prepare. |
| `consumption_record` or `operation_record` with `update_failed` | Fix the storage issue and run recovery again. |
| `unverified_output` with `manual_review_required` | The process ended after publishing but before `CONSUMED` was recorded. The output has an `INVALID_OUTPUT` marker and can never be finalized. Review it, then archive or delete it inside `Restricted`. |
| `unverified_finalize_output` with `manual_review_required` | A finalize ended after publishing its directory but before its record became `complete`. Nothing vouches for the directory and `verify_finalized_output` rejects it. The source artifacts are unaffected: run finalize again, then archive or delete the marked directory inside `Restricted`. |
| `legacy_*` | Follow "Leftovers of runners without the operation lock" above. |
