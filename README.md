# LogPilot AI

AI-powered HDFS log anomaly detection and analysis assistant.

## Project scope

LogPilot AI groups HDFS log lines by block ID, parses log messages into event templates with Drain3, creates block-level feature vectors, detects anomalous blocks with classical machine-learning models, and uses a local LLM to explain selected anomalous blocks.

The HDFS ground-truth labels are block-level and binary (Normal / Anomaly). They do **not** identify a root cause. Generated explanations are therefore *possible causes supported by the log evidence*, not verified diagnoses.

## Repository structure

```text
.github/
  workflows/        # tests.yml, owner-sid-verification.yml (GitHub Actions)
  scripts/          # helpers used by the workflows (Pester runner, JUnit checks)
.streamlit/
  config.toml       # loopback-only address and the 2 GiB upload limit
configs/
  drain3_train_only.ini   # Drain3 settings used by the train-only experiments
docs/
  token_limit_recovery.md # operating notes for the token-limit experiment tooling
experiments/
  README.md         # experiment protocol and artifact policy
  summary/          # compact aggregate results (multi_seed_results.csv)
reports/
  model_evaluation/ # train-only Drain3 experiment report and manifest
scripts/            # command-line tools (see "Scripts" below)
src/
  app/              # Streamlit application
  feature_extraction/
  inference/        # model bundle loader and predictor (has its own README)
  llm/              # Ollama client, prompts, schemas, analyzer
  models/           # baseline models (Isolation Forest, Logistic Regression)
  preprocessing/    # log parser, full-dataset pipeline, label merger
  privacy.py        # evidence redaction (aliases, fail-closed checks)
tests/              # pytest suite (tests/llm/ also holds a Pester suite)
requirements.txt
```

Generated or local-only directories are not committed: `data/raw/`, `data/processed/`, `data/samples/`, `model_artifacts/`, and the per-run outputs under `experiments/` (see `.gitignore`).

## Data source and licenses

- **Dataset:** the HDFS_v1 logs and block labels distributed through Loghub. Place the files under `data/raw/HDFS/`; they are not part of this repository.
- **Dataset license and citation terms: not verified.** This project has not confirmed the dataset's license or required citation from its original source. Check the original source before redistributing the data or any derived data, and add the correct attribution here.
- **Software license: not yet chosen.** The repository has no `LICENSE` file, so no license is granted by default. The project owner has to decide this.

## Local setup (Windows PowerShell)

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, run this in the current terminal session only, then activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Verify the environment:

```powershell
python -c "import numpy, pandas, sklearn, drain3, streamlit; print('Environment OK')"
```

## Run the tests

```powershell
python -m pytest tests -q -rs
```

- The suite is meant to finish with no failures. `-rs` prints the reason for every skipped test.
- Some tests depend on the machine and are skipped when it cannot support them: PowerShell 7 (`pwsh`) not installed, symbolic links that need elevated privileges, and NTFS owner changes that need `SeRestorePrivilege`. The GitHub Actions workflow `tests.yml` runs these Windows-specific tests on a Windows runner.
- Five tests are **strict `xfail`**: known redaction limitations that are documented and not fixed (see "Known limitations"). A strict xfail turns into a failure if the limitation is fixed without updating the test, so it cannot silently change.
- Run the tests from the repository root with `tests` as the target; the project suite lives under `tests/`. Which tests run can differ between a clean clone and a working copy that contains extra local files.

### Pester tests (PowerShell, separate from pytest)

`tests/llm/test_prepare_token_limit_inputs.ps1` is **not** a pytest file, so `python -m pytest` does not run it. It is a Pester 3.4.0 test file for `scripts/prepare_token_limit_inputs.ps1` and must run under Windows PowerShell 5.1. From the repository root:

```powershell
.\.github\scripts\run_pester_3_4_0.ps1
```

The runner refuses to start under any other PowerShell host. If Pester 3.4.0 is missing it installs that exact version for the current user, and it writes `pester-results.xml` to the current directory. In GitHub Actions the same script runs in the `windows-security` job of `tests.yml` (step "Pester 3.4.0 (Windows PowerShell 5.1)") and, with extra required-test arguments, in `owner-sid-verification.yml`.

## Full HDFS_v1 preprocessing (memory-bounded)

Keep the raw HDFS_v1 files under `data/raw/HDFS/`. Do not commit the downloaded
dataset. The full-log pipeline keeps one Drain3 miner alive for the complete
file and stores block/event counts in a temporary SQLite database instead of
holding all parsed log lines in RAM.

Run from the repository root in the activated virtual environment:

```powershell
python -m src.preprocessing.full_dataset data/raw/HDFS/HDFS.log
```

Default outputs:

- `data/processed/hdfs_full_block_features.csv`: one row per block and one
  count column per Drain3 event cluster.
- `data/processed/hdfs_full_event_templates.csv`: event IDs and their latest
  mined templates.
- `data/processed/.hdfs_feature_work.sqlite3`: temporary work database,
  removed after successful export.

Then merge the official block-level ground-truth labels:

```powershell
python -m src.preprocessing.label_merger data/processed/hdfs_full_block_features.csv data/raw/HDFS/preprocessed/anomaly_label.csv --output data/processed/hdfs_full_labeled.csv
```

The parser reports processed lines, lines containing block IDs, unique blocks,
unique event clusters, and the total feature count. It prints progress every
500,000 non-empty lines by default. Adjust `--batch-size` or
`--progress-every` if needed.

The Loghub-provided `Event_occurrence_matrix.csv` is a reference artifact,
not the output of our Drain3 parser. Its E1-E29 identifiers must not be assumed
to match Drain3 cluster IDs. Use it for a separate reference comparison.

## Train the models and build the Streamlit model bundle

The application uses the Seed 11 train-only Drain3 + Logistic Regression model. The bundle is generated locally and is never committed. Building it needs these local inputs:

1. `data/processed/hdfs_full_labeled.csv` (from the preprocessing steps above) and the raw `data/raw/HDFS/HDFS.log`.
2. The completed Seed 11 train-only experiment in `experiments/train_only_drain3/seed_11/` (it must contain `baseline_models.joblib`, `metrics.json`, `drain3_templates.json` and `experiment_report.json`).

Create the experiment, then export the bundle. Each seed needs two full passes over `HDFS.log`, so the first step is slow:

```powershell
python -m scripts.run_train_only_drain3 --seeds 11
python -m scripts.export_inference_bundle
```

The exporter rebuilds the Drain3 parser state from training-block lines only, does not retrain the classifier, and stops if the rebuilt templates differ from the Seed 11 experiment. The result is written to `model_artifacts/seed_11/`. See `src/inference/README.md` for details and the optional smoke test (`python -m scripts.smoke_test_inference`, which needs a local sample log you provide).

## Set up the local LLM (Ollama)

LLM explanations are optional. Without Ollama, anomaly detection and the rest of the dashboard keep working.

1. Install Ollama for Windows from its official site (https://ollama.com).
2. Download the model used by the application:

   ```powershell
   ollama pull qwen3:4b
   ```

3. Make sure the Ollama service is running. The Windows app normally starts it; otherwise start it in a separate terminal:

   ```powershell
   ollama serve
   ```

4. Optionally check that the local endpoint answers:

   ```powershell
   Invoke-RestMethod http://localhost:11434/api/tags
   ```

The application is fixed to `http://localhost:11434` and the model `qwen3:4b` (300 s request timeout, 4096-token context, 512 generated tokens). Safeguards in the client code: it accepts only a loopback base URL (`localhost`, `127.0.0.1` or `::1`), it does not use proxies configured in the environment or the system, and it does not follow HTTP redirects. These checks keep the application from sending prompts to a remote address, but they are not an absolute privacy guarantee on their own: they do not control what the local Ollama service, the operating system or other software on the machine does with the data, and they do not replace redaction (see below) or your own review.

## Run the Streamlit application

```powershell
streamlit run src/app/streamlit_app.py
```

Start it from the repository root so `.streamlit/config.toml` is applied. Open the local URL shown in the terminal and upload an HDFS `.log` or `.txt` file, then select **Logları analiz et**. The dashboard uses a dark theme. The left panel holds the logo, the file picker and **Logları analiz et**; after an analysis it also holds a two-item menu (**Anomaliler**, **Genel bakış**), the CSV downloads of the anomalies and of all blocks, and **Sonuçları temizle**. Above both views, summary cards show the anomalous, normal and analyzed block counts, the anomaly rate and the number of lines read.

**Anomaliler** shows:

- on the left, the list of anomalous blocks with their scores; a search box for block IDs appears when there are more than 10;
- on the right, the selected block: its score, a **Bu bloğu açıkla** button and its **redacted** log lines (up to 100). For files over 50 MB the lines are read when you select **Blok loglarını göster**;
- the button asks the local model for a structured explanation of that block: possible causes, recommended checks, limitations and a conservative confidence level. The log lines the explanation relies on are highlighted in yellow.

**Genel bakış** shows the score distribution, file line counts and model information, including the decision threshold. The selected block is kept when you switch between the two views.

The anomaly list and the CSV downloads show the original block IDs from the uploaded file. The evidence view and the LLM prompt use redacted aliases (below).

The dashboard has no authentication, so `.streamlit/config.toml` binds it to `127.0.0.1`. The model bundle is always loaded from `model_artifacts/seed_11/`; the interface does not accept a model path, because loading a model file can execute code.

### Large uploads and resources

Large uploads are enabled through `.streamlit/config.toml` (2 GiB limit). After
Streamlit receives a file, the app stages it to a temporary disk file in 8 MiB
chunks and reads log lines from disk. This avoids creating another full-size
in-memory copy and removes the temporary file after each operation. Streamlit's
upload widget itself still buffers the uploaded file in server memory, so this
is not a fully streaming browser-to-disk upload. Ensure the machine has
sufficient RAM and free space on its temporary drive (at least the upload size;
additional room is recommended) before analyzing a 1.5 GB log. The app processes
the staged file line by line and extracts bounded evidence only for a selected block.

The 2 GiB value is a configured limit. Uploading a full-size (about 1.5 GB) log has not been verified end to end in this project, and no run time or memory figure is claimed here.

## How the LLM explanation works

- **Scope:** only the selected anomalous block is explained, with at most 100 of its log lines. The whole log file is never sent.
- **Redacted evidence only:** the evidence is redacted *before* it reaches the model. Block IDs become `BLOCK_001`, IP addresses `IP_001`, user names `USER_001`, path segments `PATHSEG_001` and host or other dotted names `IDENTIFIER_001`. Recognized forms include `ugi=`, `perm=owner:group:...`, `owner=`, JSON `ugi` fields, `/user/<name>` and `/home/<name>` paths, `name@localhost`, and logins in `ssh`/`scp`/`sftp`/`rsync` commands.
- **Consistent aliases:** within one explanation request, the same original value always gets the same alias, across lines and across forms (for example the same user in `ugi=`, `perm=` and `owner=`).
- **Model output is redacted too:** the model's answer goes through the same alias table before it is shown or stored, so a value the model repeats is masked with the same alias.
- **Fail-closed:** if a line contains something the redactor cannot handle safely (for example an e-mail address, a Windows or UNC path, a credential-like assignment such as `password=...`, or an `Authorization`/`Bearer`/`Basic` header), redaction stops with a generic error. No evidence is sent to the model and the interface shows a generic message instead of the log lines.
- **Trusted evidence only:** the application calls the analyzer through `explain_redacted_block`, which accepts only evidence objects created by the redactor and rejects anything else. (The lower-level `explain_block` method accepts lines as given and is not used by the application.)
- **The LLM never changes the classifier result.** The prediction and anomaly score come from the Logistic Regression model and are displayed unchanged; the explanation is an optional layer on top.
- Redaction is pattern-based and best effort. It is not a guarantee that no sensitive information remains (see "Known limitations").

## Model evaluation

All figures are for the anomalous class on held-out test blocks; accuracy is not used. The dataset has 575,061 labeled blocks (558,223 Normal, 16,838 Anomaly).

| Experiment | Split | Logistic Regression | Isolation Forest (F1) |
|---|---|---|---|
| Train-only Drain3, 5 seeds (11, 22, 33, 44, 55) | random, stratified, 60/20/20 by block (115,013 test blocks) | precision 0.9830, recall 0.9987, **F1 0.9907 ± 0.0061** | 0.6850 ± 0.0042 |
| Strict temporal, train-only Drain3, 5 seeds | chronological by block start time, 50/25/25 (143,775 test blocks; 109,127 boundary-crossing blocks excluded) | precision 0.868, recall 0.981, **F1 0.921** (identical in all five seeds, SD 0.0) | 0.783 ± 0.151 |

Values are mean ± sample standard deviation (ddof = 1). Sources: `reports/model_evaluation/TRAIN_ONLY_DRAIN3_EXPERIMENT_REPORT.md` and `experiments/summary/multi_seed_results.csv` (random-split results); the strict temporal results come from local experiment outputs (see below).

**The two experiments are not directly equivalent.** They use different splits, different test sets (115,013 versus 143,775 blocks) and different training populations, and the temporal split drops 109,127 blocks that cross a cutoff. Do not read the difference between 0.9907 and 0.921 as a like-for-like loss; the temporal experiment is the stricter estimate of performance on later data, and the random-split figure should be read with the caveats below.

Other points to keep in mind:

- The earlier 45-feature baseline (`experiments/README.md`) used a Drain3 parser fitted on the full corpus. In its Seed 11 split, 99.95% of test blocks have a feature vector that also occurs in the training data. That finding applies to the 45-feature baseline only.
- The strict temporal experiment's scripts and outputs are currently local working files and are **not** part of this repository snapshot, so those numbers cannot be reproduced from the committed code alone.
- The app's bundle is the Seed 11 train-only model (threshold 0.9155). Its test counts on the random split were 3,361 true positives, 25 false positives, 7 false negatives and 111,620 true negatives.
- Split audits report block-level separation. They do not prove the absence of every possible leakage path.

## Known limitations

- **Labels:** HDFS labels say only whether a block is Normal or Anomaly. They cannot confirm any explanation of *why*.
- **LLM reliability:** with the fixed 512-token output limit, a local evaluation of 20 anomalous blocks passed validation for 10 in the first round and 17 after one retry; the rest were cut off before valid JSON. When that happens the interface shows a generic error. Anomaly detection is unaffected. LLM explanations are hypotheses and need human review.
- **Redaction limits (documented, not fixed):**
  - A host name without a dot (for example `datanode17`) cannot be told apart from an ordinary word and is not masked.
  - A share on a one-character UNC server name is not treated as a UNC path.
  - `name@host` outside an explicit `ssh`/`scp`/`sftp`/`rsync` command is left alone, and a host made only of hex digits is treated as a Java object reference.
  - The generic JSON fields `user` and `username` and the `user=` form are not masked.
- **Five known defects, kept as strict `xfail` tests** (`tests/test_hdfs_redaction_compatibility.py`):
  - three false positives (harmless text is masked or rejected): `basic authentication` followed by more text, `bearer` used as an ordinary word, and configuration keys with suffixes the redactor does not recognize;
  - two false negatives (sensitive text is not masked): a path with a single segment, and a path that contains a space.
- **Random split:** the main evaluation split is random by block. It is not a temporal or host-based split. Host-level independence has not been evaluated.
- **Windows focus:** the security tooling (NTFS ACL checks, Windows PowerShell 5.1 scripts) targets Windows. Some of its tests are skipped on machines without the required privileges.
- **Demo input and sample logs:** a log made by sampling individual lines contains only one or a few lines for most blocks. With the 2,000-line sample used during development, nearly every block was scored as an anomaly with a score of exactly or almost 1.0000, because very short blocks resemble anomalous ones in the training data. Such files are misleading for demos; use whole blocks (see "Demo input").

## Demo input

`data/samples/` is git-ignored, so no sample or demo log is committed. The repository contains **no script that creates a demo log**; existing scripts do not cover this, and the demo file used during development was built by hand. To make a meaningful demo file:

1. Pick the block IDs you want from a prediction output (a mix of Normal and Anomaly blocks).
2. Read `data/raw/HDFS/HDFS.log` once and keep **every** line of each chosen block, in the original order and unchanged. Identify a line's block with the same rule the application uses (`HDFSLogParser.extract_block_id` in `src/preprocessing/log_parser.py`).
3. Save the lines as UTF-8 under `data/samples/` and upload that file.

Keeping whole blocks matters: the classifier is built from block-level event counts. Because the raw log contains real block IDs, do not commit demo files or lists of selected IDs.

## Scripts

| Script | Purpose |
|---|---|
| `python -m scripts.run_train_only_drain3` | train-only Drain3 experiment (per seed, two passes over `HDFS.log`) |
| `python -m scripts.export_inference_bundle` | build `model_artifacts/seed_11/` for the Streamlit app |
| `python -m scripts.smoke_test_inference` | score a small local log with the exported bundle |
| `python scripts/summarize_multiseed.py` | aggregate five-seed baseline metrics |
| `python scripts/audit_splits.py`, `scripts/audit_train_only_drain3.py`, `scripts/audit_dataset_leakage.py` | split and leakage audits (usage is described at the top of each script) |
| `python scripts/record_train_only_drain3.py` | write a reproducibility manifest for train-only runs |
| `scripts/retry_failed_week3_llm_blocks.py`, `scripts/run_token_limit_experiment.py`, `scripts/prepare_token_limit_inputs.ps1` | LLM evaluation tooling; see `docs/token_limit_recovery.md` before using. These call a real local model and operate on restricted evidence |

## Development principles

- Work at the HDFS block level, not individual log-line level.
- Split train/test data by block ID to prevent leakage.
- Fit preprocessing transformations on training data only.
- Report precision, recall, and F1 for the anomalous class; do not rely on accuracy alone.
- Send only redacted evidence of one selected anomalous block to the LLM, never the entire log file.
- Do not commit raw datasets, generated datasets, model bundles, experiment outputs with real block IDs, credentials, or virtual environments.
