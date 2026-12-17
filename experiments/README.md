# Baseline experiment artifacts

This directory contains reproducibility metadata and aggregate results for the
HDFS full-dataset baseline experiments.

## Multi-seed evaluation

The five-seed evaluation uses seeds **11, 22, 33, 44, 55**. Each run uses:

- 575,061 labeled blocks and 45 features
- 60% training, 20% validation, 20% test split
- 345,036 training blocks, 115,012 validation blocks, 115,013 test blocks
- Metrics reported from each run's held-out test split

The aggregate table is at `summary/multi_seed_results.csv`. It contains the
mean and sample standard deviation (ddof=1) for precision, recall, F1-score,
and test inference time per block.

Regenerate the table locally from the original per-seed JSON files:

```powershell
python scripts/summarize_multiseed.py
```

The script expects the original run files at
`experiments/baseline_seed_<seed>/metrics.json`.

## Artifact policy

- Keep compact metrics JSON files and aggregate tables under version control.
- Keep large prediction CSVs and serialized model files in a separate experiment
  archive or managed artifact storage unless there is a specific reason to
  version them.
- The initial `baseline` run (seed 42) and `threshold_tuning` run are separate
  experiments; they are not included in the five-seed aggregate.

## Data split and parser scope

The five-seed baseline is a full-corpus parser baseline.

- **Dataset size:** 575,061 is the total number of labeled HDFS blocks, not the
  number of test predictions.
- **Split:** for each seed, 345,036 training, 115,012 validation and 115,013 test
  blocks. The split is a block-level stratified random split. It is not a
  temporal split or a host-based split.
- **Parser scope:** in this 45-feature baseline, the Drain3 parser was fitted on
  the full dataset before feature generation (full-corpus / transductive parser).
- **Training protocol:** the classifier was trained on the training split only.
  The decision threshold was selected on the validation split, and the reported
  metrics were calculated on the held-out test split.
- **Feature repetition limitation:** in the Seed 11 split of this 45-feature
  baseline, 114,955 of 115,013 test blocks (99.95%) have feature vectors that
  also occur in the training data. This limits how strongly the results can be
  read as evidence of generalization to unseen feature patterns. This finding
  applies to the 45-feature baseline only and must not be generalized to the
  47-feature train-only experiment.
- **Verification scope:** `reports/model_evaluation/split_audit.json` reports PASS
  for all five seeds. The report was inspected; its checks were not independently
  recomputed. Seed 11 was additionally reconstructed and checked for block
  overlap.
- **Comparability:** these results must not be compared directly with the
  47-feature train-only Seed 11 experiment, where the Drain3 parser was fitted
  exclusively on training data.
