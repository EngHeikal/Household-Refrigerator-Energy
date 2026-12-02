# Results of the paper run

`RESULTS.md` is the complete output of `scripts/run_all_experiments.sh` (2026-11-29 to 2026-12-01, one RTX 4090).

Before you upload, copy these files from your `revision_runs/` folder into this one, so that others can reproduce the paper's statistics without retraining:

- `folds/folds_r0.csv`, `folds_r1.csv`, `folds_r2.csv`: the exact partitions;
- `*_oof.csv`: per-unit out-of-fold predictions of every model;
- the `stats_*__*` folders: bootstrap CIs, per-class metrics, confusion matrices, paired tests.

Checkpoints (`*.pt`) are large and are not needed to reproduce the tables. Put them in a release asset or on Zenodo if you want to share them.
