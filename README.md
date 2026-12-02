# RefLab-103: refrigerator energy-test dataset and benchmark

Code for the paper *A Two-Year IEC 62552-3 Laboratory Dataset of Household Refrigerator Energy Tests and an Uncertainty-Aware Benchmark of Deep and Physics-Informed Models for Energy-Label Estimation* (Heikal, Senussi and Kang).

**Dataset:** *RefLab-103: IEC 62552-3 Laboratory Energy-Test Recordings of 103 Household Refrigerators with ES 3794/2023 Energy-Label Annotations*, IEEE DataPort, DOI [10.21227/d8m4-8375](https://dx.doi.org/10.21227/d8m4-8375). The data are **not** stored in this repository. Download them from DataPort; [`DATASET.md`](DATASET.md) describes the file format.

The repository reproduces every number in the paper:

- the 20-backbone benchmark;
- the transparent physical and statistical baselines;
- the physics-informed hybrids;
- the 2³ training-stack ablation;
- the channel ablation;
- the checkpoint-selection check;
- the Autoformer diagnosis;
- the refrigerator-level bootstrap statistics.

## Contents

```
src/
  main.py              dataset reader (Configuration.json, Label_GT.json, Recoerd_data.csv), plotting CLI
  dataset.py           6-channel windows (W=360 rows = 6 h, stride 90 = 1.5 h), per-fold normalisation
  model.py             the 20 backbones with a shared ordinal (CORN) head and a 2-target regression head
  augment.py           jitter / scaling / time warp / window warp, MixUp, CORN loss
  hybrid.py            physics model (IEE ridge model, mean power x 24 h) and the residual / features hybrids
  train.py             one 5-fold CV run (inner split for early stopping, OOF predictions, timing, params)
  ablation.py          experiment families: stack (2^3 factorial), channels, protocol, hybrid
  baselines.py         majority, flag-only, LR / RF / GBM on physical features, physical energy and IEE models
  make_folds.py        unit-level, class-stratified (optionally grouped) repeated folds
  stats.py             refrigerator-level bootstrap CIs, per-class metrics, confusion matrices, paired tests (Holm)
  collect_results.py   merges per-model outputs and writes results/RESULTS.md
  test.py              predict one unit with saved fold checkpoints
scripts/
  run_all_experiments.sh   every run of the paper, resumable, one log per job
  plot_signals_figure.py   the paper's signal figure (time in hours, units on every axis)
results/
  RESULTS.md           all tables of the paper run (CIs, per-class metrics, confusion matrices, paired tests)
  logs/                job status and software environment of that run
docs/paper_tables/     LaTeX tables generated from RESULTS.md
```

## Installation

Python 3.10 or later. A CUDA GPU is recommended for the full benchmark, though the code also runs on a CPU.

```bash
git clone https://github.com/<account>/refrigerator-energy-benchmark.git
cd refrigerator-energy-benchmark
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # install the torch build for your CUDA first if needed
```

## Quick start

```bash
export REFRIG_DATASET=/path/to/DataSet          # folder with one sub-folder per unit + cv_folds.csv
cd src
python main.py plot --sample 1 --dataset "$REFRIG_DATASET" --no-show
python make_folds.py --dataset "$REFRIG_DATASET" --out-dir ../runs/folds --repeats 3
python baselines.py --dataset "$REFRIG_DATASET" --folds-file ../runs/folds/folds_r0.csv \
       --window-rows 360 --thresholds 50 60 70 80 90 --oof-out ../runs/oof_baselines.csv
python train.py --dataset "$REFRIG_DATASET" --folds-file ../runs/folds/folds_r0.csv --model lstm \
       --augment --mixup-alpha 0.3 --cls-loss corn --seed 13 --oof-out ../runs/oof_lstm.csv
python stats.py ../runs/oof_lstm.csv ../runs/oof_baselines.csv --ref lstm --out-prefix ../runs/stats/
```

Add `--hybrid features` or `--hybrid residual` to `train.py` for the physics-informed hybrids. Add `--autoformer-keep-trend` for the Autoformer diagnosis.

## Reproducing the paper

```bash
DATA=/path/to/DataSet bash scripts/run_all_experiments.sh
```

The run uses 3 partition repeats × 5 seeds (13, 21, 42, 123, 2025) × 5 folds per configuration.

- **Duration:** about 1.5 days on one RTX 4090, with 3 jobs in parallel.
- **Resumable:** a finished job is skipped when the script is run again.
- **Outputs:** all go to `runs/`. The final tables go to `runs/results/RESULTS.md`, which should match `results/RESULTS.md`.

Protocol details:

- **Folds:** formed per refrigerator and stratified by class.
- **Early stopping and checkpoint selection:** use a class-stratified inner 20 % of the training units. The reported fold is scored once.
- **Fitted on training units only:** normalisation statistics, class weights and all physical quantities.
- **Uncertainty:** class-stratified bootstrap over refrigerators (2,000 resamples). Paired differences are Holm-corrected.

## Main results (from `results/RESULTS.md`)

| Model | Macro-F1 [95 % CI] | IEE MAE (%) | Daily-energy MAE (Wh/day) |
|---|---|---|---|
| Always class A | 0.133 | – | – |
| Informer (best plain network on macro-F1) | 0.418 [0.325, 0.491] | 10.95 | 259 |
| Physics IEE model (6-h windows) | 0.432 [0.344, 0.511] | 9.28 | 214 |
| Scaleformer + physical features | 0.447 [0.345, 0.531] | 8.96 | 206 |
| Mean power × 24 h | – | – | 141 [97, 190] |

## Citation

See [`CITATION.cff`](CITATION.cff). Please cite both the paper and the dataset.

## Licence

The code is released under the MIT licence ([`LICENSE`](LICENSE)). The dataset is distributed under the licence stated on its IEEE DataPort page.
