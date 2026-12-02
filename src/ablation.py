"""Ablation runner for the revision (V7).

Three experiment families, all on identical unit-level folds and seeds:

  --experiment stack     (Reviewer 2 c.5, Reviewer 3 c.5, Reviewer 1 2.4)
      baseline   : weighted cross-entropy, no augmentation, no MixUp
      aug        : + augmentation only
      mixup      : + MixUp only
      corn       : + CORN only
      aug+mixup  : augmentation + MixUp, cross-entropy
      aug+corn   : augmentation + CORN, no MixUp
      mixup+corn : MixUp + CORN, no augmentation
      full       : augmentation + MixUp + CORN  (the paper's stack)
      -> complete 2^3 factorial over {augmentation, MixUp, CORN}

  --experiment channels  (Reviewer 2 c.3/c.4, Reviewer 3 c.2/c.4)
      full stack with: all channels | no Energy | no Power | no Energy & Power |
      no Is Dual | power only (+Is Dual) | + static volumes/defrost |
      physics-consistent augmentation

  --experiment protocol  (Reviewer 3 c.6)
      selection on the reported outer fold (V6) vs on an inner split (V7)

Each run appends per-unit out-of-fold predictions to <out-prefix>_oof.csv
(tag = experiment stage) so that stats.py can give refrigerator-level
bootstrap CIs and paired comparisons; the per-seed summary is also printed.

Usage:
  python ablation.py --experiment stack --models lstm conformer tcn patchtst --seeds 0 1 2 \
         --folds-files folds/folds_r0.csv --out-prefix abl_stack
  python ablation.py --experiment channels --models lstm conformer --seeds 0 1 2 --out-prefix abl_chan
  python stats.py abl_stack_oof.csv --out-prefix stats_stack/
"""

import argparse
import copy
import json
import statistics
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import train as train_mod
from main import DEFAULT_DATASET

FULL = dict(augment=True, mixup_alpha=0.3, cls_loss="corn")
EXPERIMENTS = {
    "stack": [
        ("baseline",  dict(augment=False, mixup_alpha=0.0, cls_loss="ce")),
        ("aug",       dict(augment=True,  mixup_alpha=0.0, cls_loss="ce")),
        ("mixup",     dict(augment=False, mixup_alpha=0.3, cls_loss="ce")),
        ("corn",      dict(augment=False, mixup_alpha=0.0, cls_loss="corn")),
        ("aug+mixup", dict(augment=True,  mixup_alpha=0.3, cls_loss="ce")),
        ("aug+corn",  dict(augment=True,  mixup_alpha=0.0, cls_loss="corn")),
        ("mixup+corn", dict(augment=False, mixup_alpha=0.3, cls_loss="corn")),
        ("full",      dict(FULL)),
    ],
    "channels": [
        ("all",            dict(FULL)),
        ("no_energy",      dict(FULL, drop_channels=["Energy"])),
        ("no_power",       dict(FULL, drop_channels=["Power"])),
        ("no_energy_power", dict(FULL, drop_channels=["Energy", "Power"])),
        ("no_isdual",      dict(FULL, drop_channels=["Is Dual"])),
        ("power_only",     dict(FULL, channels=["Power", "Is Dual"])),
        ("static",         dict(FULL, static=True)),
        ("physics_aug",    dict(FULL, physics_aug=True)),
    ],
    # physics + deep-learning hybrid (hybrid.py); compare with stack:full in main20 and the baselines
    "hybrid": [
        ("residual", dict(FULL, hybrid="residual")),
        ("features", dict(FULL, hybrid="features")),
    ],
    "protocol": [
        ("select_outer_V6", dict(FULL, select_on="outer", es_metric="macro_f1")),
        ("select_inner_f1", dict(FULL, select_on="inner", es_metric="macro_f1")),
        ("select_inner_loss", dict(FULL, select_on="inner", es_metric="loss")),
    ],
}
METRICS = ["macro_f1", "accuracy", "balanced_accuracy", "mean_abs_class_error", "iee_r2", "energy_r2",
           "iee_mae", "energy_mae", "iee_rmse", "energy_rmse", "train_time_s_per_fold", "n_params"]


def mean_std(values):
    if len(values) == 1:
        return values[0], 0.0
    return statistics.mean(values), statistics.pstdev(values)


def main():
    p = argparse.ArgumentParser(description="V7 ablations")
    p.add_argument("--experiment", choices=sorted(EXPERIMENTS), default="stack")
    p.add_argument("--dataset", default=str(DEFAULT_DATASET))
    p.add_argument("--models", nargs="+", default=["lstm"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--folds-files", nargs="+", default=[None],
                   help="one or more fold CSVs (repeated CV); default = folds in cv_folds.csv")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--window", type=int, default=360)
    p.add_argument("--stride", type=int, default=90)
    p.add_argument("--reg-loss-weight", type=float, default=1.0)
    p.add_argument("--stages", nargs="+", default=None, help="subset of stage names")
    p.add_argument("--select-on", default="inner")
    p.add_argument("--es-metric", default="loss")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--out-prefix", default="ablation")
    args = p.parse_args()
    if args.quick:
        args.epochs = 8

    stages = [s for s in EXPERIMENTS[args.experiment] if args.stages is None or s[0] in args.stages]
    oof_path = f"{args.out_prefix}_oof.csv"
    results = {}
    for model in args.models:
        results[model] = {}
        for stage, ov in stages:
            per = {m: [] for m in METRICS}
            for r, ff in enumerate(args.folds_files):
                for seed in args.seeds:
                    a = SimpleNamespace(
                        dataset=args.dataset, model=model, seed=seed, window=args.window, stride=args.stride,
                        epochs=args.epochs, patience=args.patience, batch_size=args.batch_size, lr=args.lr,
                        reg_loss_weight=args.reg_loss_weight, augment=False, mixup_alpha=0.0, cls_loss="ce",
                        folds_file=ff, select_on=args.select_on, inner_frac=0.2, es_metric=args.es_metric,
                        static=False, channels=None, drop_channels=None, physics_aug=False,
                        autoformer_keep_trend=False, hybrid="none", oof_out=oof_path, tag=f"{args.experiment}:{stage}:r{r}",
                        checkpoint_dir=str(Path(args.out_prefix).parent / f"ckpt_{Path(args.out_prefix).name}"
                                           / f"{model}_{stage}_r{r}_s{seed}"),
                    )
                    for k, v in copy.deepcopy(ov).items():
                        setattr(a, k, v)
                    print(f"\n########## {model} | {stage} | repeat {r} | seed {seed} ##########")
                    out = train_mod.run(a)
                    for m in METRICS:
                        per[m].append(out[m])
            results[model][stage] = per

    print("\n\n==================== ABLATION SUMMARY (mean +/- sd over seeds x repeats) ====================")
    rows = [["model", "stage"] + [f"{m}_mean" for m in METRICS] + [f"{m}_sd" for m in METRICS]]
    for model in args.models:
        print(f"\n=== {model} ===")
        print("stage".ljust(18) + "".join(m.rjust(18) for m in ["macro_f1", "balanced_accuracy", "iee_r2", "energy_r2"]))
        for stage, _ in stages:
            pm = results[model][stage]
            print(stage.ljust(18) + "".join(
                f"{mean_std(pm[m])[0]:.3f}+/-{mean_std(pm[m])[1]:.3f}".rjust(18)
                for m in ["macro_f1", "balanced_accuracy", "iee_r2", "energy_r2"]))
            ms = [mean_std(pm[m]) for m in METRICS]
            rows.append([model, stage] + [f"{x[0]:.4f}" for x in ms] + [f"{x[1]:.4f}" for x in ms])
    with open(f"{args.out_prefix}_results.json", "w") as fh:
        json.dump({"config": vars(args), "results": results}, fh, indent=2)
    with open(f"{args.out_prefix}_summary.csv", "w") as fh:
        fh.write("\n".join(",".join(r) for r in rows))
    print(f"\nWrote {args.out_prefix}_results.json, {args.out_prefix}_summary.csv and {oof_path}")
    print("Refrigerator-level CIs / paired tests:  python stats.py", oof_path)


if __name__ == "__main__":
    main()
