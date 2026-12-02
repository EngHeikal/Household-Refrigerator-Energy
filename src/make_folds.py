"""Make unit-level, class-stratified (optionally grouped) cross-validation folds.

Reviewers 1-3 ask how the 5 folds were built and whether repeated measurements
of the same refrigerator *model* can fall in both training and validation.
This script writes fold assignments that

  * keep every unit (and all of its windows) in exactly one fold,
  * stratify by energy class so each fold gets ~1 unit of every rare class,
  * optionally keep all units that share a GROUP (same model / product family /
    manufacturer) in the same fold -> StratifiedGroupKFold,
  * can be repeated R times with different shuffles (repeated CV), which is
    what lets us separate partition uncertainty from seed noise.

Groups come from a metadata CSV with columns ``sample`` and the column given by
``--group-col`` (e.g. ``model_id``). If no file is given, a ``model_id`` column
in cv_folds.csv is used when present; otherwise each unit is its own group.

Usage:
  python make_folds.py --dataset DataSet --out-dir folds --repeats 5
  python make_folds.py --dataset DataSet --meta units_meta.csv --group-col model_id --repeats 5

Writes folds/folds_r{r}.csv (sample,fold) and folds/folds_summary.csv
(class counts per fold, for the paper's supplementary table).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--meta", default=None, help="CSV with sample + group column")
    p.add_argument("--group-col", default="model_id")
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--out-dir", default="folds")
    a = p.parse_args()

    df = pd.read_csv(Path(a.dataset) / "cv_folds.csv")
    if a.meta:
        meta = pd.read_csv(a.meta)[["sample", a.group_col]]
        df = df.drop(columns=[c for c in [a.group_col] if c in df.columns]).merge(meta, on="sample", how="left")
    if a.group_col in df.columns:
        groups = df[a.group_col].fillna(df["sample"].astype(str)).astype(str).values
        print(f"grouping by '{a.group_col}': {len(set(groups))} groups for {len(df)} units")
    else:
        groups = None
        print("no group column -> each unit is its own group (StratifiedKFold)")

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    y = df["class"].values
    summary = []
    for r in range(a.repeats):
        if groups is not None:
            cv = StratifiedGroupKFold(n_splits=a.n_folds, shuffle=True, random_state=r)
            splits = cv.split(df, y, groups)
        else:
            cv = StratifiedKFold(n_splits=a.n_folds, shuffle=True, random_state=r)
            splits = cv.split(df, y)
        fold = np.full(len(df), -1)
        for k, (_, te) in enumerate(splits):
            fold[te] = k
        assert (fold >= 0).all()
        pd.DataFrame({"sample": df["sample"], "fold": fold}).to_csv(out / f"folds_r{r}.csv", index=False)
        tab = pd.crosstab(fold, y)
        tab.insert(0, "repeat", r)
        tab.index.name = "fold"
        summary.append(tab.reset_index())
        if groups is not None:  # sanity: no group crosses folds
            g = pd.DataFrame({"g": groups, "f": fold}).groupby("g")["f"].nunique()
            assert (g == 1).all(), "a group was split across folds"
    s = pd.concat(summary, ignore_index=True).fillna(0)
    s.to_csv(out / "folds_summary.csv", index=False)
    print(s[s["repeat"] == 0].to_string(index=False))
    print(f"wrote {a.repeats} fold files to {out}/")


if __name__ == "__main__":
    main()
