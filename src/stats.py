"""Refrigerator-level uncertainty, per-class metrics and paired model comparisons.

Reads one or more OOF CSVs written by train.py --oof-out / baselines.py and,
for every (tag, model) pair:

  * point metrics averaged over seeds (and over CV repeats if present),
  * 95 % bootstrap confidence intervals in which the RESAMPLING UNIT IS THE
    REFRIGERATOR (class-stratified bootstrap, so the 5-unit classes E and F
    are always represented); within a replicate each seed is scored on the
    same resampled units and the seed scores are averaged, so the interval
    reflects sample composition, not only optimisation noise
    (Reviewer 2 comment 6, Reviewer 3 comment 7, Reviewer 1 section 2.4),
  * per-class precision / recall / F1, the pooled confusion matrix,
    mean absolute class error (MACE), quadratic-weighted kappa,
  * MAE / RMSE / R2 in physical units for IEE (%) and daily energy (Wh/day),
  * paired bootstrap differences against a reference model (--ref) with a
    two-sided bootstrap p-value, and Holm correction across comparisons.

Usage:
  python stats.py oof_*.csv --ref lstm --out-prefix stats/
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (cohen_kappa_score, confusion_matrix, f1_score, mean_absolute_error,
                             precision_recall_fscore_support, r2_score, root_mean_squared_error,
                             balanced_accuracy_score)

CLASSES = ["A", "B", "C", "D", "E", "F"]
LABELS = list(range(len(CLASSES)))


def metric_fns():
    return {
        "accuracy": ("cls", lambda y, p: float(np.mean(y == p))),
        "balanced_accuracy": ("cls", lambda y, p: balanced_accuracy_score(y, p)),
        "macro_f1": ("cls", lambda y, p: f1_score(y, p, labels=LABELS, average="macro", zero_division=0)),
        "mace": ("cls", lambda y, p: float(np.mean(np.abs(y - p)))),
        "qwk": ("cls", lambda y, p: cohen_kappa_score(y, p, labels=LABELS, weights="quadratic")),
        "iee_mae": ("iee", mean_absolute_error), "iee_rmse": ("iee", root_mean_squared_error), "iee_r2": ("iee", r2_score),
        "energy_mae": ("energy", mean_absolute_error), "energy_rmse": ("energy", root_mean_squared_error),
        "energy_r2": ("energy", r2_score),
    }


def to_arrays(g):
    """g: OOF rows of one model -> dict run_key -> per-sample arrays (aligned by sample id)."""
    runs = {}
    rep = g["repeat"] if "repeat" in g.columns else 0
    g = g.assign(_run=g["seed"].astype(str) + "_" + pd.Series(rep, index=g.index).astype(str))
    samples = np.array(sorted(g["sample"].unique()))
    for key, r in g.groupby("_run"):
        r = r.set_index("sample").reindex(samples)
        d = {"y": r["y_true"].to_numpy(float)}
        for col, k in (("y_pred", "p"), ("iee_true", "iee_t"), ("iee_pred", "iee_p"),
                       ("energy_true", "en_t"), ("energy_pred", "en_p")):
            d[k] = pd.to_numeric(r[col], errors="coerce").to_numpy(float)
        runs[key] = d
    return samples, runs


def score(runs, idx, name, kind, fn):
    vals = []
    for d in runs.values():
        if kind == "cls":
            if np.isnan(d["p"]).all():
                return np.nan
            vals.append(fn(d["y"][idx].astype(int), d["p"][idx].astype(int)))
        elif kind == "iee":
            if np.isnan(d["iee_p"]).all():
                return np.nan
            vals.append(fn(d["iee_t"][idx], d["iee_p"][idx]))
        else:
            if np.isnan(d["en_p"]).all():
                return np.nan
            vals.append(fn(d["en_t"][idx], d["en_p"][idx]))
    return float(np.mean(vals))


def strat_boot_indices(y, B, rng):
    by = [np.flatnonzero(y == c) for c in np.unique(y)]
    for _ in range(B):
        yield np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in by])


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    m = len(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("oof", nargs="+")
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--ref", default=None, help="reference model name for paired comparisons")
    ap.add_argument("--out-prefix", default="stats_")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    df = pd.concat([pd.read_csv(f) for f in a.oof], ignore_index=True)
    tag = df["tag"].fillna("").astype(str)
    # tags written by ablation.py end in ':r<repeat>' -> pool repeats of one configuration
    df["repeat"] = tag.str.extract(r":r(\d+)$")[0].fillna(0).astype(int)
    df["key"] = tag.str.replace(r":r\d+$", "", regex=True) + ":" + df["model"].astype(str)
    fns = metric_fns()
    out_pref = Path(a.out_prefix)
    if out_pref.suffix == "" and not str(a.out_prefix).endswith("_"):
        out_pref.mkdir(parents=True, exist_ok=True)
        pref = str(out_pref) + "/"
    else:
        pref = str(a.out_prefix)

    models = {}
    for key, g in df.groupby("key", sort=False):
        models[key] = to_arrays(g)

    # common unit set + common bootstrap replicates so comparisons are paired
    any_samples = next(iter(models.values()))[0]
    y_ref = next(iter(next(iter(models.values()))[1].values()))["y"].astype(int)
    rng = np.random.default_rng(a.seed)
    boots = list(strat_boot_indices(y_ref, a.B, rng))

    summary, boot_cache = [], {}
    for key, (samples, runs) in models.items():
        assert np.array_equal(samples, any_samples), f"{key}: different unit set"
        row = {"model": key, "n_runs": len(runs)}
        full = np.arange(len(samples))
        for m, (kind, fn) in fns.items():
            pt = score(runs, full, m, kind, fn)
            if np.isnan(pt):
                row[m] = ""
                continue
            bs = np.array([score(runs, ix, m, kind, fn) for ix in boots])
            boot_cache[(key, m)] = bs
            lo, hi = np.nanpercentile(bs, [2.5, 97.5])
            row[m] = f"{pt:.3f} [{lo:.3f}, {hi:.3f}]"
            row[m + "_point"] = pt
        summary.append(row)

        # per-class report and pooled confusion matrix (pooled over seeds)
        ys = np.concatenate([d["y"] for d in runs.values()])
        ps = np.concatenate([d["p"] for d in runs.values()])
        if not np.isnan(ps).all():
            ys, ps = ys.astype(int), ps.astype(int)
            pr, rc, f1, sup = precision_recall_fscore_support(ys, ps, labels=LABELS, zero_division=0)
            pc = pd.DataFrame({"class": CLASSES, "precision": pr, "recall": rc, "f1": f1,
                               "support_units": (sup / len(runs)).astype(int)})
            pc.insert(0, "model", key)
            pc.to_csv(pref + "per_class.csv", mode="a", index=False,
                      header=not Path(pref + "per_class.csv").exists())
            cm = confusion_matrix(ys, ps, labels=LABELS)
            with open(pref + "confusion.txt", "a") as fh:
                fh.write(f"\n{key}  (rows=true, cols=pred, pooled over {len(runs)} run(s))\n")
                fh.write(pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_string() + "\n")

    s = pd.DataFrame(summary)
    s.to_csv(pref + "summary_ci.csv", index=False)
    show = ["model", "macro_f1", "balanced_accuracy", "mace", "iee_mae", "iee_r2", "energy_mae", "energy_r2"]
    print(s[[c for c in show if c in s.columns]].to_string(index=False))

    if a.ref:
        refkey = [k for k in models if k.split(":", 1)[1] == a.ref or k == a.ref]
        assert refkey, f"reference {a.ref} not found in {list(models)}"
        refkey = refkey[0]
        comp = []
        for m in ["macro_f1", "balanced_accuracy", "iee_r2", "energy_r2", "energy_mae"]:
            if (refkey, m) not in boot_cache:
                continue
            rb = boot_cache[(refkey, m)]
            for key in models:
                if key == refkey or (key, m) not in boot_cache:
                    continue
                d = boot_cache[(key, m)] - rb
                p = 2 * min(np.mean(d <= 0), np.mean(d >= 0))
                lo, hi = np.percentile(d, [2.5, 97.5])
                comp.append({"metric": m, "model": key, "ref": refkey, "diff_mean": d.mean(),
                             "ci_lo": lo, "ci_hi": hi, "p_boot": min(1.0, p)})
        c = pd.DataFrame(comp)
        if len(c):
            c["p_holm"] = c.groupby("metric")["p_boot"].transform(lambda v: holm(v.values))
            c.to_csv(pref + "paired_vs_ref.csv", index=False)
            print("\npaired bootstrap differences vs", refkey)
            print(c.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
