"""Transparent baselines requested by Reviewers 2 and 3, on the SAME unit-level folds.

Classification (energy class A-F)
  majority      : always the training-fold majority class (A)
  flag_only     : training-fold majority class within each Is-Dual value
  logreg / rf / gbm on hand-crafted physical features
                  (mean power, energy slope, duty cycle, cycles/h, mean
                  temperatures, ambient, Is-Dual, volumes, defrost type)
  *_noflag      : same, without Is-Dual (shortcut test)
  *_novol       : same, without compartment volumes
  iee_threshold : regress IEE, then apply the class thresholds (--thresholds)

Regression
  energy_power24 : mean power [W] x 24 h            (no fitting at all)
  energy_slope24 : cumulative-energy slope x rows/day (no fitting at all)
  energy_linear  : linear calibration of the slope estimate on the training folds
  iee_linear / iee_gbm : IEE from energy estimate + volumes + configuration

Every model is fitted on the training units of a fold only (scaling included)
and evaluated on the held-out units. Output: per-unit OOF predictions in the
same CSV schema as train.py --oof-out, so stats.py can compare everything.

--window-rows W computes the features on every W-row window and averages them
per unit, i.e. the baseline sees exactly the information a deep model gets.

Usage:
  python baselines.py --dataset DataSet --folds-file folds/folds_r0.csv --oof-out oof_baselines.csv
  python baselines.py --dataset DataSet --window-rows 360 --thresholds 50 60 70 80 90
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dataset import CLASSES, load_fold_table
from main import Configuration


def unit_features(dataset_dir, sid, window_rows=None, stride=90):
    folder = Path(dataset_dir) / str(sid)
    cfg = Configuration.from_folder(folder)
    df = pd.read_csv(folder / "Recoerd_data.csv")
    power = df["Power"].to_numpy(float)
    energy = df["Energy"].to_numpy(float)
    ta = df[cfg.compartment_a.active_channels].mean(axis=1).to_numpy(float)
    tb = df[cfg.compartment_b.active_channels].mean(axis=1).to_numpy(float) if cfg.is_dual else np.full_like(ta, np.nan)
    amb = df["Ambient"].to_numpy(float)
    dt_s = float(cfg.sample_time) if cfg.sample_time else 60.0   # CHECK the unit of "Sample Time"
    rows_per_day = 86400.0 / dt_s
    on_thr = 0.1 * np.percentile(power, 95)

    def feats(sl):
        p, e = power[sl], energy[sl]
        n = len(p)
        slope = np.polyfit(np.arange(n), e, 1)[0] if n > 2 else np.nan
        on = p > on_thr
        starts = np.sum(on[1:] & ~on[:-1])
        return {
            "mean_power": p.mean(), "std_power": p.std(), "max_power": p.max(),
            "p95_power": np.percentile(p, 95), "duty": on.mean(),
            "cycles_per_h": starts / (n * dt_s / 3600.0),
            "energy_slope24": slope * rows_per_day, "energy_power24": p.mean() * 24.0,
            "mean_ta": np.nanmean(ta[sl]), "mean_tb": np.nanmean(tb[sl]) if cfg.is_dual else 0.0,
            "mean_amb": amb[sl].mean(),
        }

    T = len(power)
    if window_rows is None or T <= window_rows:
        f = feats(slice(0, T))
    else:
        starts = list(range(0, T - window_rows + 1, stride))
        fs = [feats(slice(s, s + window_rows)) for s in starts]
        f = {k: float(np.nanmean([d[k] for d in fs])) for k in fs[0]}
    f.update({
        "is_dual": float(cfg.is_dual), "vol_a": float(cfg.compartment_a.volume_l),
        "vol_b": float(cfg.compartment_b.volume_l) if cfg.is_dual else 0.0,
        "vol_total": float(cfg.volume), "defrost": 1.0 if cfg.ref_type == 0 else 0.0,
        "duration_h": T * dt_s / 3600.0, "n_rows": T, "sample_time": dt_s,
    })
    return f


PHYS = ["mean_power", "std_power", "max_power", "p95_power", "duty", "cycles_per_h",
        "energy_slope24", "mean_ta", "mean_tb", "mean_amb"]
CONF = ["is_dual", "vol_a", "vol_b", "defrost"]


def classify_by_thresholds(iee, thr):
    return np.searchsorted(np.asarray(thr), iee, side="right")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--folds-file", default=None)
    ap.add_argument("--window-rows", type=int, default=None)
    ap.add_argument("--stride", type=int, default=90)
    ap.add_argument("--thresholds", type=float, nargs="+", default=None,
                    help="IEE upper bounds of classes A..E (5 numbers) of the labelling scheme")
    ap.add_argument("--oof-out", default="oof_baselines.csv")
    ap.add_argument("--features-out", default="unit_features.csv")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    table = load_fold_table(a.dataset, a.folds_file)
    sids = sorted(table)
    F = pd.DataFrame([unit_features(a.dataset, s, a.window_rows, a.stride) for s in sids], index=sids)
    F["y"] = [table[s]["class_idx"] for s in sids]
    F["iee"] = [table[s]["iee_value"] for s in sids]
    F["energy"] = [table[s]["energy_daily"] for s in sids]
    F["fold"] = [table[s]["fold"] for s in sids]
    F.to_csv(a.features_out, index_label="sample")
    print(f"features for {len(F)} units -> {a.features_out}")
    print(F[["duration_h", "n_rows", "sample_time"]].describe().T[["mean", "min", "max"]])

    K = len(CLASSES)
    clf_specs = {
        "logreg": (PHYS + CONF, lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, class_weight="balanced", C=1.0))),
        "logreg_noflag": ([c for c in PHYS + CONF if c != "is_dual"], lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, class_weight="balanced"))),
        "logreg_novol": (PHYS + ["is_dual", "defrost"], lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, class_weight="balanced"))),
        "rf": (PHYS + CONF, lambda: RandomForestClassifier(500, min_samples_leaf=2, class_weight="balanced", random_state=a.seed)),
        "gbm": (PHYS + CONF, lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300, class_weight="balanced", random_state=a.seed)),
        "gbm_noflag": ([c for c in PHYS + CONF if c != "is_dual"], lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300, class_weight="balanced", random_state=a.seed)),
    }
    rows = []

    def emit(name, idx, y_pred=None, probs=None, iee_pred=None, energy_pred=None):
        for k, s in enumerate(idx):
            r = {"tag": "baseline", "model": name, "seed": a.seed, "fold": int(F.loc[s, "fold"]), "sample": s,
                 "y_true": int(F.loc[s, "y"]), "y_pred": int(y_pred[k]) if y_pred is not None else "",
                 "iee_true": F.loc[s, "iee"], "iee_pred": float(iee_pred[k]) if iee_pred is not None else "",
                 "energy_true": F.loc[s, "energy"], "energy_pred": float(energy_pred[k]) if energy_pred is not None else ""}
            for c in range(K):
                r[f"p_{CLASSES[c]}"] = float(probs[k, c]) if probs is not None else ""
            rows.append(r)

    for fold in sorted(F["fold"].unique()):
        tr, te = F[F["fold"] != fold], F[F["fold"] == fold]
        # --- trivial classifiers
        maj = tr["y"].mode().iloc[0]
        onehot = np.eye(K)
        emit("majority", te.index, np.full(len(te), maj), onehot[np.full(len(te), maj)])
        flag_map = tr.groupby("is_dual")["y"].agg(lambda v: v.mode().iloc[0]).to_dict()
        yp = np.array([flag_map.get(v, maj) for v in te["is_dual"]])
        emit("flag_only", te.index, yp, onehot[yp])
        # --- feature-based classifiers
        for name, (cols, make) in clf_specs.items():
            m = make().fit(tr[cols].fillna(0), tr["y"])
            pr = np.zeros((len(te), K))
            pr[:, m.classes_] = m.predict_proba(te[cols].fillna(0))
            emit(name, te.index, pr.argmax(1), pr)
        # --- physical energy baselines (no fitting) and calibrated versions
        emit("energy_power24", te.index, energy_pred=te["energy_power24"].values)
        emit("energy_slope24", te.index, energy_pred=te["energy_slope24"].values)
        lin = LinearRegression().fit(tr[["energy_slope24"]], tr["energy"])
        e_lin = lin.predict(te[["energy_slope24"]])
        emit("energy_linear", te.index, energy_pred=e_lin)
        gbr_e = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=300, random_state=a.seed)
        gbr_e.fit(tr[PHYS + CONF].fillna(0), tr["energy"])
        emit("energy_gbm", te.index, energy_pred=gbr_e.predict(te[PHYS + CONF].fillna(0)))
        # --- IEE from energy + configuration
        iee_cols = ["energy_slope24", "vol_a", "vol_b", "is_dual", "defrost", "mean_amb"]
        Xtr, Xte = tr[iee_cols].copy(), te[iee_cols].copy()
        for X in (Xtr, Xte):  # log-linear form: IEE ~ E / f(V)
            X["log_e"] = np.log(np.clip(X["energy_slope24"], 1e-6, None))
            X["log_v"] = np.log(np.clip(X["vol_a"] + X["vol_b"], 1e-6, None))
        rid = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13))).fit(Xtr, np.log(tr["iee"]))
        iee_lin = np.exp(rid.predict(Xte))
        gbr_i = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=300, random_state=a.seed)
        gbr_i.fit(tr[PHYS + CONF].fillna(0), tr["iee"])
        iee_gbm = gbr_i.predict(te[PHYS + CONF].fillna(0))
        yp_thr = classify_by_thresholds(iee_lin, a.thresholds) if a.thresholds else None
        emit("iee_linear", te.index, y_pred=yp_thr, probs=onehot[yp_thr] if yp_thr is not None else None,
             iee_pred=iee_lin, energy_pred=e_lin)
        yp_thr2 = classify_by_thresholds(iee_gbm, a.thresholds) if a.thresholds else None
        emit("iee_gbm", te.index, y_pred=yp_thr2, probs=onehot[yp_thr2] if yp_thr2 is not None else None,
             iee_pred=iee_gbm, energy_pred=gbr_e.predict(te[PHYS + CONF].fillna(0)))

    out = pd.DataFrame(rows)
    out.to_csv(a.oof_out, index=False)
    print(f"wrote {len(out)} OOF rows -> {a.oof_out}")
    # quick summary
    from sklearn.metrics import f1_score, r2_score, mean_absolute_error
    for name, g in out.groupby("model", sort=False):
        msg = f"{name:16s}"
        if (g["y_pred"] != "").all():
            yp = g["y_pred"].astype(int)
            msg += f" acc={np.mean(yp == g['y_true']):.3f} macroF1={f1_score(g['y_true'], yp, average='macro', zero_division=0):.3f}"
        for t in ("iee", "energy"):
            if (g[f"{t}_pred"] != "").all():
                pr = g[f"{t}_pred"].astype(float)
                msg += f" {t}: R2={r2_score(g[f'{t}_true'], pr):.3f} MAE={mean_absolute_error(g[f'{t}_true'], pr):.1f}"
        print(msg)


if __name__ == "__main__":
    main()
