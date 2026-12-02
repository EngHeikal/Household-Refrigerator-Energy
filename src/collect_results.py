"""Collect every result of run_revision_experiments.sh into one place.

  python collect_results.py merge  <out_dir> <name> <model> [<model> ...]
      concatenate the per-model files <name>_<model>_{oof,summary}.csv into
      <name>_oof.csv / <name>_summary.csv (what stats.py and the paper tables use)

  python collect_results.py report <out_dir> <log_dir>
      copy all summary / stats CSVs into <out_dir>/results/ and write
      <out_dir>/results/RESULTS.md (tables + job status + timings)
"""

import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def merge(out, name, models):
    out = Path(out)
    for kind in ("oof", "summary"):
        parts = [out / f"{name}_{m}_{kind}.csv" for m in models]
        have = [p for p in parts if p.exists() and p.stat().st_size > 0]
        missing = [p.name for p in parts if p not in have]
        if missing:
            print(f"[merge] {name} {kind}: missing {missing}")
        if have:
            df = pd.concat([pd.read_csv(p) for p in have], ignore_index=True)
            df.to_csv(out / f"{name}_{kind}.csv", index=False)
            print(f"[merge] wrote {out / f'{name}_{kind}.csv'}  ({len(df)} rows from {len(have)} files)")


HYBRID_MODELS = ["tcn", "lstm", "conformer", "scaleformer"]


def hybrid_oof(out):
    """One OOF file for the hybrid comparison: hybrid runs + the same backbones without physics (main20)
    + the physics baselines on the same 6-h windows (all 3 CV repeats, tagged so stats.py pools them)."""
    out = Path(out)
    parts = [pd.read_csv(out / "abl_hybrid_oof.csv")]
    m = pd.read_csv(out / "main20_oof.csv")
    parts.append(m[m["model"].isin(HYBRID_MODELS)])
    for r in range(3):
        b = pd.read_csv(out / f"oof_baselines_win360_folds_r{r}.csv")
        b = b[b["model"].isin(["iee_linear", "energy_power24"])].copy()
        b["tag"] = f"baseline_w360:r{r}"
        parts.append(b)
    df = pd.concat(parts, ignore_index=True)
    df.to_csv(out / "hybrid_compare_oof.csv", index=False)
    print(f"[hybrid_oof] wrote {out / 'hybrid_compare_oof.csv'} ({len(df)} rows)")


def autoformer_oof(out):
    """keep-trend Autoformer on r0-r2 (r0 from the diagnosis run) + the original Autoformer from main20."""
    out = Path(out)
    a = pd.read_csv(out / "oof_autoformer.csv")
    a = a[a["tag"] == "keep_trend"].copy()
    a["tag"] = "keep_trend:r0"
    parts = [a] + [pd.read_csv(out / f"oof_af_keep_r{r}.csv") for r in (1, 2)]
    m = pd.read_csv(out / "main20_oof.csv")
    parts.append(m[m["model"] == "autoformer"])
    df = pd.concat(parts, ignore_index=True)
    df.to_csv(out / "autoformer_r012_oof.csv", index=False)
    print(f"[autoformer_oof] wrote {out / 'autoformer_r012_oof.csv'} ({len(df)} rows)")


def md_table(df, cols=None, digits=3):
    if cols:
        df = df[[c for c in cols if c in df.columns]]
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].round(digits)
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "---|" * len(df.columns)
    rows = ["| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, sep] + rows)


FACTORS = {"baseline": (0, 0, 0), "aug": (1, 0, 0), "mixup": (0, 1, 0), "corn": (0, 0, 1),
           "aug+mixup": (1, 1, 0), "aug+corn": (1, 0, 1), "mixup+corn": (0, 1, 1), "full": (1, 1, 1)}


def factorial_effects(df, metrics=("macro_f1_mean", "balanced_accuracy_mean", "iee_r2_mean", "energy_r2_mean",
                                   "iee_mae_mean", "energy_mae_mean")):
    """Main effects and interactions of the 2^3 stack ablation, per model (needs all 8 stages)."""
    rows = []
    for model, g in df.groupby("model", sort=False):
        g = g[g["stage"].isin(FACTORS)]
        if len(g) < 8:
            continue
        x = np.array([FACTORS[s] for s in g["stage"]]) * 2 - 1          # -1 / +1 coding
        terms = {"A": x[:, 0], "M": x[:, 1], "C": x[:, 2], "AxM": x[:, 0] * x[:, 1],
                 "AxC": x[:, 0] * x[:, 2], "MxC": x[:, 1] * x[:, 2], "AxMxC": x[:, 0] * x[:, 1] * x[:, 2]}
        for t, c in terms.items():
            row = {"model": model, "term": t}
            for m in metrics:
                if m in g:
                    row[m.replace("_mean", "")] = float(np.dot(c, g[m].to_numpy(float)) / 4)
            rows.append(row)
    return pd.DataFrame(rows) if rows else None


def report(out, log_dir):
    out, log_dir = Path(out), Path(log_dir)
    res = out / "results"
    res.mkdir(exist_ok=True)
    lines = ["# Revision experiment results", ""]

    status = log_dir / "status.tsv"
    if status.exists():
        st = pd.read_csv(status, sep="\t")
        lines += ["## Job status", "", md_table(st), ""]
        shutil.copy(status, res / "job_status.tsv")

    key = ["macro_f1_mean", "macro_f1_sd", "balanced_accuracy_mean", "balanced_accuracy_sd",
           "mean_abs_class_error_mean", "iee_r2_mean", "iee_r2_sd", "energy_r2_mean", "energy_r2_sd",
           "iee_mae_mean", "iee_rmse_mean", "energy_mae_mean", "energy_rmse_mean", "n_params_mean", "train_time_s_per_fold_mean"]
    sections = [("main20", "Main benchmark: 20 backbones, full stack (mean ± sd over seeds × CV repeats)"),
                ("abl_stack", "Training-stack ablation"),
                ("abl_channels", "Channel / shortcut ablation"),
                ("abl_protocol", "Protocol check (V6 outer selection vs V7 inner)"),
                ("abl_hybrid", "Physics + DL hybrid (residual / features)")]
    for name, title in sections:
        f = out / f"{name}_summary.csv"
        if f.exists():
            df = pd.read_csv(f)
            shutil.copy(f, res / f.name)
            if name == "main20" and "macro_f1_mean" in df:
                df = df.sort_values("macro_f1_mean", ascending=False)
            lines += [f"## {title}", "", f"source: `{f.name}`", "", md_table(df, ["model", "stage"] + key), ""]
            if name == "abl_stack":
                eff = factorial_effects(df)
                if eff is not None:
                    eff.to_csv(res / "abl_stack_factorial_effects.csv", index=False)
                    lines += ["### 2^3 factorial effects (augmentation A, MixUp M, CORN C)", "",
                              "Main effect = mean(with factor) - mean(without), over the other factors' levels; "
                              "interaction = half the difference between the factor's effect when the other is "
                              "on vs off. Positive = improves the metric (for MAE, positive = worse).", "",
                              md_table(eff), ""]

    for d in sorted(out.glob("stats_*")):
        f = d / "summary_ci.csv"
        if f.exists():
            df = pd.read_csv(f)
            for g in d.glob("*.csv"):
                shutil.copy(g, res / f"{d.name}__{g.name}")
            for g in d.glob("*.txt"):
                shutil.copy(g, res / f"{d.name}__{g.name}")
            cols = ["model", "n_runs", "macro_f1", "balanced_accuracy", "mace", "qwk", "iee_mae", "iee_rmse", "iee_r2",
                    "energy_mae", "energy_rmse", "energy_r2"]
            lines += [f"## Refrigerator-level bootstrap 95% CIs: {d.name}", "",
                      "mace = mean absolute class error (|true - predicted| in classes, A=0 ... F=5); "
                      "qwk = quadratic-weighted kappa.", "", md_table(df, cols), ""]
            pcf = d / "per_class.csv"
            if pcf.exists():
                pc = pd.read_csv(pcf)
                sup = pc.groupby("class", sort=False)["support_units"].first()
                for metric in ("recall", "precision", "f1"):
                    piv = pc.pivot_table(index="model", columns="class", values=metric, sort=False).reset_index()
                    piv.columns.name = None
                    piv = piv.rename(columns={c: f"{c} (n={sup[c]})" for c in sup.index})
                    lines += [f"### Per-class {metric} ({d.name})", "", md_table(piv), ""]
            cmf = d / "confusion.txt"
            if cmf.exists():
                lines += [f"### Confusion matrices ({d.name}; rows = true class, columns = predicted)", "",
                          "```", cmf.read_text().strip(), "```", ""]
            pf = d / "paired_vs_ref.csv"
            if pf.exists():
                p = pd.read_csv(pf)
                lines += [f"### Paired differences vs reference ({d.name})", "", md_table(p), ""]

    for f in sorted(out.glob("oof_baselines*.csv")):
        shutil.copy(f, res / f.name)
    degs = sorted(out.glob("degradation_lstm_*_summary.csv"))
    if degs:
        lines += ["## Synthetic degradation (LSTM vs mean-power x 24 h), CUSUM calibrated out-of-fold to 5% FA", "",
                  "false-alarm rate = detect_rate at delta 0; AUC 0.5 = chance; sensitivity_slope = predicted / "
                  "injected energy change (ideal 1).", ""]
        for f in degs:
            shutil.copy(f, res / f.name)
            shutil.copy(f.with_name(f.name.replace("_summary", "")), res / f.name.replace("_summary", ""))
            lines += [f"### {f.stem.replace('degradation_lstm_', '').replace('_summary', '')}", "",
                      md_table(pd.read_csv(f)), ""]

    (res / "RESULTS.md").write_text("\n".join(lines))
    print(f"[report] wrote {res / 'RESULTS.md'} and copied tables into {res}/")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "merge":
        merge(sys.argv[2], sys.argv[3], sys.argv[4:])
    elif cmd == "report":
        report(sys.argv[2], sys.argv[3])
    elif cmd == "hybrid_oof":
        hybrid_oof(sys.argv[2])
    elif cmd == "autoformer_oof":
        autoformer_oof(sys.argv[2])
    else:
        sys.exit(__doc__)
