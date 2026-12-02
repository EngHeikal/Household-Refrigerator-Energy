"""Draw the paper's signal figure (two units side by side) from the released dataset.

Each column is one unit; rows are ambient and compartment temperatures (degC),
active power (W) and cumulative energy (Wh) against elapsed time in hours.

Usage:
  python scripts/plot_signals_figure.py --dataset /path/to/DataSet --samples 1 10 \
      --labels "With defrost" "Without defrost" --out fig_defrost.pdf
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from main import Configuration  # noqa: E402

plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 9,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "savefig.dpi": 400, "savefig.bbox": "tight"})


def load(dataset, sid):
    folder = Path(dataset) / str(sid)
    cfg = Configuration.from_folder(folder)
    df = pd.read_csv(folder / "Recoerd_data.csv")
    label = json.loads((folder / "Label_GT.json").read_text())
    dt_h = (float(cfg.sample_time) if cfg.sample_time else 60.0) / 3600.0
    t = pd.Series(range(len(df))) * dt_h
    out = {"t": t, "Ambient": df["Ambient"],
           "Compartment A": df[cfg.compartment_a.active_channels].mean(axis=1)}
    if cfg.is_dual:
        out["Compartment B"] = df[cfg.compartment_b.active_channels].mean(axis=1)
    out["Power"] = df["Power"]
    out["Energy"] = df["Energy"] - df["Energy"].iloc[0]
    return out, label, cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--samples", nargs=2, default=["1", "10"])
    ap.add_argument("--labels", nargs=2, default=["(a) With defrost", "(b) Without defrost"])
    ap.add_argument("--hours", type=float, default=None, help="show only the first N hours")
    ap.add_argument("--out", default="fig_defrost.pdf")
    a = ap.parse_args()

    fig, axes = plt.subplots(3, 2, figsize=(7.2, 5.0), sharex="col")
    colours = {"Ambient": "#7f7f7f", "Compartment A": "#1F6FB4", "Compartment B": "#D9822B"}
    for col, (sid, title) in enumerate(zip(a.samples, a.labels)):
        d, label, cfg = load(a.dataset, sid)
        sel = d["t"] <= a.hours if a.hours else d["t"] >= 0
        ax = axes[0, col]
        for k in ("Ambient", "Compartment A", "Compartment B"):
            if k in d:
                ax.plot(d["t"][sel], d[k][sel], lw=0.8, color=colours[k], label=k)
        ax.set_ylabel("Temperature (°C)")
        ax.set_title(f"{title}: unit {sid}, class {label['Class']}, "
                     f"ambient {cfg.ambient_temp} °C", loc="left")
        axes[1, col].plot(d["t"][sel], d["Power"][sel], lw=0.6, color="#333333")
        axes[1, col].set_ylabel("Active power (W)")
        axes[2, col].plot(d["t"][sel], d["Energy"][sel] / 1000.0, lw=1.0, color="#333333")
        axes[2, col].set_ylabel("Cumulative energy (kWh)")
        axes[2, col].set_xlabel("Elapsed time (h)")
    fig.align_ylabels(axes)
    handles = [plt.Line2D([], [], color=c, lw=1.2, label=k) for k, c in colours.items()]
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False)
    fig.savefig(a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
