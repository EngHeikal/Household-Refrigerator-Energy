import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

import os
DEFAULT_DATASET = Path(os.environ.get("REFRIG_DATASET", "DataSet"))  # set REFRIG_DATASET or pass --dataset

COLORS = {
    "Ambient": "#2a78d6",  # blue
    "Temp A": "#1baf7a",   # aqua
    "Temp B": "#e34948",   # red
    "Power": "#eb6834",    # orange
    "Energy": "#4a3aa7",   # violet
}

SURFACE = "#fcfcfb"
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"
BASELINE = "#c3c2b7"


class CompartmentConfig:
    """One compartment ("A" or "B") section of Configuration.json."""

    def __init__(self, data):
        self.temp_c = data["Compartment Temp [C]"]
        self.volume_l = data["Volume [L]"]
        self.num_sensors = data["Num of Sensors"]
        self.channels = data["Channels"]

    @property
    def active_channels(self):
        """CSV column names (e.g. 'CH21') for channels flagged 1 in this compartment."""
        return [f"CH{key.split()[1]}" for key, val in self.channels.items() if val == 1]

    @property
    def is_used(self):
        return self.num_sensors > 0 or self.volume_l > 0


class Configuration:
    """Reads and exposes the main parameters of a sample's Configuration.json."""

    def __init__(self, path):
        self.path = Path(path)
        data = json.loads(self.path.read_text())

        self.ref_type = data["RefType"]
        self.comp_type = data["CompType"]
        self.cycle_num = data["CycleNum"] + 1
        self.ambient_temp = data["Ambient Temp"]
        self.ambient_temp_sensor = data["Ambient Temp Sensor"]
        self.volume = data["Vol"]
        self.sample_time = data["Sample Time"]

        self.compartment_a = CompartmentConfig(data["Compartments"]["A"])
        self.compartment_b = CompartmentConfig(data["Compartments"]["B"])

    @classmethod
    def from_folder(cls, folder):
        return cls(Path(folder) / "Configuration.json")

    @property
    def ref_type_label(self):
        return "With Defrost" if self.ref_type == 0 else "Without Defrost"

    @property
    def comp_type_label(self):
        return "Dual" if self.comp_type == 1 else "Single"

    @property
    def is_dual(self):
        return self.comp_type == 1

    def summary(self):
        lines = [
            f"Configuration: {self.path}",
            f"  RefType: {self.ref_type} ({self.ref_type_label})",
            f"  CompType: {self.comp_type} ({self.comp_type_label})",
            f"  CycleNum: {self.cycle_num}",
            f"  Ambient Temp: {self.ambient_temp}",
            f"  Ambient Temp Sensor: {self.ambient_temp_sensor}",
            f"  Volume: {self.volume}",
            f"  Sample Time: {self.sample_time}",
        ]
        for name, comp in (("A", self.compartment_a), ("B", self.compartment_b)):
            lines.append(
                f"  Compartment {name}: temp={comp.temp_c} C, volume={comp.volume_l} L, "
                f"num_sensors={comp.num_sensors}, active_channels={comp.active_channels}"
            )
        return "\n".join(lines)


def load_sample(dataset_dir, sample):
    folder = dataset_dir / str(sample)
    cfg = Configuration.from_folder(folder)
    label = json.loads((folder / "Label_GT.json").read_text())
    df = pd.read_csv(folder / "Recoerd_data.csv")

    is_dual = label["Compartments "].strip() == "Dual"

    df["Temp A"] = df[cfg.compartment_a.active_channels].mean(axis=1)
    signals = ["Ambient", "Temp A"]

    if is_dual:
        df["Temp B"] = df[cfg.compartment_b.active_channels].mean(axis=1)
        signals.append("Temp B")

    signals += ["Power", "Energy"]
    return df, signals, label


def plot_sample(df, signals, sample, label, out_path=None, show=True):
    fig, axes = plt.subplots(
        len(signals), 1, figsize=(11, 2.1 * len(signals)), sharex=True, facecolor=SURFACE
    )
    if len(signals) == 1:
        axes = [axes]

    x = df["Sample"] if "Sample" in df.columns else df.index

    for ax, signal in zip(axes, signals):
        ax.set_facecolor(SURFACE)
        ax.plot(x, df[signal], color=COLORS[signal], linewidth=1.5)
        ax.set_ylabel(signal, color=INK_PRIMARY, fontsize=10)
        ax.grid(True, color=GRIDLINE, linewidth=0.8)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color(BASELINE)
        ax.tick_params(colors=INK_MUTED, labelsize=8)

    axes[-1].set_xlabel("Sample", color=INK_SECONDARY, fontsize=10)
    title = (
        f"Sample {sample} — {label['Sample  Type'].strip()}, "
        f"{label['Compartments '].strip()}, Class {label['Class']}"
    )
    fig.suptitle(title, color=INK_PRIMARY, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))

    if out_path:
        fig.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
        print(f"Saved plot to {out_path}")
    if show:
        plt.show()


def run_plot(args):
    dataset_dir = Path(args.dataset)

    if args.show_config:
        cfg = Configuration.from_folder(dataset_dir / str(args.sample))
        print(cfg.summary())
        print()

    out_path = args.out if args.out else f"sample_{args.sample}.png"

    df, signals, label = load_sample(dataset_dir, args.sample)
    plot_sample(df, signals, args.sample, label, out_path=out_path, show=not args.no_show)


def main():
    parser = argparse.ArgumentParser(description="Refrigerator dataset toolkit: plot samples or train the CNN")
    subparsers = parser.add_subparsers(dest="command", required=True)

    plot_parser = subparsers.add_parser("plot", help="Read a sample and plot its signals")
    plot_parser.add_argument("--sample", required=True, help="Sample folder name/number, e.g. 1")
    plot_parser.add_argument("--dataset", default=str(DEFAULT_DATASET), help="Path to DataSet directory")
    plot_parser.add_argument(
        "--out", default=None,
        help="Path to save the plot PNG (default: sample_<sample>.png in the current directory)",
    )
    plot_parser.add_argument("--no-show", action="store_true", help="Don't open an interactive window")
    plot_parser.add_argument(
        "--show-config", action="store_true", help="Print the sample's Configuration.json parameters"
    )
    plot_parser.set_defaults(func=run_plot)

    train_parser = subparsers.add_parser(
        "train", help="5-fold CV train the multi-task CNN (class + IEE value + Energy daily)"
    )
    import train as train_module

    train_module.add_arguments(train_parser)
    train_parser.set_defaults(func=train_module.run)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
