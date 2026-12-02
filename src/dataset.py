"""Windowed dataset for the refrigerator energy-class deep-learning pipeline.

Per-timestep features (6 base channels, fixed across all samples so a single
model can be trained on the full 103-sample dataset):

    Ambient, Temp A, Temp B, Power, Energy (window-local delta), Is Dual

V7 changes (reviewer requests):
  * ``Temp B`` of single-compartment units is NaN while normalisation statistics
    are computed (so the fake 0 degC does not bias the mean/std) and is set to 0
    -- i.e. the training mean -- *after* normalisation; ``Is Dual`` is the mask.
  * ``static=True`` appends constant per-unit configuration channels taken from
    Configuration.json: ``Vol A``, ``Vol B`` (litres) and ``Defrost`` (1 = auto
    defrost). IEE depends on compartment volume, so without these the model
    cannot in principle recover IEE (Reviewer 3, comment 2).
  * ``channels=[...]`` keeps only the named channels (channel ablations:
    no Energy, no Power, no Is Dual, power-only ...).
  * ``folds_file`` lets the fold assignment come from a separate CSV
    (e.g. grouped / repeated stratified folds from make_folds.py).
"""

import csv
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from main import Configuration, DEFAULT_DATASET

FEATURE_NAMES = ["Ambient", "Temp A", "Temp B", "Power", "Energy", "Is Dual"]
STATIC_NAMES = ["Vol A", "Vol B", "Defrost"]
ENERGY_IDX = FEATURE_NAMES.index("Energy")
# channels that are constant per unit and must never be augmented
CONSTANT_CHANNELS = {"Is Dual", "Vol A", "Vol B", "Defrost"}

CLASSES = ["A", "B", "C", "D", "E", "F"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

REGRESSION_TARGETS = ["IEE value", "Energy daily"]


def load_fold_table(dataset_dir, folds_file=None):
    """Read cv_folds.csv -> {sample_id: {"class", "class_idx", "fold", "iee_value", "energy_daily"}}.

    If ``folds_file`` is given (CSV with columns ``sample,fold``), its fold
    column overrides the one in cv_folds.csv.
    """
    path = Path(dataset_dir) / "cv_folds.csv"
    table = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            sid = int(row["sample"])
            table[sid] = {
                "class": row["class"],
                "class_idx": CLASS_TO_IDX[row["class"]],
                "fold": int(row["fold"]),
                "iee_value": float(row["IEE value"]),
                "energy_daily": float(row["Energy daily"]),
            }
    if folds_file is not None:
        with open(folds_file) as f:
            for row in csv.DictReader(f):
                sid = int(row["sample"])
                if sid in table:
                    table[sid]["fold"] = int(row["fold"])
    return table


def feature_names(static=False):
    return FEATURE_NAMES + (STATIC_NAMES if static else [])


def load_sample_series(dataset_dir, sample_id, static=False):
    """Return a (T, 6) float32 array (T, 9 with static=True) of raw channels.

    Temp B is NaN for single-compartment units (filled after normalisation).
    """
    folder = Path(dataset_dir) / str(sample_id)
    cfg = Configuration.from_folder(folder)
    df = pd.read_csv(folder / "Recoerd_data.csv")

    ambient = df["Ambient"].to_numpy(dtype=np.float32)
    temp_a = df[cfg.compartment_a.active_channels].mean(axis=1).to_numpy(dtype=np.float32)
    power = df["Power"].to_numpy(dtype=np.float32)
    energy = df["Energy"].to_numpy(dtype=np.float32)

    if cfg.is_dual:
        temp_b = df[cfg.compartment_b.active_channels].mean(axis=1).to_numpy(dtype=np.float32)
    else:
        temp_b = np.full_like(ambient, np.nan)

    is_dual_col = np.full_like(ambient, float(cfg.is_dual))
    cols = [ambient, temp_a, temp_b, power, energy, is_dual_col]
    if static:
        cols += [
            np.full_like(ambient, float(cfg.compartment_a.volume_l)),
            np.full_like(ambient, float(cfg.compartment_b.volume_l) if cfg.is_dual else 0.0),
            np.full_like(ambient, 1.0 if cfg.ref_type == 0 else 0.0),
        ]
    return np.stack(cols, axis=1)


def make_windows(arr, window, stride):
    """Slice a (T, C) array into overlapping (window, C) chunks.

    Short sequences are edge-padded up to `window`. The final window is
    forced to end exactly at T so the tail of the recording is never skipped.
    """
    t = arr.shape[0]
    if t < window:
        pad = np.repeat(arr[-1:], window - t, axis=0)
        arr = np.concatenate([arr, pad], axis=0)
        t = window

    starts = list(range(0, t - window + 1, stride))
    if starts[-1] != t - window:
        starts.append(t - window)

    return np.stack([arr[s : s + window] for s in starts], axis=0)


class RefrigeratorWindowDataset(Dataset):
    """Windowed multivariate time-series dataset, sample IDs restricted to one CV split."""

    def __init__(self, dataset_dir, sample_ids, window=360, stride=90, stats=None, reg_stats=None, augment=None,
                 static=False, channels=None, folds_file=None, phys=None):
        self.dataset_dir = Path(dataset_dir)
        all_names = feature_names(static)
        keep = list(all_names) if channels is None else [c for c in all_names if c in channels]
        self.feature_names = list(keep)
        if phys is not None:  # hybrid.PhysicsModel: append its outputs as constant channels (last)
            from hybrid import PHYS_NAMES
            self.feature_names += PHYS_NAMES
        keep_idx = [all_names.index(c) for c in keep]
        self.window = window
        self.stride = stride
        # Augmentation is applied only when an augmenter is supplied (train
        # split only). Validation/test datasets are built with augment=None so
        # their windows are never perturbed.
        self.augment = augment
        fold_table = load_fold_table(dataset_dir, folds_file)

        window_chunks = []
        labels = []
        reg_targets = []
        sample_of_window = []

        for sid in sample_ids:
            arr = load_sample_series(dataset_dir, sid, static=static)
            wins = make_windows(arr, window, stride)

            # De-trend the cumulative Energy channel per window: each window
            # starts at 0 so the signal reflects "energy used during this
            # window" rather than a growing offset tied to when in the
            # multi-day test the window happened to be cut.
            wins[:, :, ENERGY_IDX] -= wins[:, 0:1, ENERGY_IDX]
            wins = wins[:, :, keep_idx]
            if phys is not None:
                pc = phys.channels(dataset_dir, sid, window, stride, len(wins))
                wins = np.concatenate([wins, np.repeat(pc[:, None, :], wins.shape[1], axis=1)], axis=2)

            row = fold_table[sid]
            window_chunks.append(wins)
            labels.extend([row["class_idx"]] * len(wins))
            reg_targets.extend([[row["iee_value"], row["energy_daily"]]] * len(wins))
            sample_of_window.extend([sid] * len(wins))

        self.windows = np.concatenate(window_chunks, axis=0).astype(np.float32)
        self.labels = np.array(labels, dtype=np.int64)
        self.reg_targets = np.array(reg_targets, dtype=np.float32)
        self.sample_of_window = np.array(sample_of_window, dtype=np.int64)

        flat = self.windows.reshape(-1, self.windows.shape[-1])
        if stats is None:
            # statistics from THIS (training) split only; NaN-aware so the
            # missing Temp B of single-compartment units does not bias them
            self.mean = np.nan_to_num(np.nanmean(flat, axis=0))
            self.std = np.nan_to_num(np.nanstd(flat, axis=0)) + 1e-6
        else:
            self.mean, self.std = stats
        self.windows = (self.windows - self.mean) / self.std
        self.windows = np.nan_to_num(self.windows, nan=0.0).astype(np.float32)

        if reg_stats is None:
            self.reg_mean = self.reg_targets.mean(axis=0)
            self.reg_std = self.reg_targets.std(axis=0) + 1e-6
        else:
            self.reg_mean, self.reg_std = reg_stats
        self.reg_targets_norm = (self.reg_targets - self.reg_mean) / self.reg_std

    @property
    def stats(self):
        return self.mean, self.std

    @property
    def reg_stats(self):
        return self.reg_mean, self.reg_std

    @property
    def num_channels(self):
        return self.windows.shape[-1]

    def __len__(self):
        return len(self.windows)

    def channel_index(self, name):
        return self.feature_names.index(name) if name in self.feature_names else None

    def __getitem__(self, idx):
        x = self.windows[idx].transpose(1, 0)  # (C, window) for Conv1d
        if self.augment is not None:
            x = self.augment(x)                # perturb (train split only)
        y = self.labels[idx]
        reg = self.reg_targets_norm[idx]
        return (
            torch.from_numpy(x.copy()),
            torch.tensor(y, dtype=torch.long),
            torch.from_numpy(reg.copy()),
            int(self.sample_of_window[idx]),
        )


if __name__ == "__main__":
    table = load_fold_table(DEFAULT_DATASET)
    ds = RefrigeratorWindowDataset(DEFAULT_DATASET, list(table.keys()), window=360, stride=90)
    print(f"samples: {len(table)}  windows: {len(ds)}  channels: {ds.num_channels}")
    print("per-channel mean:", ds.mean)
    print("per-channel std:", ds.std)
