"""Restore a fold checkpoint saved by train.py and test it on one selected sample.

A sample's ground-truth fold (from cv_folds.csv) tells us which checkpoint
never saw it during training, so that fold's model is loaded automatically
unless --fold overrides the choice.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from dataset import CLASSES, REGRESSION_TARGETS, load_fold_table, load_sample_series, make_windows
from dataset import ENERGY_IDX, feature_names
from main import DEFAULT_DATASET
from model import build_model
from augment import corn_logits_to_probs


def load_checkpoint(checkpoint_dir, fold_id, device):
    path = Path(checkpoint_dir) / f"fold_{fold_id}.pt"
    ckpt = torch.load(path, map_location=device, weights_only=False)

    model = build_model(
        ckpt.get("model_type", "tcn"),
        in_channels=ckpt["in_channels"],
        num_classes=ckpt["num_classes"],
        num_reg_targets=ckpt["num_reg_targets"],
        window=ckpt["window"],
        **ckpt.get("model_kwargs", {}),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


def predict_sample(model, ckpt, dataset_dir, sample_id, device):
    """Window one raw sample, normalize with the checkpoint's train-fold stats, and predict."""
    static = ckpt.get("static", False)
    arr = load_sample_series(dataset_dir, sample_id, static=static)
    wins = make_windows(arr, ckpt["window"], ckpt["stride"]).astype(np.float32)
    wins[:, :, ENERGY_IDX] -= wins[:, 0:1, ENERGY_IDX]
    names = feature_names(static)
    keep = ckpt.get("feature_names", names)
    wins = wins[:, :, [names.index(c) for c in keep]]

    mean, std = ckpt["stats"]
    wins = np.nan_to_num((wins - mean) / std, nan=0.0).astype(np.float32)
    x = torch.from_numpy(wins.transpose(0, 2, 1)).to(device)  # (num_windows, C, window)

    cls_mode = ckpt.get("cls_mode", "ce")
    with torch.no_grad():
        cls_logits, reg_out = model(x)
        if cls_mode == "corn":
            probs = corn_logits_to_probs(cls_logits).cpu().numpy()
        else:
            probs = torch.softmax(cls_logits, dim=1).cpu().numpy()
        reg_pred_n = reg_out.cpu().numpy()

    mean_probs = probs.mean(axis=0)
    pred_class_idx = int(mean_probs.argmax())

    reg_mean, reg_std = ckpt["reg_stats"]
    reg_pred_raw = reg_pred_n.mean(axis=0) * reg_std + reg_mean

    return pred_class_idx, mean_probs, reg_pred_raw


def run(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fold_table = load_fold_table(args.dataset)

    if args.sample not in fold_table:
        raise SystemExit(f"sample {args.sample} not found in {args.dataset}/cv_folds.csv")

    row = fold_table[args.sample]
    fold_id = args.fold if args.fold is not None else row["fold"]

    print(f"device: {device}")
    print(f"sample {args.sample}  (held-out fold {row['fold']}, using checkpoint fold {fold_id})")

    model, ckpt = load_checkpoint(args.checkpoint_dir, fold_id, device)
    pred_class_idx, probs, reg_pred = predict_sample(model, ckpt, args.dataset, args.sample, device)

    print("\n--- class ---")
    print(f"true:      {row['class']}")
    print(f"predicted: {CLASSES[pred_class_idx]}")
    print("class probabilities:")
    for c, p in zip(CLASSES, probs):
        print(f"  {c}: {p:.3f}")

    print("\n--- regression ---")
    for name, true_val, pred_val in zip(
        REGRESSION_TARGETS, (row["iee_value"], row["energy_daily"]), reg_pred
    ):
        print(f"{name}:  true={true_val:.3f}  predicted={pred_val:.3f}")


def main():
    parser = argparse.ArgumentParser(description="Restore a train.py checkpoint and test it on one sample")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--checkpoint-dir", default="checkpoints", help="directory containing fold_*.pt checkpoints")
    parser.add_argument("--sample", type=int, required=True, help="sample id to test, e.g. 1")
    parser.add_argument("--fold", type=int, default=None, help="override: which fold's checkpoint to load (default: sample's own held-out fold)")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
