"""5-fold cross-validated multi-task training of RefrigeratorCNN.

Predicts, per sample, all three ground-truth targets from cv_folds.csv at once:
  - class          (categorical, A-F)
  - IEE value      (continuous)
  - Energy daily   (continuous)

Each of the 5 folds (as assigned in DataSet/cv_folds.csv) is held out once as
validation while the model trains on the other 4. Windows from a given sample
never cross the train/val boundary. Per-window predictions are averaged back
to one prediction per sample for evaluation, since all three targets are
defined at the sample level.
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from torch.utils.data import DataLoader

from dataset import (CLASSES, CONSTANT_CHANNELS, FEATURE_NAMES, REGRESSION_TARGETS,
                     RefrigeratorWindowDataset, feature_names, load_fold_table)
from main import DEFAULT_DATASET
from model import MODEL_TYPES, build_model, count_parameters
from augment import WindowAugment, corn_loss, corn_logits_to_probs, mixup_batch
from hybrid import PHYS_NAMES, HybridWrapper, PhysicsModel

# Channel that must never be augmented: the constant binary "Is Dual" flag.
IS_DUAL_IDX = FEATURE_NAMES.index("Is Dual")


def inner_split(train_ids, fold_table, frac, seed):
    """Class-stratified inner validation split of the OUTER training units.

    Used for early stopping / checkpoint selection so that the outer fold that
    is reported is never looked at during training (Reviewer 3, comment 6).
    Classes with < 3 training units contribute no inner units.
    """
    rng = np.random.default_rng(seed)
    by_class = {}
    for s in train_ids:
        by_class.setdefault(fold_table[s]["class_idx"], []).append(s)
    inner = []
    for c, ids in sorted(by_class.items()):
        ids = sorted(ids)
        if len(ids) < 3:
            continue
        k = max(1, int(round(frac * len(ids))))
        inner.extend(rng.choice(ids, size=k, replace=False).tolist())
    inner = set(inner)
    return [s for s in train_ids if s not in inner], sorted(inner)


def class_weights_from_labels(labels, num_classes, device):
    counts = np.bincount(labels, minlength=num_classes).astype(np.float32)
    counts[counts == 0] = 1.0  # guard classes absent from this fold's train split
    weights = counts.sum() / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def aggregate_to_samples(sample_ids, probs, true_labels, reg_pred, reg_true):
    """Average per-window predictions into one prediction per sample."""
    by_sample = {}
    for sid, p, y, rp, rt in zip(sample_ids, probs, true_labels, reg_pred, reg_true):
        by_sample.setdefault(sid, {"probs": [], "reg_pred": [], "y": y, "reg_true": rt})
        by_sample[sid]["probs"].append(p)
        by_sample[sid]["reg_pred"].append(rp)

    ordered = sorted(by_sample)
    y_true = np.array([by_sample[s]["y"] for s in ordered])
    mean_probs = np.stack([np.mean(by_sample[s]["probs"], axis=0) for s in ordered])
    y_pred = mean_probs.argmax(axis=1)
    reg_true_agg = np.stack([by_sample[s]["reg_true"] for s in ordered])
    reg_pred_agg = np.stack([np.mean(by_sample[s]["reg_pred"], axis=0) for s in ordered])
    return ordered, y_true, y_pred, reg_true_agg, reg_pred_agg


def logits_to_probs(cls_logits, cls_mode):
    """Map raw classification outputs to (B, num_classes) probabilities,
    handling both the standard softmax head and the CORN ordinal head."""
    if cls_mode == "corn":
        return corn_logits_to_probs(cls_logits)
    return torch.softmax(cls_logits, dim=1)


def run_epoch(model, loader, cls_criterion, reg_criterion, optimizer, device, train,
              reg_loss_weight, cls_mode="ce", mixup_alpha=0.0, mixup_rng=None):
    model.train(mode=train)
    total_loss = 0.0
    total_cls, total_reg = 0.0, 0.0
    all_sids, all_probs, all_labels, all_reg_pred, all_reg_true = [], [], [], [], []

    with torch.set_grad_enabled(train):
        for x, y, reg_y, sid in loader:
            x, y, reg_y = x.to(device), y.to(device), reg_y.to(device)

            # MixUp only on the training path. It convex-combines the batch with
            # a shuffled copy; both the classification and regression losses are
            # then a lam-weighted blend of the two partners' targets.
            use_mixup = train and mixup_alpha > 0.0
            if use_mixup:
                x_in, perm, lam = mixup_batch(x, mixup_alpha, rng=mixup_rng)
            else:
                x_in = x

            cls_logits, reg_out = model(x_in)

            if use_mixup:
                cls_loss = lam * cls_criterion(cls_logits, y) + (1.0 - lam) * cls_criterion(cls_logits, y[perm])
                reg_loss = lam * reg_criterion(reg_out, reg_y) + (1.0 - lam) * reg_criterion(reg_out, reg_y[perm])
            else:
                cls_loss = cls_criterion(cls_logits, y)
                reg_loss = reg_criterion(reg_out, reg_y)
            loss = cls_loss + reg_loss_weight * reg_loss

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * x.size(0)
            total_cls += float(cls_loss.item()) * x.size(0)
            total_reg += float(reg_loss.item()) * x.size(0)
            # For metrics we always evaluate the *un-mixed* inputs' predictions,
            # so re-run the batch cleanly when mixup perturbed it.
            if use_mixup:
                with torch.no_grad():
                    cls_logits, reg_out = model(x)
            all_probs.append(logits_to_probs(cls_logits, cls_mode).detach().cpu().numpy())
            all_labels.append(y.cpu().numpy())
            all_reg_pred.append(reg_out.detach().cpu().numpy())
            all_reg_true.append(reg_y.cpu().numpy())
            all_sids.extend(sid.tolist() if torch.is_tensor(sid) else list(sid))

    all_probs = np.concatenate(all_probs, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    all_reg_pred = np.concatenate(all_reg_pred, axis=0)
    all_reg_true = np.concatenate(all_reg_true, axis=0)
    n = len(loader.dataset)
    run_epoch.last_parts = (total_cls / n, total_reg / n)
    return total_loss / n, all_sids, all_probs, all_labels, all_reg_pred, all_reg_true


def save_checkpoint(checkpoint_dir, fold_id, model, model_type, train_ds, window, stride, best_f1, val_ids, cls_mode="ce", head_out=None, extra=None):
    """Save everything needed to restore this fold's model and re-run inference on raw samples."""
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    path = checkpoint_dir / f"fold_{fold_id}.pt"
    torch.save(
        {
            "fold_id": fold_id,
            "model_type": model_type,
            "model_state_dict": model.state_dict(),
            "in_channels": train_ds.num_channels,
            # num_classes here is the model's head width: K-1 for CORN, K for softmax.
            "num_classes": head_out if head_out is not None else len(CLASSES),
            "num_reg_targets": len(REGRESSION_TARGETS),
            "window": window,
            "stride": stride,
            "stats": train_ds.stats,
            "reg_stats": train_ds.reg_stats,
            "val_sample_ids": val_ids,
            "best_f1": best_f1,
            "cls_mode": cls_mode,
            "feature_names": train_ds.feature_names,
            **(extra or {}),
        },
        path,
    )
    print(f"  fold {fold_id}: saved checkpoint to {path}")


def check_input_shape(train_ds, val_ds, window):
    """Fail fast if the windowed tensors don't match what the model is about to be built for."""
    assert train_ds.num_channels == val_ds.num_channels, (
        f"channel mismatch: train has {train_ds.num_channels} channels, val has {val_ds.num_channels}"
    )
    assert train_ds.windows.shape[1] == window, (
        f"train windows length {train_ds.windows.shape[1]} != requested window {window}"
    )
    assert val_ds.windows.shape[1] == window, (
        f"val windows length {val_ds.windows.shape[1]} != requested window {window}"
    )
    x, _, _, _ = train_ds[0]
    assert x.shape == (train_ds.num_channels, window), f"unexpected sample shape {tuple(x.shape)}"
    print(
        f"  input shape: channels={train_ds.num_channels}  window={window}  "
        f"train_windows={len(train_ds)}  val_windows={len(val_ds)}"
    )


def evaluate(model, loader, cls_criterion, reg_criterion, device, reg_loss_weight, cls_mode, reg_std, reg_mean):
    loss, sids, probs, labels, rp, rt = run_epoch(
        model, loader, cls_criterion, reg_criterion, None, device, False, reg_loss_weight, cls_mode=cls_mode)
    ordered, y_true, y_pred, rt_agg, rp_agg = aggregate_to_samples(sids, probs, labels, rp, rt)
    probs_by = {}
    for sid, p in zip(sids, probs):
        probs_by.setdefault(sid, []).append(p)
    mean_probs = np.stack([np.mean(probs_by[s], axis=0) for s in ordered])
    return {
        "loss": loss, "ordered": ordered, "y_true": y_true, "y_pred": y_pred, "probs": mean_probs,
        "reg_true": rt_agg * reg_std + reg_mean, "reg_pred": rp_agg * reg_std + reg_mean,
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


def train_fold(dataset_dir, fold_table, fold_id, model_type, window, stride, epochs, patience, batch_size, lr, device,
               reg_loss_weight, checkpoint_dir=None, cls_mode="ce", augment=False, mixup_alpha=0.0,
               seed=0, select_on="inner", inner_frac=0.2, es_metric="loss", static=False, channels=None,
               folds_file=None, physics_aug=False, model_kwargs=None, hybrid="none"):
    """Train one outer fold.

    select_on="inner" (V7 default): early stopping and best-checkpoint
    selection use an inner validation split carved from the outer training
    units; the outer fold is evaluated exactly once at the end.
    select_on="outer" reproduces V6, where the reported fold itself drove early
    stopping and checkpoint selection (optimistically biased).
    """
    outer_val_ids = [s for s, r in fold_table.items() if r["fold"] == fold_id]
    train_ids = [s for s, r in fold_table.items() if r["fold"] != fold_id]
    if select_on == "inner":
        fit_ids, sel_ids = inner_split(train_ids, fold_table, inner_frac, seed * 1000 + fold_id)
    else:
        fit_ids, sel_ids = train_ids, outer_val_ids

    names = feature_names(static) if channels is None else [c for c in feature_names(static) if c in channels]
    phys = None
    if hybrid != "none":  # physics model fitted on the fit units only (never on select/test units)
        phys = PhysicsModel().fit(dataset_dir, fit_ids, fold_table, window, stride)
        names = names + PHYS_NAMES
    protect = tuple(i for i, c in enumerate(names) if c in CONSTANT_CHANNELS or c in PHYS_NAMES)
    physics = tuple(i for i, c in enumerate(names) if c in ("Power", "Energy")) if physics_aug else ()
    augmenter = WindowAugment(protect_idx=protect, physics_idx=physics, seed=seed * 1000 + fold_id) if augment else None

    ds_kw = dict(window=window, stride=stride, static=static, channels=channels, folds_file=folds_file, phys=phys)
    train_ds = RefrigeratorWindowDataset(dataset_dir, fit_ids, augment=augmenter, **ds_kw)
    sel_ds = RefrigeratorWindowDataset(dataset_dir, sel_ids, stats=train_ds.stats, reg_stats=train_ds.reg_stats, **ds_kw)
    test_ds = RefrigeratorWindowDataset(dataset_dir, outer_val_ids, stats=train_ds.stats, reg_stats=train_ds.reg_stats, **ds_kw)
    check_input_shape(train_ds, test_ds, window)
    print(f"  units: fit={len(fit_ids)} select={len(sel_ids)} ({select_on}) test={len(outer_val_ids)}")

    g = torch.Generator().manual_seed(seed * 1000 + fold_id)
    # drop a trailing batch of exactly 1 window: BatchNorm cannot train on it (e.g. rocket). Any other
    # batch layout is unchanged, so runs without that edge case are bit-identical to before.
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=g,
                              drop_last=(len(train_ds) % batch_size == 1))
    sel_loader = DataLoader(sel_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    num_classes = len(CLASSES)
    head_out = num_classes - 1 if cls_mode == "corn" else num_classes
    n_phys = len(PHYS_NAMES) if phys is not None else 0
    model = build_model(
        model_type, window=window,
        in_channels=train_ds.num_channels - n_phys, num_classes=head_out, num_reg_targets=len(REGRESSION_TARGETS),
        **(model_kwargs or {}),
    )
    if phys is not None:
        pm, ps = train_ds.stats
        model = HybridWrapper(model, train_ds.num_channels - n_phys, hybrid, pm[-n_phys:], ps[-n_phys:],
                              *train_ds.reg_stats, head_out=head_out, n_reg=len(REGRESSION_TARGETS))
        print(f"  hybrid={hybrid}: physics channels {PHYS_NAMES}")
    model = model.to(device)
    n_params = count_parameters(model)

    if cls_mode == "corn":
        cls_criterion = lambda logits, target: corn_loss(logits, target, num_classes)
    else:
        cls_criterion = nn.CrossEntropyLoss(weight=class_weights_from_labels(train_ds.labels, num_classes, device))
    reg_criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    reg_mean, reg_std = train_ds.reg_stats
    mixup_rng = np.random.default_rng(seed * 1000 + fold_id + 7)

    best_score, best_state, best_epoch = None, None, 0
    epochs_without_improvement = 0
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        train_loss, *_ = run_epoch(
            model, train_loader, cls_criterion, reg_criterion, optimizer, device, True, reg_loss_weight,
            cls_mode=cls_mode, mixup_alpha=mixup_alpha, mixup_rng=mixup_rng,
        )
        ev = evaluate(model, sel_loader, cls_criterion, reg_criterion, device, reg_loss_weight, cls_mode, reg_std, reg_mean)
        # higher is better
        score = -ev["loss"] if es_metric == "loss" else ev["macro_f1"]
        if best_score is None or score > best_score:
            best_score, best_epoch = score, epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        print(f"  fold {fold_id} epoch {epoch:02d}  train_loss={train_loss:.3f}  "
              f"sel_loss={ev['loss']:.3f}  sel_macroF1={ev['macro_f1']:.3f}")
        if epochs_without_improvement >= patience:
            print(f"  fold {fold_id}: early stopping at epoch {epoch} (best epoch {best_epoch})")
            break
    train_time = time.time() - t0

    model.load_state_dict(best_state)
    test = evaluate(model, test_loader, cls_criterion, reg_criterion, device, reg_loss_weight, cls_mode, reg_std, reg_mean)
    info = {"n_params": n_params, "train_time_s": train_time, "best_epoch": best_epoch,
            "n_fit": len(fit_ids), "n_select": len(sel_ids)}
    print(f"  fold {fold_id}: params={n_params:,}  train_time={train_time:.1f}s  test macroF1={test['macro_f1']:.3f}")

    if checkpoint_dir is not None:
        save_checkpoint(checkpoint_dir, fold_id, model, model_type, train_ds, window, stride, best_score,
                        outer_val_ids, cls_mode=cls_mode, head_out=head_out,
                        extra={"static": static, "channels": channels, "model_kwargs": model_kwargs or {},
                               "hybrid": hybrid})
    return model, test, info


def print_regression_metrics(name, y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = root_mean_squared_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    print(f"{name}:  MAE={mae:.3f}  RMSE={rmse:.3f}  R2={r2:.3f}")
    return {"mae": mae, "rmse": rmse, "r2": r2}


def add_arguments(parser):
    """Register train's CLI arguments onto `parser` (own top-level parser or a subparser)."""
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument(
        "--model", choices=sorted(MODEL_TYPES), default="tcn",
        help=(
            "backbone to train: 'tcn' (dilated conv + global average pooling), "
            "'kmean' (dilated conv + soft k-means/NetVLAD pooling), "
            "'wavenet' (causal gated dilated convs, WaveNet-style), "
            "'scinet' (recursive even/odd split-convolve-interact tree, SCINet-style), "
            "'lstm' (stacked bidirectional LSTM recurrent baseline), "
            "'rnn' (stacked bidirectional plain Elman RNN recurrent baseline), "
            "'gru' (stacked bidirectional GRU recurrent baseline), "
            "'autoformer' (Autoformer-style: FFT auto-correlation + series decomposition), "
            "'informer' (Informer-style: ProbSparse attention + self-attention distilling), "
            "'itransformer' (iTransformer-style: self-attention across variate tokens, not timesteps), "
            "'ast' (Adversarial Sparse Transformer generator: sparsemax self-attention), "
            "'conformer' (Conformer-style, Gulati et al. 2020: self-attention + depthwise conv in every block), "
            "'conformer_ltsf' (Conformer-style, Li et al. 2023: FFT multivariate correlation + SIRN), "
            "'scaleformer' (Scaleformer-style: iterative coarse-to-fine multi-scale refinement + cross-scale normalization), "
            "'crossformer' (Crossformer-style: dimension-segment-wise embedding + two-stage cross-time/cross-dimension attention), or "
            "'gnn' (Graph Convolutional Network: channels as graph nodes, self-adaptive adjacency + graph/temporal convolution)"
        ),
    )
    parser.add_argument("--window", type=int, default=360, help="window length in samples (rows)")
    parser.add_argument("--stride", type=int, default=90, help="window stride in samples (rows)")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--reg-loss-weight", type=float, default=1.0, help="weight of regression loss vs classification loss")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint-dir", default="checkpoints", help="directory to save per-fold checkpoints")
    # --- Group 2 enhancements ---
    parser.add_argument(
        "--augment", action="store_true",
        help="enable time-series augmentation (jitter/scale/time-warp/window-warp) on the TRAIN split only",
    )
    parser.add_argument(
        "--mixup-alpha", type=float, default=0.0,
        help="MixUp Beta(alpha, alpha) strength; 0 disables MixUp. Try 0.2-0.4.",
    )
    parser.add_argument(
        "--cls-loss", choices=["ce", "corn"], default="ce",
        help="classification loss: 'ce' (weighted cross-entropy) or 'corn' (rank-consistent ordinal loss for A<B<...<F)",
    )
    # --- V7: validation protocol / reviewer-requested experiments ---
    parser.add_argument("--folds-file", default=None,
                        help="CSV (sample,fold) overriding the folds in cv_folds.csv, e.g. from make_folds.py")
    parser.add_argument("--select-on", choices=["inner", "outer"], default="inner",
                        help="data used for early stopping/checkpoint selection: inner split of the training "
                             "units (unbiased, default) or the reported outer fold (V6 behaviour, biased)")
    parser.add_argument("--inner-frac", type=float, default=0.2)
    parser.add_argument("--es-metric", choices=["loss", "macro_f1"], default="loss",
                        help="early-stopping criterion on the selection split (loss = cls + w*reg, both tasks)")
    parser.add_argument("--static", action="store_true", help="append Vol A, Vol B, Defrost constant channels")
    parser.add_argument("--channels", nargs="+", default=None,
                        help="keep only these channels, e.g. --channels Ambient 'Temp A' 'Temp B' Power 'Is Dual'")
    parser.add_argument("--drop-channels", nargs="+", default=None, help="drop these channels (ablation)")
    parser.add_argument("--physics-aug", action="store_true",
                        help="no scaling/time-warping on Power and Energy (label-consistent augmentation)")
    parser.add_argument("--autoformer-keep-trend", action="store_true")
    parser.add_argument("--hybrid", choices=["none", "residual", "features"], default="none",
                        help="physics+DL hybrid: 'residual' = physics prediction + learned correction, "
                             "'features' = physics features fed to the heads (see hybrid.py)")
    parser.add_argument("--oof-out", default=None, help="append per-unit out-of-fold predictions to this CSV")
    parser.add_argument("--tag", default="", help="free-text run tag written to the OOF CSV")
    return parser


def resolve_channels(args):
    names = feature_names(getattr(args, "static", False))
    keep = getattr(args, "channels", None)
    drop = getattr(args, "drop_channels", None)
    if keep is None and not drop:
        return None
    keep = list(names) if keep is None else [c for c in names if c in keep]
    if drop:
        keep = [c for c in keep if c not in drop]
    return keep


def write_oof(path, rows):
    path = Path(path)
    new = not path.exists()
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        if new:
            w.writeheader()
        w.writerows(rows)


def run(args):
    """Run the full 5-fold CV training + evaluation given parsed args (see add_arguments)."""
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")
    print(f"model: {args.model}")
    print(f"cls_loss: {args.cls_loss}  augment: {args.augment}  mixup_alpha: {args.mixup_alpha}")

    fold_table = load_fold_table(args.dataset, getattr(args, "folds_file", None))
    fold_ids = sorted({r["fold"] for r in fold_table.values()})
    channels = resolve_channels(args)
    model_kwargs = {"keep_trend": True} if getattr(args, "autoformer_keep_trend", False) else {}
    print(f"channels: {channels or feature_names(getattr(args, 'static', False))}")
    print(f"selection: {getattr(args, 'select_on', 'inner')}  es_metric: {getattr(args, 'es_metric', 'loss')}")

    all_true, all_pred = [], []
    all_reg_true, all_reg_pred = [], []
    oof_rows, infos = [], []
    for fold_id in fold_ids:
        print(f"\n=== Fold {fold_id} ===")
        _, test, info = train_fold(
            args.dataset, fold_table, fold_id, args.model,
            window=args.window, stride=args.stride,
            epochs=args.epochs, patience=args.patience,
            batch_size=args.batch_size, lr=args.lr, device=device,
            reg_loss_weight=args.reg_loss_weight,
            checkpoint_dir=args.checkpoint_dir,
            cls_mode=args.cls_loss, augment=args.augment, mixup_alpha=args.mixup_alpha,
            seed=args.seed, select_on=getattr(args, "select_on", "inner"),
            inner_frac=getattr(args, "inner_frac", 0.2), es_metric=getattr(args, "es_metric", "loss"),
            static=getattr(args, "static", False), channels=channels,
            folds_file=getattr(args, "folds_file", None), physics_aug=getattr(args, "physics_aug", False),
            model_kwargs=model_kwargs, hybrid=getattr(args, "hybrid", "none"),
        )
        infos.append(info)
        y_true, y_pred, reg_true, reg_pred = test["y_true"], test["y_pred"], test["reg_true"], test["reg_pred"]
        all_true.extend(y_true)
        all_pred.extend(y_pred)
        all_reg_true.append(reg_true)
        all_reg_pred.append(reg_pred)
        for k, sid in enumerate(test["ordered"]):
            row = {"tag": getattr(args, "tag", ""), "model": args.model, "seed": args.seed, "fold": fold_id,
                   "sample": sid, "y_true": int(y_true[k]), "y_pred": int(y_pred[k]),
                   "iee_true": float(reg_true[k, 0]), "iee_pred": float(reg_pred[k, 0]),
                   "energy_true": float(reg_true[k, 1]), "energy_pred": float(reg_pred[k, 1])}
            for c, p in zip(CLASSES, test["probs"][k]):
                row[f"p_{c}"] = float(p)
            oof_rows.append(row)

    if getattr(args, "oof_out", None):
        write_oof(args.oof_out, oof_rows)

    all_true = np.array(all_true)
    all_pred = np.array(all_pred)
    all_reg_true = np.concatenate(all_reg_true, axis=0)
    all_reg_pred = np.concatenate(all_reg_pred, axis=0)

    print("\n=== Overall 5-fold CV results (sample-level, out-of-fold predictions) ===")
    print(f"n samples: {len(all_true)}")

    print("\n--- class ---")
    print(f"accuracy: {(all_true == all_pred).mean():.3f}")
    print(f"balanced accuracy: {balanced_accuracy_score(all_true, all_pred):.3f}")
    print(f"macro F1: {f1_score(all_true, all_pred, average='macro', zero_division=0):.3f}")
    print()
    print(classification_report(all_true, all_pred, labels=list(range(len(CLASSES))), target_names=CLASSES, zero_division=0))
    print("confusion matrix (rows=true, cols=pred), classes:", CLASSES)
    print(confusion_matrix(all_true, all_pred, labels=list(range(len(CLASSES)))))

    print("\n--- IEE value ---")
    iee_metrics = print_regression_metrics("IEE value", all_reg_true[:, 0], all_reg_pred[:, 0])

    print("\n--- Energy daily ---")
    energy_metrics = print_regression_metrics("Energy daily", all_reg_true[:, 1], all_reg_pred[:, 1])

    return {
        "accuracy": float((all_true == all_pred).mean()),
        "balanced_accuracy": float(balanced_accuracy_score(all_true, all_pred)),
        "macro_f1": float(f1_score(all_true, all_pred, average="macro", zero_division=0)),
        "iee_mae": float(iee_metrics["mae"]), "iee_r2": float(iee_metrics["r2"]),
        "energy_mae": float(energy_metrics["mae"]), "energy_r2": float(energy_metrics["r2"]),
        "iee_rmse": float(iee_metrics["rmse"]), "energy_rmse": float(energy_metrics["rmse"]),
        "mean_abs_class_error": float(np.abs(all_true - all_pred).mean()),
        "n_params": int(infos[0]["n_params"]),
        "train_time_s_per_fold": float(np.mean([i["train_time_s"] for i in infos])),
    }


def main():
    parser = argparse.ArgumentParser(description="5-fold CV multi-task training: class + IEE value + Energy daily")
    add_arguments(parser)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
