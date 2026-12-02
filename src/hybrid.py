"""Physics + deep-learning hybrid (revision, option C).

The physics part is exactly the two strongest transparent baselines, computed
from the same 6-h windows the networks see (baselines.unit_features with
window_rows = window) and refitted on the TRAINING units of each fold:

    iee_phys     iee_linear: ridge on log IEE ~ energy slope, volumes, config, ambient
    energy_phys  energy_power24: mean power x 24 h (no fitting)
    log_p24, log_vol, defrost, mean_amb, mean_ta   (physical features)

They are handed to the network as constant extra channels (one value per unit).

HybridWrapper splits those channels off before the backbone, so any of the 20
backbones is used unchanged:

    mode "residual": regression = physics prediction + network output (the
                     network learns the correction); class logits get a
                     linear term of the physics features
    mode "features": the physics features enter both heads through a linear
                     term, with no fixed physics offset

Everything that is fitted (ridge / linear physics model, channel statistics)
uses the fold's fit units only, so the outer test fold stays untouched.
"""

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


PHYS_NAMES = ["iee_phys", "energy_phys", "log_p24", "log_vol", "defrost", "mean_amb", "mean_ta"]


_FEAT_CACHE = {}


def unit_phys_features(dataset_dir, sid, window, stride):
    """Unit-level physical features over the same windows the network sees (= baselines.py --window-rows)."""
    from baselines import unit_features
    key = (str(dataset_dir), sid, window, stride)
    if key not in _FEAT_CACHE:
        _FEAT_CACHE[key] = unit_features(dataset_dir, sid, window_rows=window, stride=stride)
    return _FEAT_CACHE[key]


IEE_COLS = ["energy_slope24", "vol_a", "vol_b", "is_dual", "defrost", "mean_amb"]


def _iee_x(fs):
    """Exactly the design matrix of the iee_linear baseline (baselines.py)."""
    X = np.array([[f[c] for c in IEE_COLS] for f in fs], dtype=float)
    log_e = np.log(np.clip(X[:, 0], 1e-6, None))
    log_v = np.log(np.clip(X[:, 1] + X[:, 2], 1e-6, None))
    return np.column_stack([X, log_e, log_v])


class PhysicsModel:
    """The two strongest transparent baselines, refitted on the fold's fit units:
    IEE = iee_linear (ridge on log IEE), daily energy = energy_power24 (mean power x 24 h, no fitting)."""

    def fit(self, dataset_dir, sample_ids, fold_table, window, stride):
        fs = [unit_phys_features(dataset_dir, s, window, stride) for s in sample_ids]
        y = np.log([fold_table[s]["iee_value"] for s in sample_ids])
        self.iee = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13))).fit(_iee_x(fs), y)
        return self

    def unit_vector(self, dataset_dir, sid, window, stride):
        f = unit_phys_features(dataset_dir, sid, window, stride)
        iee = float(np.exp(self.iee.predict(_iee_x([f]))[0]))
        return np.array([iee, f["energy_power24"], np.log(max(f["energy_power24"], 1e-3)),
                         np.log(max(f["vol_a"] + f["vol_b"], 1e-3)), f["defrost"], f["mean_amb"], f["mean_ta"]],
                        dtype=np.float32)

    def channels(self, dataset_dir, sid, window, stride, n_windows):
        """(n_windows, len(PHYS_NAMES)): the unit's physics vector, identical for all its windows."""
        return np.tile(self.unit_vector(dataset_dir, sid, window, stride), (n_windows, 1))


class HybridWrapper(nn.Module):
    """backbone(x[:, :C]) + physics terms from the last len(PHYS_NAMES) (constant) channels."""

    def __init__(self, backbone, n_base, mode, phys_mean, phys_std, reg_mean, reg_std, head_out, n_reg=2):
        super().__init__()
        assert mode in ("residual", "features")
        self.backbone, self.n_base, self.mode = backbone, n_base, mode
        n_phys = len(PHYS_NAMES)
        # standardisation of the physics channels (dataset stats) and of the regression targets
        self.register_buffer("phys_mean", torch.as_tensor(np.asarray(phys_mean), dtype=torch.float32))
        self.register_buffer("phys_std", torch.as_tensor(np.asarray(phys_std), dtype=torch.float32))
        self.register_buffer("reg_mean", torch.as_tensor(np.asarray(reg_mean), dtype=torch.float32))
        self.register_buffer("reg_std", torch.as_tensor(np.asarray(reg_std), dtype=torch.float32))
        self.cls_lin = nn.Linear(n_phys, head_out)
        self.reg_lin = nn.Linear(n_phys, n_reg)
        for lin in (self.cls_lin, self.reg_lin):  # start from the backbone (+ physics offset)
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)

    def forward(self, x):
        z = x[:, self.n_base:, :].mean(dim=-1)            # (B, n_phys), standardised
        logits, reg = self.backbone(x[:, :self.n_base, :])
        logits = logits + self.cls_lin(z)
        reg = reg + self.reg_lin(z)
        if self.mode == "residual":
            raw = z[:, :2] * self.phys_std[:2] + self.phys_mean[:2]   # (iee_phys, energy_phys)
            reg = reg + (raw - self.reg_mean) / self.reg_std           # targets order: IEE, energy
        return logits, reg
