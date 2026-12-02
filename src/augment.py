"""Time-series augmentation and ordinal-classification utilities.

Two Group-2 enhancements live here, both opt-in and both leaving the 20
backbones in model.py untouched:

  * Window-level augmentations (jitter, scaling, time-warp, window-warp) plus
    batch-level MixUp -- applied ONLY to training windows, never validation.
  * CORN ordinal loss (Shi, Cao & Raschka, 2023) -- a rank-consistent
    ordinal-regression head/loss for the naturally ordered classes A<B<...<F,
    so that predicting D when the truth is A is penalised more than predicting
    B. Uses num_classes-1 output logits; the backbones need no change beyond
    being built with num_classes-1 when ordinal mode is on.

Augmentation design notes specific to this dataset (see dataset.py):
  * The `Is Dual` channel is a constant binary flag -- it is never augmented.
  * The `Energy` channel is de-trended per window to start at 0; magnitude
    scaling of it is fine but jitter is kept small so the monotone-ish ramp
    is not destroyed.
Both protections are handled by passing the channel indices in.
"""

import numpy as np
import torch


# ----------------------------------------------------------------------
# Per-window augmentations (operate on a (C, T) float array/tensor)
# ----------------------------------------------------------------------
class WindowAugment:
    """Stochastic per-window augmentation for multivariate time series.

    Applied inside Dataset.__getitem__ on the *normalized* (C, T) window.
    Each transform fires independently with probability `p`. `protect_idx`
    lists channels that must never be altered (e.g. the Is Dual flag).
    """

    def __init__(
        self, p=0.5, jitter_sigma=0.03, scale_sigma=0.1,
        time_warp_sigma=0.2, time_warp_knots=4, window_warp_ratio=0.1,
        window_warp_scales=(0.5, 2.0), protect_idx=(), seed=None, physics_idx=(),
    ):
        """physics_idx (V7): channels that only receive jitter -- no amplitude
        scaling and no time/window warping. Scaling Power by N(1, 0.1) or
        stretching the time axis changes the energy *rate* in the window while
        the IEE / daily-energy labels stay fixed, i.e. it creates
        label-inconsistent regression examples. Pass the Power and Energy
        indices here for the physics-consistent augmentation variant.
        """
        self.p = p
        self.jitter_sigma = jitter_sigma
        self.scale_sigma = scale_sigma
        self.time_warp_sigma = time_warp_sigma
        self.time_warp_knots = time_warp_knots
        self.window_warp_ratio = window_warp_ratio
        self.window_warp_scales = window_warp_scales
        self.protect_idx = set(protect_idx)
        self.physics_idx = set(physics_idx)
        # V7: seeded so that a run's "seed" really controls augmentation too
        # (V6 used seed=None -> different augmentation on every run).
        self.rng = np.random.default_rng(seed)

    def _fire(self):
        return self.rng.random() < self.p

    def _protect_mask(self, c, extra=()):
        mask = np.ones(c, dtype=bool)
        for i in set(self.protect_idx) | set(extra):
            if 0 <= i < c:
                mask[i] = False
        return mask

    def jitter(self, x, m):
        noise = self.rng.normal(0.0, self.jitter_sigma, size=x.shape).astype(np.float32)
        x[m] = x[m] + noise[m]
        return x

    def scaling(self, x, m):
        # one multiplicative factor per (unprotected) channel
        factors = self.rng.normal(1.0, self.scale_sigma, size=(x.shape[0], 1)).astype(np.float32)
        x[m] = x[m] * factors[m]
        return x

    def time_warp(self, x, m):
        # smooth non-linear resampling of the time axis, shared across channels
        c, t = x.shape
        knots = self.time_warp_knots
        orig_steps = np.linspace(0, t - 1, num=knots + 2)
        warp = self.rng.normal(1.0, self.time_warp_sigma, size=knots + 2).astype(np.float64)
        warp[0] = warp[-1] = 1.0
        cum = np.cumsum(warp)
        cum = (cum - cum[0]) / (cum[-1] - cum[0]) * (t - 1)  # monotone 0..t-1
        new_axis = np.interp(np.arange(t), orig_steps, cum)
        base = np.arange(t)
        out = x.copy()
        for ch in range(c):
            if m[ch]:
                out[ch] = np.interp(base, new_axis, x[ch]).astype(np.float32)
        return out

    def window_warp(self, x, m):
        # pick a contiguous sub-window, speed it up or slow it down, splice back
        c, t = x.shape
        warp_size = max(2, int(round(t * self.window_warp_ratio)))
        if warp_size >= t - 1:
            return x
        start = self.rng.integers(1, t - warp_size)
        end = start + warp_size
        scale = float(self.rng.choice(self.window_warp_scales))
        new_len = max(2, int(round(warp_size * scale)))
        out = np.empty_like(x)
        for ch in range(c):
            if not m[ch]:
                out[ch] = x[ch]
                continue
            seg = x[ch, start:end]
            warped = np.interp(
                np.linspace(0, warp_size - 1, num=new_len),
                np.arange(warp_size), seg,
            ).astype(np.float32)
            combined = np.concatenate([x[ch, :start], warped, x[ch, end:]])
            # resample the spliced signal back to the original length T
            out[ch] = np.interp(
                np.linspace(0, len(combined) - 1, num=t),
                np.arange(len(combined)), combined,
            ).astype(np.float32)
        return out

    def __call__(self, x):
        """x: (C, T) float32 numpy array (already normalized). Returns (C, T)."""
        x = np.array(x, dtype=np.float32, copy=True)
        m = self._protect_mask(x.shape[0])
        m_shape = self._protect_mask(x.shape[0], extra=self.physics_idx)
        if self._fire():
            x = self.jitter(x, m)
        if self._fire():
            x = self.scaling(x, m_shape)
        if self._fire():
            x = self.time_warp(x, m_shape)
        if self._fire():
            x = self.window_warp(x, m_shape)
        return x


# ----------------------------------------------------------------------
# MixUp (batch level -- lives in the training loop, not the Dataset)
# ----------------------------------------------------------------------
def mixup_batch(x, alpha, generator=None, rng=None):
    """Convex-combine a batch with a shuffled copy of itself.

    Returns (mixed_x, index_perm, lam). Labels are mixed by the caller using
    the same lam / perm so both the classification and regression targets
    stay consistent.
    """
    if alpha <= 0:
        idx = torch.arange(x.size(0), device=x.device)
        return x, idx, 1.0
    # V7: lam drawn from the run's seeded generator (V6: unseeded default_rng())
    rng = rng if rng is not None else np.random.default_rng()
    lam = float(rng.beta(alpha, alpha))
    idx = torch.randperm(x.size(0), device=x.device, generator=generator)
    mixed = lam * x + (1.0 - lam) * x[idx]
    return mixed, idx, lam


# ----------------------------------------------------------------------
# CORN ordinal loss (Shi, Cao & Raschka, 2023)
# ----------------------------------------------------------------------
def corn_loss(logits, targets, num_classes):
    """Rank-consistent CORN loss.

    `logits`: (B, num_classes-1) raw outputs -- rank k models P(y > k | y >= k).
    `targets`: (B,) integer class indices in [0, num_classes-1].

    CORN trains each rank-k output only on the conditional subset {y >= k},
    which gives rank-monotone probabilities without the label-imbalance issues
    of the older CORAL formulation.

    MixUp + CORN (how train.py combines them, for the paper): the mixed input
    x~ = lam*x_i + (1-lam)*x_j is scored once, and the loss is interpolated,
        L = lam * L_CORN(f(x~), y_i) + (1-lam) * L_CORN(f(x~), y_j),
    where each term builds its own conditional masks {y >= k} and binary
    targets 1[y > k] from the *hard* label of that partner. No fractional
    class label is ever formed, so the conditional subsets stay well defined.
    """
    device = logits.device
    total = 0.0
    num_terms = 0
    for k in range(num_classes - 1):
        mask = targets >= k                 # conditional training set for rank k
        if mask.sum() == 0:
            continue
        bin_label = (targets[mask] > k).float()
        logit_k = logits[mask, k]
        total = total + torch.nn.functional.binary_cross_entropy_with_logits(
            logit_k, bin_label, reduction="sum"
        )
        num_terms += int(mask.sum().item())
    if num_terms == 0:
        return torch.zeros((), device=device, requires_grad=True)
    return total / num_terms


def corn_logits_to_probs(logits):
    """Convert (B, K-1) CORN logits to (B, K) class probabilities.

    P(y > k) is the cumulative product of the per-rank sigmoids (rank
    consistency); class probabilities are the successive differences.
    """
    probs_gt = torch.sigmoid(logits)                       # P(y > k | y >= k)
    cum = torch.cumprod(probs_gt, dim=1)                   # P(y > k)
    b = logits.size(0)
    ones = torch.ones(b, 1, device=logits.device)
    zeros = torch.zeros(b, 1, device=logits.device)
    p_gt = torch.cat([ones, cum], dim=1)                  # P(y > -1)=1 ... P(y > K-1)
    p_gt_next = torch.cat([cum, zeros], dim=1)
    return (p_gt - p_gt_next).clamp(min=0.0)              # (B, K), sums ~ 1


def corn_predict(logits):
    """Class index prediction from CORN logits: count how many ranks pass 0.5."""
    return (torch.sigmoid(logits) > 0.5).sum(dim=1)
