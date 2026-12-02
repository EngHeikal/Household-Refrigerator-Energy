"""Dilated 1D-CNN classifiers for windowed refrigerator signals.

Three interchangeable backbones share the same task heads:

  - RefrigeratorCNN        ("tcn"):     plain dilated-conv stack, global
    average pooling.
  - RefrigeratorKMeanCNN   ("kmean"):   same dilated-conv stack, but pooled
    with learnable soft k-means (NetVLAD-style) pooling, which clusters
    timesteps into K modes (e.g. compressor on/off) and encodes each window
    as its offset from every cluster centroid.
  - RefrigeratorWaveNetCNN ("wavenet"): causal dilated convs with gated
    (tanh * sigmoid) activations and residual/skip connections, WaveNet-style
    — better suited to capturing sharp, causal transients like compressor
    on/off edges than the symmetric-padding ConvBlock stack.
  - RefrigeratorSCINet     ("scinet"):  SCINet-style backbone. Recursively
    splits the sequence into even/odd timesteps, lets each half modulate and
    update the other through small conv modules, then interleaves them back
    to the original order — repeated for a few binary-tree levels. This lets
    the model exchange information across down-sampled temporal resolutions
    without losing sample-level ordering, unlike the fixed-dilation stacks
    above.
  - RefrigeratorLSTM       ("lstm"):    recurrent baseline. A stacked
    (optionally bidirectional) LSTM reads the window step-by-step and the
    final hidden state is fed to the same heads — no convolutions at all,
    useful as a point of comparison against the conv-based backbones.
  - RefrigeratorRNN        ("rnn"):     simpler recurrent baseline. Same
    shape as RefrigeratorLSTM but with a plain (tanh) Elman RNN in place of
    the LSTM cell — no gating, no cell state — to isolate how much of the
    LSTM's benefit comes from gating versus just being recurrent.
  - RefrigeratorGRU        ("gru"):     recurrent baseline between the two:
    a stacked (optionally bidirectional) GRU, which gates like the LSTM but
    without a separate cell state, at roughly two-thirds the parameters.
  - RefrigeratorAutoformer ("autoformer"): Autoformer-style transformer
    (Wu et al. 2021). Replaces self-attention with FFT-based auto-correlation
    that searches directly for the window's dominant periodicities (e.g. the
    compressor on/off duty cycle), and interleaves it with moving-average
    series decomposition so the encoder tracks the fast seasonal oscillation
    separately from the slow trend. Encoder-only (no forecasting decoder),
    since the task here is a single per-window class/regression prediction.
  - RefrigeratorInformer   ("informer"): Informer-style transformer (Zhou et
    al. 2021). Replaces full self-attention with ProbSparse attention, which
    samples each query's key-distribution to estimate how "peaked" (informative)
    it is and only computes exact attention for the top queries — the rest
    fall back to the mean value — approximating full attention in O(L log L).
    Encoder layers are interleaved with "self-attention distilling" conv +
    max-pool layers that halve the sequence length each time, so the encoder
    forms a pyramid over the window instead of keeping full resolution
    throughout like the Autoformer encoder above.
  - RefrigeratorITransformer ("itransformer"): iTransformer-style backbone
    (Liu et al. 2024). "Inverts" the usual setup: every backbone above treats
    each timestep as a token with channels as its features, whereas here each
    variate (Ambient, Temp A, Temp B, Power, Energy, Is Dual) is embedded
    whole -- its entire window trajectory projected to one token -- and plain
    self-attention runs across that handful of variate tokens, directly
    modelling cross-channel correlation instead of picking it up indirectly
    through channel-mixing convolutions/gates. Requires a fixed window length
    (the token embedding is a Linear(window, d_model)), unlike every other
    backbone here which is window-length-agnostic.
  - RefrigeratorAST        ("ast"):      Adversarial Sparse Transformer
    generator (Wu et al. 2020) -- the sparse-attention half only. Self-attention
    is normalized with sparsemax instead of softmax, so a query's attention
    weight over irrelevant timesteps is driven to *exactly* zero rather than
    softmax's everywhere-nonzero blur, forcing the model to commit to a
    handful of relevant timesteps at a time. (The paper's other half --
    adversarially training this generator against a sequence-level
    discriminator -- is a training-loop-level addition for fixing
    autoregressive forecasting's error accumulation, and isn't wired in here
    since this task has no autoregressive decoding step to stabilize.)
  - RefrigeratorConformer  ("conformer"): Conformer backbone (Gulati et al.
    2020, originally for speech recognition). Rather than picking either
    global self-attention or local convolution the way the backbones above
    do, each block runs both: a depthwise-conv module (tuned to short, local
    patterns like a compressor on/off transient) alongside multi-head
    self-attention (global context), sandwiched between two half-step
    ("macaron-style") feed-forward layers.
  - RefrigeratorConformerLTSF ("conformer_ltsf"): unrelated architecture that
    happens to share the same name -- Conformer for long-term time-series
    forecasting (Li et al. 2023, ICDE). Builds an input representation from
    FFT-based multivariate correlation (which variable is most informative
    at each timestep, via each channel's own auto-correlation) plus
    multiscale temporal features, then runs it through a Stationary and
    Instant Recurrent Network (SIRN): a GRU-gated global summary combined
    with sliding-window local attention, followed by repeated trend/seasonal
    re-decomposition whose accumulated trend is folded back in through a
    second GRU. The paper's forecasting-specific target-padded decoder and
    normalizing-flow output distribution are dropped, since this task
    predicts one class/regression outcome per window rather than a future
    sequence with uncertainty.
  - RefrigeratorScaleformer ("scaleformer"): Scaleformer (Shabani et al. 2023,
    ICLR) -- a scale-agnostic wrapper, not a new attention mechanism. The same
    weights are applied repeatedly from the coarsest temporal scale to the
    original resolution: at each step the (always freshly downsampled from
    the original window) input at that scale is combined with the previous
    step's output upsampled into it, both re-centered by their shared mean
    (cross-scale normalization, addressing the distribution shift that
    downsampling/upsampling otherwise causes between scales), then run
    through a small shared Transformer block. The paper demonstrates this
    wrapper around swappable backbones (Informer, Autoformer, FEDformer, ...)
    that already exist as their own dedicated entries in this file, so the
    inner block here is a small generic Transformer encoder rather than a
    duplicate of one of those -- this backbone is about the iterative
    multi-scale refinement loop itself.
  - RefrigeratorCrossformer ("crossformer"): Crossformer (Zhang & Yan, ICLR
    2023). Dimension-Segment-Wise (DSW) embedding splits each variable's
    window into fixed-length segments and embeds each into its own token, so
    the token grid keeps *both* "which timestep range" and "which variable"
    identity, unlike every backbone above which flattens one axis or the
    other. Two-Stage Attention layers alternate self-attention across each
    variable's own segments (cross-time) with router-mediated attention
    across variables at each segment (cross-dimension, a small fixed number
    of learnable tokens gather every variable's information and redistribute
    it, approximating full cross-variable attention in O(D) instead of
    O(D^2)); segment merging between layers halves the segment axis each
    time, forming a coarsening pyramid. Requires a fixed window length (like
    RefrigeratorITransformer), and drops the paper's hierarchical decoder
    (which forecasts and sums predictions at every scale), since this task
    predicts one outcome per window rather than a future sequence.
  - RefrigeratorGNN         ("gnn"):      Graph Convolutional Network. Treats
    each of the six channels (Ambient, Temp A, Temp B, Power, Energy, Is
    Dual) as a node in a graph and alternates per-node dilated temporal
    convolution with graph convolution (Kipf & Welling, 2017) across a
    self-adaptive, learned adjacency matrix (Graph WaveNet, Wu et al. 2019 --
    these channels have no predefined graph structure, so two learnable
    per-node embeddings derive a soft adjacency the model discovers on its
    own instead of requiring one). This models cross-channel dependency (e.g.
    how Power and Temp A covary through a compressor cycle) explicitly
    through graph message-passing, rather than picking it up only implicitly
    through convolutional/attention channel-mixing the way the backbones
    above do.
"""

import inspect

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, dilation, dropout):
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, padding=padding, dilation=dilation)
        self.bn = nn.BatchNorm1d(out_ch)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.drop(self.act(self.bn(self.conv(x))))


class KMeanPooling(nn.Module):
    """Soft k-means (NetVLAD-style) pooling over the time axis.

    Learns K cluster centroids in feature space. Each timestep is softly
    assigned to the K clusters (via a 1x1 conv + softmax), and the pooled
    descriptor is, per cluster, the assignment-weighted sum of residuals
    (feature - centroid). This captures multi-mode temporal behaviour
    (e.g. compressor on/off states) that a single global average washes out.

    Input: (B, C, T) -> output: (B, out_dim).
    """

    def __init__(self, in_ch, num_clusters, out_dim):
        super().__init__()
        self.num_clusters = num_clusters
        self.in_ch = in_ch
        self.assign = nn.Conv1d(in_ch, num_clusters, kernel_size=1)
        self.centroids = nn.Parameter(torch.randn(num_clusters, in_ch) * 0.01)
        self.project = nn.Linear(num_clusters * in_ch, out_dim)

    def forward(self, x):
        b, c, t = x.shape
        assign = F.softmax(self.assign(x), dim=1)  # (B, K, T)

        x_t = x.transpose(1, 2)  # (B, T, C)
        # residual of every timestep to every centroid, weighted by soft assignment
        vlad = torch.einsum("bkt,btc->bkc", assign, x_t)  # (B, K, C) assignment-weighted feature sum
        vlad = vlad - assign.sum(dim=2, keepdim=True) * self.centroids.unsqueeze(0)  # subtract weighted centroids

        vlad = F.normalize(vlad, p=2, dim=2)  # intra-normalize each cluster's residual
        vlad = vlad.reshape(b, -1)
        vlad = F.normalize(vlad, p=2, dim=1)
        return self.project(vlad)


class RefrigeratorCNN(nn.Module):
    """Input: (B, C_in, T) -> (class logits (B, num_classes), regression out (B, num_reg_targets)).

    Shared dilated-CNN backbone with two task-specific heads: one classifies
    the energy-efficiency class, the other regresses continuous targets
    (IEE value, Energy daily).
    """

    def __init__(self, in_channels=6, num_classes=6, num_reg_targets=2, channels=(32, 64, 64), dropout=0.3):
        super().__init__()
        blocks = []
        prev = in_channels
        for i, ch in enumerate(channels):
            blocks.append(ConvBlock(prev, ch, kernel_size=5, dilation=2**i, dropout=dropout))
            prev = ch
        self.blocks = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool1d(1)

        self.cls_head = nn.Sequential(
            nn.Linear(prev, prev // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(prev // 2, num_classes),
        )
        self.reg_head = nn.Sequential(
            nn.Linear(prev, prev // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(prev // 2, num_reg_targets),
        )

    def forward(self, x):
        h = self.blocks(x)
        h = self.pool(h).squeeze(-1)
        return self.cls_head(h), self.reg_head(h)


class RefrigeratorKMeanCNN(nn.Module):
    """Same dilated-CNN backbone as RefrigeratorCNN, with soft k-means (NetVLAD-style)
    pooling in place of global average pooling.

    Input: (B, C_in, T) -> (class logits (B, num_classes), regression out (B, num_reg_targets)).
    """

    def __init__(
        self, in_channels=6, num_classes=6, num_reg_targets=2, channels=(32, 64, 64),
        dropout=0.3, num_clusters=8,
    ):
        super().__init__()
        blocks = []
        prev = in_channels
        for i, ch in enumerate(channels):
            blocks.append(ConvBlock(prev, ch, kernel_size=5, dilation=2**i, dropout=dropout))
            prev = ch
        self.blocks = nn.Sequential(*blocks)
        self.num_clusters = num_clusters
        self.pool = KMeanPooling(prev, num_clusters=num_clusters, out_dim=prev)

        self.cls_head = nn.Sequential(
            nn.Linear(prev, prev // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(prev // 2, num_classes),
        )
        self.reg_head = nn.Sequential(
            nn.Linear(prev, prev // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(prev // 2, num_reg_targets),
        )

    def forward(self, x):
        h = self.blocks(x)
        h = self.pool(h)
        return self.cls_head(h), self.reg_head(h)


class WaveNetBlock(nn.Module):
    """One causal dilated gated-activation block with residual + skip connections.

    Input/output: (B, residual_ch, T) residual stream, plus a (B, skip_ch, T)
    skip contribution. Causal padding (left-only) ensures output at time t
    only depends on inputs at times <= t.
    """

    def __init__(self, residual_ch, skip_ch, kernel_size, dilation, dropout):
        super().__init__()
        self.causal_pad = (kernel_size - 1) * dilation
        self.filter_conv = nn.Conv1d(residual_ch, residual_ch, kernel_size, dilation=dilation)
        self.gate_conv = nn.Conv1d(residual_ch, residual_ch, kernel_size, dilation=dilation)
        self.residual_conv = nn.Conv1d(residual_ch, residual_ch, kernel_size=1)
        self.skip_conv = nn.Conv1d(residual_ch, skip_ch, kernel_size=1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x_pad = F.pad(x, (self.causal_pad, 0))
        f = torch.tanh(self.filter_conv(x_pad))
        g = torch.sigmoid(self.gate_conv(x_pad))
        z = self.drop(f * g)
        residual = self.residual_conv(z) + x
        skip = self.skip_conv(z)
        return residual, skip


class RefrigeratorWaveNetCNN(nn.Module):
    """WaveNet-style causal dilated-conv backbone: gated activations, residual +
    accumulated skip connections, global average pooling over the skip sum.

    Input: (B, C_in, T) -> (class logits (B, num_classes), regression out (B, num_reg_targets)).
    """

    def __init__(
        self, in_channels=6, num_classes=6, num_reg_targets=2,
        residual_channels=32, skip_channels=64, num_blocks=4, kernel_size=3, dropout=0.3,
    ):
        super().__init__()
        self.input_proj = nn.Conv1d(in_channels, residual_channels, kernel_size=1)
        self.blocks = nn.ModuleList(
            WaveNetBlock(residual_channels, skip_channels, kernel_size, dilation=2**i, dropout=dropout)
            for i in range(num_blocks)
        )
        self.head_conv = nn.Conv1d(skip_channels, skip_channels, kernel_size=1)
        self.pool = nn.AdaptiveAvgPool1d(1)

        prev = skip_channels
        self.cls_head = nn.Sequential(
            nn.Linear(prev, prev // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(prev // 2, num_classes),
        )
        self.reg_head = nn.Sequential(
            nn.Linear(prev, prev // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(prev // 2, num_reg_targets),
        )

    def forward(self, x):
        h = self.input_proj(x)
        skip_sum = 0.0
        for block in self.blocks:
            h, skip = block(h)
            skip_sum = skip_sum + skip
        out = F.relu(self.head_conv(F.relu(skip_sum)))
        out = self.pool(out).squeeze(-1)
        return self.cls_head(out), self.reg_head(out)


class SCIBlock(nn.Module):
    """One SCINet interactive-convolution node.

    Splits (B, C, T) into even/odd timesteps, lets each half rescale the
    other via an exponential gate learned by a small conv module, then lets
    each rescaled half update the other additively. Returns the two
    (B, C, T // 2) halves for further recursive splitting.
    """

    def __init__(self, channels, kernel_size=5, dropout=0.3, hidden_expansion=2):
        super().__init__()
        hidden = channels * hidden_expansion

        def conv_module():
            return nn.Sequential(
                nn.Conv1d(channels, hidden, kernel_size, padding=kernel_size // 2),
                nn.LeakyReLU(0.1),
                nn.Dropout(dropout),
                nn.Conv1d(hidden, channels, kernel_size, padding=kernel_size // 2),
                nn.Tanh(),
            )

        self.phi = conv_module()  # gates even using odd
        self.psi = conv_module()  # gates odd using even
        self.eta = conv_module()  # update contribution into even
        self.rho = conv_module()  # update contribution into odd

    def forward(self, x_even, x_odd):
        x_even_s = x_even * torch.exp(self.phi(x_odd))
        x_odd_s = x_odd * torch.exp(self.psi(x_even))
        x_even_update = x_even_s + self.eta(x_odd_s)
        x_odd_update = x_odd_s - self.rho(x_even_s)
        return x_even_update, x_odd_update


def _interleave(even, odd, target_len):
    """Recombine even/odd timestep halves back into their original order."""
    b, c, _ = even.shape
    out = even.new_zeros(b, c, even.shape[-1] + odd.shape[-1])
    out[:, :, 0::2] = even
    out[:, :, 1::2] = odd
    return out[:, :, :target_len]


class SCITree(nn.Module):
    """Binary tree of SCIBlocks: split -> recurse on each half -> interleave back.

    One SCIBlock is learned per tree depth (shared across sibling nodes at
    that depth) to keep parameter count reasonable for a small dataset.
    """

    def __init__(self, channels, num_levels, kernel_size, dropout):
        super().__init__()
        self.num_levels = num_levels
        self.levels = nn.ModuleList(
            SCIBlock(channels, kernel_size=kernel_size, dropout=dropout) for _ in range(num_levels)
        )

    def forward(self, x, depth=0):
        if depth == self.num_levels or x.shape[-1] < 4:
            return x
        target_len = x.shape[-1]
        if target_len % 2 == 1:
            x = F.pad(x, (0, 1))
        x_even, x_odd = x[:, :, 0::2], x[:, :, 1::2]
        x_even, x_odd = self.levels[depth](x_even, x_odd)
        x_even = self.forward(x_even, depth + 1)
        x_odd = self.forward(x_odd, depth + 1)
        return _interleave(x_even, x_odd, target_len)


class RefrigeratorSCINet(nn.Module):
    """SCINet-style backbone: recursive even/odd split-convolve-interact tree,
    followed by global average pooling.

    Input: (B, C_in, T) -> (class logits (B, num_classes), regression out (B, num_reg_targets)).
    """

    def __init__(
        self, in_channels=6, num_classes=6, num_reg_targets=2,
        hidden_channels=32, num_levels=3, kernel_size=5, dropout=0.3,
    ):
        super().__init__()
        self.input_proj = nn.Conv1d(in_channels, hidden_channels, kernel_size=1)
        self.tree = SCITree(hidden_channels, num_levels=num_levels, kernel_size=kernel_size, dropout=dropout)
        self.output_conv = nn.Conv1d(hidden_channels, hidden_channels, kernel_size=1)
        self.pool = nn.AdaptiveAvgPool1d(1)

        prev = hidden_channels
        self.cls_head = nn.Sequential(
            nn.Linear(prev, prev // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(prev // 2, num_classes),
        )
        self.reg_head = nn.Sequential(
            nn.Linear(prev, prev // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(prev // 2, num_reg_targets),
        )

    def forward(self, x):
        h = self.input_proj(x)
        h = self.tree(h)
        h = F.relu(self.output_conv(h))
        h = self.pool(h).squeeze(-1)
        return self.cls_head(h), self.reg_head(h)


class RefrigeratorLSTM(nn.Module):
    """Recurrent baseline: stacked (optionally bidirectional) LSTM over raw
    timesteps, final hidden state fed to the same task heads.

    Input: (B, C_in, T) -> (class logits (B, num_classes), regression out (B, num_reg_targets)).
    """

    def __init__(
        self, in_channels=6, num_classes=6, num_reg_targets=2,
        hidden_size=64, num_layers=2, dropout=0.3, bidirectional=True,
    ):
        super().__init__()
        self.bidirectional = bidirectional
        self.lstm = nn.LSTM(
            input_size=in_channels, hidden_size=hidden_size, num_layers=num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0.0, bidirectional=bidirectional,
        )
        prev = hidden_size * (2 if bidirectional else 1)
        self.head_drop = nn.Dropout(dropout)

        self.cls_head = nn.Sequential(
            nn.Linear(prev, prev // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(prev // 2, num_classes),
        )
        self.reg_head = nn.Sequential(
            nn.Linear(prev, prev // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(prev // 2, num_reg_targets),
        )

    def forward(self, x):
        x = x.transpose(1, 2)  # (B, C, T) -> (B, T, C)
        _, (h_n, _) = self.lstm(x)
        if self.bidirectional:
            h = torch.cat([h_n[-2], h_n[-1]], dim=1)  # last layer's forward + backward final states
        else:
            h = h_n[-1]
        h = self.head_drop(h)
        return self.cls_head(h), self.reg_head(h)


class RefrigeratorRNN(nn.Module):
    """Recurrent baseline: stacked (optionally bidirectional) plain Elman RNN
    over raw timesteps, final hidden state fed to the same task heads.

    Input: (B, C_in, T) -> (class logits (B, num_classes), regression out (B, num_reg_targets)).
    """

    def __init__(
        self, in_channels=6, num_classes=6, num_reg_targets=2,
        hidden_size=64, num_layers=2, dropout=0.3, bidirectional=True,
    ):
        super().__init__()
        self.bidirectional = bidirectional
        self.rnn = nn.RNN(
            input_size=in_channels, hidden_size=hidden_size, num_layers=num_layers,
            nonlinearity="tanh", batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0, bidirectional=bidirectional,
        )
        prev = hidden_size * (2 if bidirectional else 1)
        self.head_drop = nn.Dropout(dropout)

        self.cls_head = nn.Sequential(
            nn.Linear(prev, prev // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(prev // 2, num_classes),
        )
        self.reg_head = nn.Sequential(
            nn.Linear(prev, prev // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(prev // 2, num_reg_targets),
        )

    def forward(self, x):
        x = x.transpose(1, 2)  # (B, C, T) -> (B, T, C)
        _, h_n = self.rnn(x)
        if self.bidirectional:
            h = torch.cat([h_n[-2], h_n[-1]], dim=1)  # last layer's forward + backward final states
        else:
            h = h_n[-1]
        h = self.head_drop(h)
        return self.cls_head(h), self.reg_head(h)


class RefrigeratorGRU(nn.Module):
    """Recurrent baseline: stacked (optionally bidirectional) GRU over raw
    timesteps, final hidden state fed to the same task heads.

    Input: (B, C_in, T) -> (class logits (B, num_classes), regression out (B, num_reg_targets)).
    """

    def __init__(
        self, in_channels=6, num_classes=6, num_reg_targets=2,
        hidden_size=64, num_layers=2, dropout=0.3, bidirectional=True,
    ):
        super().__init__()
        self.bidirectional = bidirectional
        self.gru = nn.GRU(
            input_size=in_channels, hidden_size=hidden_size, num_layers=num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0.0, bidirectional=bidirectional,
        )
        prev = hidden_size * (2 if bidirectional else 1)
        self.head_drop = nn.Dropout(dropout)

        self.cls_head = nn.Sequential(
            nn.Linear(prev, prev // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(prev // 2, num_classes),
        )
        self.reg_head = nn.Sequential(
            nn.Linear(prev, prev // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(prev // 2, num_reg_targets),
        )

    def forward(self, x):
        x = x.transpose(1, 2)  # (B, C, T) -> (B, T, C)
        _, h_n = self.gru(x)
        if self.bidirectional:
            h = torch.cat([h_n[-2], h_n[-1]], dim=1)  # last layer's forward + backward final states
        else:
            h = h_n[-1]
        h = self.head_drop(h)
        return self.cls_head(h), self.reg_head(h)


class SeriesDecomposition(nn.Module):
    """Splits a (B, T, C) series into trend (moving average) and seasonal
    (residual) components -- the core Autoformer building block. Edge-padded
    so the moving average keeps length T.
    """

    def __init__(self, kernel_size):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

    def forward(self, x):
        pad_front = (self.kernel_size - 1) // 2
        pad_back = self.kernel_size - 1 - pad_front
        front = x[:, 0:1, :].repeat(1, pad_front, 1)
        back = x[:, -1:, :].repeat(1, pad_back, 1)
        padded = torch.cat([front, x, back], dim=1)
        trend = self.avg(padded.transpose(1, 2)).transpose(1, 2)
        seasonal = x - trend
        return seasonal, trend


class AutoCorrelation(nn.Module):
    """FFT-based auto-correlation mixing in place of self-attention (Autoformer,
    Wu et al. 2021). Computes the query/key correlation across all lags at once
    via the Wiener-Khinchin theorem, keeps the top-k lags with highest
    (batch-shared) correlation, and aggregates the value series rolled by those
    lags, weighted by softmax(correlation). This lets the model search directly
    for a window's dominant period (e.g. compressor on/off cycling) instead of
    learning it implicitly through O(T^2) pairwise attention.
    """

    def __init__(self, factor=1, dropout=0.1):
        super().__init__()
        self.factor = factor
        self.dropout = nn.Dropout(dropout)

    def forward(self, queries, keys, values):
        # queries/keys/values: (B, L, H, E)
        B, L, H, E = queries.shape
        S = values.shape[1]
        if L > S:
            pad = L - S
            values = F.pad(values, (0, 0, 0, 0, 0, pad))
            keys = F.pad(keys, (0, 0, 0, 0, 0, pad))
        else:
            values = values[:, :L, :, :]
            keys = keys[:, :L, :, :]

        q = queries.permute(0, 2, 3, 1).contiguous()  # (B, H, E, L)
        k = keys.permute(0, 2, 3, 1).contiguous()
        v = values.permute(0, 2, 3, 1).contiguous()

        q_fft = torch.fft.rfft(q.float(), dim=-1)
        k_fft = torch.fft.rfft(k.float(), dim=-1)
        corr = torch.fft.irfft(q_fft * torch.conj(k_fft), n=L, dim=-1)  # (B, H, E, L)

        top_k = max(1, min(L, int(self.factor * np.log(max(L, 2)))))
        mean_corr = corr.mean(dim=(1, 2))  # (B, L): average over heads + channels
        shared_scores = mean_corr.mean(dim=0)  # (L,): batch-shared delays, as in the original design
        _, delays = torch.topk(shared_scores, top_k)
        tmp_weights = torch.stack([mean_corr[:, d] for d in delays], dim=-1)  # (B, top_k)
        tmp_corr = torch.softmax(tmp_weights, dim=-1)

        out = torch.zeros_like(v)
        for i in range(top_k):
            rolled = torch.roll(v, shifts=-int(delays[i].item()), dims=-1)
            out = out + rolled * tmp_corr[:, i].view(B, 1, 1, 1)

        out = self.dropout(out)
        return out.permute(0, 3, 1, 2).contiguous()  # back to (B, L, H, E)


class AutoCorrelationLayer(nn.Module):
    """Q/K/V projections + multi-head split around AutoCorrelation, mirroring
    how a standard multi-head attention layer wraps scaled dot-product attention.
    """

    def __init__(self, d_model, n_heads, factor=1, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.autocorr = AutoCorrelation(factor=factor, dropout=dropout)

    def forward(self, x):
        b, l, _ = x.shape
        q = self.q_proj(x).view(b, l, self.n_heads, self.d_head)
        k = self.k_proj(x).view(b, l, self.n_heads, self.d_head)
        v = self.v_proj(x).view(b, l, self.n_heads, self.d_head)
        out = self.autocorr(q, k, v).reshape(b, l, -1)
        return self.out_proj(out)


def _sinusoidal_positions(length, d_model, device):
    """Fixed (non-learned) sinusoidal positions, computed per-forward so any
    window length works without truncating a fixed-size embedding table.
    """
    position = torch.arange(length, device=device).unsqueeze(1).float()
    div_term = torch.exp(torch.arange(0, d_model, 2, device=device).float() * (-np.log(10000.0) / d_model))
    pe = torch.zeros(length, d_model, device=device)
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
    return pe.unsqueeze(0)


class AutoformerEncoderLayer(nn.Module):
    """One Autoformer encoder layer: auto-correlation mixing + feed-forward,
    each followed by series decomposition rather than plain residual+LayerNorm.
    The trend half is discarded at every layer so only the seasonal
    (oscillatory) component propagates forward, matching the original design.
    """

    def __init__(self, d_model, n_heads, d_ff, moving_avg, factor, dropout):
        super().__init__()
        self.autocorr = AutoCorrelationLayer(d_model, n_heads, factor=factor, dropout=dropout)
        self.decomp1 = SeriesDecomposition(moving_avg)
        self.decomp2 = SeriesDecomposition(moving_avg)
        self.ff = nn.Sequential(
            nn.Conv1d(d_model, d_ff, kernel_size=1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(d_ff, d_model, kernel_size=1),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, return_trend=False):
        x = x + self.dropout(self.autocorr(x))
        x, t1 = self.decomp1(x)
        ff_out = self.ff(x.transpose(1, 2)).transpose(1, 2)
        x = x + self.dropout(ff_out)
        x, t2 = self.decomp2(x)
        if return_trend:
            return x, t1 + t2
        return x


class RefrigeratorAutoformer(nn.Module):
    """Autoformer-style backbone (Wu et al. 2021): a 1x1-conv token embedding
    projects the raw channels into d_model, sinusoidal positions are added,
    the coarse trend is decomposed away up front, and `e_layers` of
    auto-correlation + decomposition mix the remaining seasonal signal.
    The final seasonal representation is mean-pooled over time into the same
    task heads used by every other backbone here.

    Input: (B, C_in, T) -> (class logits (B, num_classes), regression out (B, num_reg_targets)).
    """

    def __init__(
        self, in_channels=6, num_classes=6, num_reg_targets=2,
        d_model=64, n_heads=4, d_ff=128, e_layers=2, moving_avg=25, factor=1, dropout=0.1,
        keep_trend=False,
    ):
        super().__init__()
        self.d_model = d_model
        # V7: keep_trend=True keeps the discarded trend (level) information and
        # concatenates its time-mean to the pooled seasonal representation.
        # With keep_trend=False (original V6 behaviour) every window's level --
        # mean power, mean temperature, energy ramp -- is removed before
        # pooling, which is a testable explanation for Autoformer's failure.
        self.keep_trend = keep_trend
        self.value_embedding = nn.Conv1d(
            in_channels, d_model, kernel_size=3, padding=1, padding_mode="replicate",
        )
        self.input_decomp = SeriesDecomposition(moving_avg)
        self.emb_dropout = nn.Dropout(dropout)

        self.layers = nn.ModuleList(
            AutoformerEncoderLayer(d_model, n_heads, d_ff, moving_avg, factor, dropout)
            for _ in range(e_layers)
        )
        self.norm = nn.LayerNorm(d_model)

        prev = d_model * (2 if keep_trend else 1)
        self.cls_head = nn.Sequential(
            nn.Linear(prev, prev // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(prev // 2, num_classes),
        )
        self.reg_head = nn.Sequential(
            nn.Linear(prev, prev // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(prev // 2, num_reg_targets),
        )

    def forward(self, x):
        h = self.value_embedding(x).transpose(1, 2)  # (B, T, d_model)
        seasonal, trend = self.input_decomp(h)  # drop the coarse trend before the encoder
        h = seasonal + _sinusoidal_positions(h.shape[1], self.d_model, h.device)
        h = self.emb_dropout(h)
        for layer in self.layers:
            if self.keep_trend:
                h, t = layer(h, return_trend=True)
                trend = trend + t
            else:
                h = layer(h)
        h = self.norm(h)
        pooled = h.mean(dim=1)
        if self.keep_trend:
            pooled = torch.cat([pooled, trend.mean(dim=1)], dim=1)
        return self.cls_head(pooled), self.reg_head(pooled)


class ProbAttention(nn.Module):
    """ProbSparse self-attention (Informer, Zhou et al. 2021).

    Computing exact softmax attention scores is redundant for most
    query/key pairs -- only a handful of queries have a "peaked" attention
    distribution that meaningfully departs from the average. This samples a
    subset of keys per query to cheaply estimate that peakedness (max minus
    mean of the sampled scores), keeps only the top-u queries by that
    estimate, computes exact attention for them against all keys, and fills
    every other query's output with the mean value -- approximating full
    O(L^2) attention in O(L log L).
    """

    def __init__(self, factor=5, dropout=0.1):
        super().__init__()
        self.factor = factor
        self.dropout = nn.Dropout(dropout)

    def _prob_qk(self, q, k, sample_k, n_top):
        # q, k: (B, H, L, E)
        b, h, l_k, e = k.shape
        _, _, l_q, _ = q.shape

        k_expand = k.unsqueeze(-3).expand(b, h, l_q, l_k, e)
        index_sample = torch.randint(l_k, (l_q, sample_k), device=q.device)
        k_sample = k_expand[:, :, torch.arange(l_q, device=q.device).unsqueeze(1), index_sample, :]
        q_k_sample = torch.matmul(q.unsqueeze(-2), k_sample.transpose(-2, -1)).squeeze(-2)

        # sparsity measurement: how far the sampled scores' peak sits above their mean
        sparsity = q_k_sample.max(-1)[0] - torch.div(q_k_sample.sum(-1), l_k)
        top_idx = sparsity.topk(n_top, sorted=False)[1]  # (B, H, n_top)

        b_idx = torch.arange(b, device=q.device)[:, None, None]
        h_idx = torch.arange(h, device=q.device)[None, :, None]
        q_reduced = q[b_idx, h_idx, top_idx, :]  # (B, H, n_top, E)
        q_k = torch.matmul(q_reduced, k.transpose(-2, -1))  # (B, H, n_top, L_K)
        return q_k, top_idx

    def forward(self, queries, keys, values):
        # queries/keys/values: (B, L, H, E)
        b, l_q, h, e = queries.shape
        l_k = keys.shape[1]
        q = queries.transpose(2, 1)  # (B, H, L, E)
        k = keys.transpose(2, 1)
        v = values.transpose(2, 1)

        u_part = min(self.factor * int(np.ceil(np.log(max(l_k, 2)))), l_k)
        n_top = min(self.factor * int(np.ceil(np.log(max(l_q, 2)))), l_q)

        scores_top, index = self._prob_qk(q, k, sample_k=u_part, n_top=n_top)
        scores_top = scores_top * (1.0 / np.sqrt(e))

        context = v.mean(dim=-2, keepdim=True).expand(b, h, l_q, e).clone()
        attn = self.dropout(torch.softmax(scores_top, dim=-1))
        b_idx = torch.arange(b, device=q.device)[:, None, None]
        h_idx = torch.arange(h, device=q.device)[None, :, None]
        context[b_idx, h_idx, index, :] = torch.matmul(attn, v)

        return context.transpose(2, 1).contiguous()  # back to (B, L, H, E)


class ProbAttentionLayer(nn.Module):
    """Q/K/V projections + multi-head split around ProbAttention, mirroring
    AutoCorrelationLayer above.
    """

    def __init__(self, d_model, n_heads, factor=5, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn = ProbAttention(factor=factor, dropout=dropout)

    def forward(self, x):
        b, l, _ = x.shape
        q = self.q_proj(x).view(b, l, self.n_heads, self.d_head)
        k = self.k_proj(x).view(b, l, self.n_heads, self.d_head)
        v = self.v_proj(x).view(b, l, self.n_heads, self.d_head)
        out = self.attn(q, k, v).reshape(b, l, -1)
        return self.out_proj(out)


class DistillingConvLayer(nn.Module):
    """Halves the time dimension between encoder layers (conv + BN + ELU +
    stride-2 max-pool) -- the "self-attention distilling" trick that lets
    Informer stack several attention layers cheaply by progressively
    discarding redundant timesteps, forming a pyramid over the window.
    """

    def __init__(self, d_model):
        super().__init__()
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, padding_mode="replicate")
        self.bn = nn.BatchNorm1d(d_model)
        self.act = nn.ELU()
        self.pool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)

    def forward(self, x):
        h = self.conv(x.transpose(1, 2))
        h = self.act(self.bn(h))
        h = self.pool(h)
        return h.transpose(1, 2)


class InformerEncoderLayer(nn.Module):
    """One Informer encoder layer: ProbSparse attention + feed-forward, each
    with a standard residual + LayerNorm (unlike the decomposition-based
    residuals in the Autoformer encoder above).
    """

    def __init__(self, d_model, n_heads, d_ff, factor, dropout):
        super().__init__()
        self.attn = ProbAttentionLayer(d_model, n_heads, factor=factor, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Conv1d(d_model, d_ff, kernel_size=1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(d_ff, d_model, kernel_size=1),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.norm1(x + self.dropout(self.attn(x)))
        ff_out = self.ff(x.transpose(1, 2)).transpose(1, 2)
        x = self.norm2(x + self.dropout(ff_out))
        return x


class RefrigeratorInformer(nn.Module):
    """Informer-style backbone (Zhou et al. 2021): a 1x1-conv token embedding
    projects the raw channels into d_model, sinusoidal positions are added,
    and `e_layers` ProbSparse-attention layers run with a distilling conv +
    max-pool layer between each pair (so the sequence length halves after
    every layer but the last). The final representation is mean-pooled over
    time into the same task heads used by every other backbone here.

    Input: (B, C_in, T) -> (class logits (B, num_classes), regression out (B, num_reg_targets)).
    """

    def __init__(
        self, in_channels=6, num_classes=6, num_reg_targets=2,
        d_model=64, n_heads=4, d_ff=128, e_layers=3, factor=5, dropout=0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.value_embedding = nn.Conv1d(
            in_channels, d_model, kernel_size=3, padding=1, padding_mode="replicate",
        )
        self.emb_dropout = nn.Dropout(dropout)

        self.attn_layers = nn.ModuleList(
            InformerEncoderLayer(d_model, n_heads, d_ff, factor, dropout) for _ in range(e_layers)
        )
        self.distill_layers = nn.ModuleList(
            DistillingConvLayer(d_model) for _ in range(e_layers - 1)
        )
        self.norm = nn.LayerNorm(d_model)

        prev = d_model
        self.cls_head = nn.Sequential(
            nn.Linear(prev, prev // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(prev // 2, num_classes),
        )
        self.reg_head = nn.Sequential(
            nn.Linear(prev, prev // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(prev // 2, num_reg_targets),
        )

    def forward(self, x):
        h = self.value_embedding(x).transpose(1, 2)  # (B, T, d_model)
        h = h + _sinusoidal_positions(h.shape[1], self.d_model, h.device)
        h = self.emb_dropout(h)

        for i, layer in enumerate(self.attn_layers):
            h = layer(h)
            if i < len(self.distill_layers):
                h = self.distill_layers[i](h)

        h = self.norm(h)
        pooled = h.mean(dim=1)
        return self.cls_head(pooled), self.reg_head(pooled)


class InvertedTokenEmbedding(nn.Module):
    """Projects each variate's full length-T trajectory into one d_model
    token -- iTransformer's "inverted" embedding (Liu et al. 2024). Every
    other backbone here treats each timestep as a token with channels as its
    features; this flips it, so the attention that follows mixes across
    variates instead of across time.
    """

    def __init__(self, window, d_model, dropout):
        super().__init__()
        self.proj = nn.Linear(window, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: (B, C, T) -> (B, C, d_model), one token per channel
        return self.dropout(self.proj(x))


class ITransformerEncoderLayer(nn.Module):
    """Plain full multi-head self-attention + feed-forward over the variate
    tokens, with standard post-norm residuals. No positional embedding: token
    identity here is just "which channel", and attention over a handful of
    variates is cheap enough that none of the sparsity tricks used by
    Informer/Autoformer above are needed.
    """

    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        attn_out, _ = self.attn(x, x, x, need_weights=False)
        x = self.norm1(x + self.dropout(attn_out))
        x = self.norm2(x + self.dropout(self.ff(x)))
        return x


class RefrigeratorITransformer(nn.Module):
    """iTransformer-style backbone (Liu et al. 2024): each variate (Ambient,
    Temp A, Temp B, Power, Energy, Is Dual) is embedded whole into one
    d_model token, `e_layers` of full self-attention + feed-forward mix
    across those variate tokens to directly model cross-channel correlation
    (e.g. how Power and Temp A covary), and the resulting tokens are
    mean-pooled across variates into the same task heads used elsewhere.

    Input: (B, C_in, T) -> (class logits (B, num_classes), regression out (B, num_reg_targets)).
    """

    def __init__(
        self, in_channels=6, num_classes=6, num_reg_targets=2, window=360,
        d_model=64, n_heads=4, d_ff=128, e_layers=2, dropout=0.1,
    ):
        super().__init__()
        self.embedding = InvertedTokenEmbedding(window, d_model, dropout)
        self.layers = nn.ModuleList(
            ITransformerEncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(e_layers)
        )
        self.norm = nn.LayerNorm(d_model)

        prev = d_model
        self.cls_head = nn.Sequential(
            nn.Linear(prev, prev // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(prev // 2, num_classes),
        )
        self.reg_head = nn.Sequential(
            nn.Linear(prev, prev // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(prev // 2, num_reg_targets),
        )

    def forward(self, x):
        h = self.embedding(x)  # (B, C_in, d_model) -- one token per variate
        for layer in self.layers:
            h = layer(h)
        h = self.norm(h)
        pooled = h.mean(dim=1)  # pool across variates
        return self.cls_head(pooled), self.reg_head(pooled)


def sparsemax(z, dim=-1):
    """Sparsemax projection (Martins & Astudillo, 2016): the Euclidean
    projection of `z` onto the probability simplex. Like softmax it returns a
    non-negative vector summing to 1, but unlike softmax it can assign
    *exact* zeros to low-scoring entries instead of a strictly-positive tail,
    giving genuinely sparse attention weights.
    """
    z_sorted, _ = torch.sort(z, dim=dim, descending=True)
    z_cumsum = z_sorted.cumsum(dim=dim)
    k = torch.arange(1, z.shape[dim] + 1, device=z.device, dtype=z.dtype)
    k_shape = [1] * z.dim()
    k_shape[dim] = -1
    k = k.view(*k_shape)

    support = 1 + k * z_sorted > z_cumsum
    k_z = support.sum(dim=dim, keepdim=True).to(z.dtype)
    tau_sum = torch.gather(z_cumsum, dim, (k_z - 1).long())
    tau = (tau_sum - 1) / k_z
    return torch.clamp(z - tau, min=0)


class SparseSelfAttention(nn.Module):
    """Scaled dot-product self-attention with sparsemax in place of softmax --
    the "Sparse Transformer" attention used by AST (Wu et al. 2020) to avoid
    a diffuse, everywhere-nonzero attention blur when training data is scarce.
    """

    def __init__(self, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(self, q, k, v):
        # q, k, v: (B, H, L, E)
        scale = 1.0 / (q.shape[-1] ** 0.5)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        attn = sparsemax(scores, dim=-1)
        attn = self.dropout(attn)
        return torch.matmul(attn, v)


class SparseAttentionLayer(nn.Module):
    """Q/K/V projections + multi-head split around SparseSelfAttention,
    mirroring the other attention layers in this file.
    """

    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn = SparseSelfAttention(dropout=dropout)

    def forward(self, x):
        b, l, _ = x.shape
        q = self.q_proj(x).view(b, l, self.n_heads, self.d_head).transpose(1, 2)  # (B, H, L, E)
        k = self.k_proj(x).view(b, l, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(x).view(b, l, self.n_heads, self.d_head).transpose(1, 2)
        out = self.attn(q, k, v).transpose(1, 2).reshape(b, l, -1)
        return self.out_proj(out)


class ASTEncoderLayer(nn.Module):
    """One AST generator encoder layer: sparsemax self-attention + feed-forward,
    each with a standard residual + LayerNorm.
    """

    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.attn = SparseAttentionLayer(d_model, n_heads, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Conv1d(d_model, d_ff, kernel_size=1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(d_ff, d_model, kernel_size=1),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.norm1(x + self.dropout(self.attn(x)))
        ff_out = self.ff(x.transpose(1, 2)).transpose(1, 2)
        x = self.norm2(x + self.dropout(ff_out))
        return x


class RefrigeratorAST(nn.Module):
    """Adversarial Sparse Transformer generator backbone (Wu et al. 2020),
    architecture only (see module docstring for what's intentionally left
    out). A 1x1-conv token embedding projects the raw channels into d_model,
    sinusoidal positions are added, and `e_layers` of sparsemax
    self-attention + feed-forward mix the window before mean-pooling into the
    same task heads used by every other backbone here.

    Input: (B, C_in, T) -> (class logits (B, num_classes), regression out (B, num_reg_targets)).
    """

    def __init__(
        self, in_channels=6, num_classes=6, num_reg_targets=2,
        d_model=64, n_heads=4, d_ff=128, e_layers=2, dropout=0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.value_embedding = nn.Conv1d(
            in_channels, d_model, kernel_size=3, padding=1, padding_mode="replicate",
        )
        self.emb_dropout = nn.Dropout(dropout)

        self.layers = nn.ModuleList(
            ASTEncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(e_layers)
        )
        self.norm = nn.LayerNorm(d_model)

        prev = d_model
        self.cls_head = nn.Sequential(
            nn.Linear(prev, prev // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(prev // 2, num_classes),
        )
        self.reg_head = nn.Sequential(
            nn.Linear(prev, prev // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(prev // 2, num_reg_targets),
        )

    def forward(self, x):
        h = self.value_embedding(x).transpose(1, 2)  # (B, T, d_model)
        h = h + _sinusoidal_positions(h.shape[1], self.d_model, h.device)
        h = self.emb_dropout(h)
        for layer in self.layers:
            h = layer(h)
        h = self.norm(h)
        pooled = h.mean(dim=1)
        return self.cls_head(pooled), self.reg_head(pooled)


class ConformerFeedForward(nn.Module):
    """Macaron-style feed-forward module: LayerNorm -> expand -> Swish ->
    project back -> dropout. Conformer sandwiches two of these (one before,
    one after) around the attention/conv modules below, each contributing
    only half its output to the residual stream (the "half-step" in the
    forward pass of ConformerBlock).
    """

    def __init__(self, d_model, d_ff, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(self.norm(x))


class ConformerMHSA(nn.Module):
    """Pre-norm multi-head self-attention: the "global" half of each
    Conformer block, paired with the local convolution module below.
    """

    def __init__(self, d_model, n_heads, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        h = self.norm(x)
        out, _ = self.attn(h, h, h, need_weights=False)
        return self.dropout(out)


class ConformerConvModule(nn.Module):
    """Convolution module -- the piece that distinguishes Conformer from a
    plain Transformer block. LayerNorm -> pointwise conv expanding to 2x
    channels -> GLU gate -> depthwise conv (captures short, local patterns
    such as a compressor on/off transient) -> BatchNorm -> Swish -> pointwise
    conv back to d_model.
    """

    def __init__(self, d_model, kernel_size, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.pointwise_in = nn.Conv1d(d_model, 2 * d_model, kernel_size=1)
        self.glu = nn.GLU(dim=1)
        self.depthwise = nn.Conv1d(
            d_model, d_model, kernel_size=kernel_size,
            padding=(kernel_size - 1) // 2, groups=d_model, padding_mode="replicate",
        )
        self.bn = nn.BatchNorm1d(d_model)
        self.act = nn.SiLU()
        self.pointwise_out = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: (B, T, d_model)
        h = self.norm(x).transpose(1, 2)  # (B, d_model, T)
        h = self.glu(self.pointwise_in(h))
        h = self.depthwise(h)
        h = self.act(self.bn(h))
        h = self.pointwise_out(h)
        return self.dropout(h.transpose(1, 2))


class ConformerBlock(nn.Module):
    """One Conformer block (Gulati et al. 2020): half-step feed-forward,
    self-attention, convolution module, half-step feed-forward, final
    LayerNorm -- each sub-module wrapped in its own residual connection.
    """

    def __init__(self, d_model, n_heads, d_ff, conv_kernel, dropout):
        super().__init__()
        self.ff1 = ConformerFeedForward(d_model, d_ff, dropout)
        self.mhsa = ConformerMHSA(d_model, n_heads, dropout)
        self.conv = ConformerConvModule(d_model, conv_kernel, dropout)
        self.ff2 = ConformerFeedForward(d_model, d_ff, dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        x = x + 0.5 * self.ff1(x)
        x = x + self.mhsa(x)
        x = x + self.conv(x)
        x = x + 0.5 * self.ff2(x)
        return self.norm(x)


class RefrigeratorConformer(nn.Module):
    """Conformer backbone (Gulati et al. 2020): a 1x1-conv token embedding
    projects the raw channels into d_model, sinusoidal positions are added,
    and `e_layers` ConformerBlocks each mix global self-attention with a
    local depthwise convolution before mean-pooling into the same task heads
    used by every other backbone here.

    Input: (B, C_in, T) -> (class logits (B, num_classes), regression out (B, num_reg_targets)).
    """

    def __init__(
        self, in_channels=6, num_classes=6, num_reg_targets=2,
        d_model=64, n_heads=4, d_ff=128, e_layers=2, conv_kernel=31, dropout=0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.value_embedding = nn.Conv1d(
            in_channels, d_model, kernel_size=3, padding=1, padding_mode="replicate",
        )
        self.emb_dropout = nn.Dropout(dropout)

        self.blocks = nn.ModuleList(
            ConformerBlock(d_model, n_heads, d_ff, conv_kernel, dropout) for _ in range(e_layers)
        )

        prev = d_model
        self.cls_head = nn.Sequential(
            nn.Linear(prev, prev // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(prev // 2, num_classes),
        )
        self.reg_head = nn.Sequential(
            nn.Linear(prev, prev // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(prev // 2, num_reg_targets),
        )

    def forward(self, x):
        h = self.value_embedding(x).transpose(1, 2)  # (B, T, d_model)
        h = h + _sinusoidal_positions(h.shape[1], self.d_model, h.device)
        h = self.emb_dropout(h)
        for block in self.blocks:
            h = block(h)
        pooled = h.mean(dim=1)
        return self.cls_head(pooled), self.reg_head(pooled)


class MultivariateCorrelation(nn.Module):
    """FFT-based multivariate correlation weighting (Conformer/Li et al. 2023,
    Eqs 1-2): each channel's own auto-correlation (via FFT, Wiener-Khinchin)
    is softmaxed across channels at every timestep to highlight whichever
    variable is most informative there, that weighting reweights the raw
    input, and a temporal convolution folds the reweighted and untouched
    signal together (Eq 5) while projecting into d_model.
    """

    def __init__(self, in_channels, d_model, dropout):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, d_model, kernel_size=3, padding=1, padding_mode="replicate")
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: (B, C, T)
        t = x.shape[-1]
        x_fft = torch.fft.rfft(x, dim=-1)
        corr = torch.fft.irfft(x_fft * torch.conj(x_fft), n=t, dim=-1)  # (B, C, T)
        weights = torch.softmax(corr, dim=1)  # highlight informative variables at each timestep
        weighted = weights * x + x
        out = self.dropout(self.conv(weighted))  # (B, d_model, T)
        return out.transpose(1, 2)  # (B, T, d_model)


class MultiscaleDynamics(nn.Module):
    """Multi-resolution temporal features (Conformer/Li et al. 2023, Eqs 3-4).
    The paper resamples at calendar resolutions (second/minute/.../year); this
    dataset has no calendar structure, so this resamples by octave strides
    instead (1x, 2x, 4x, ...) via average-pooling, embeds each resolution's
    shorter series, upsamples it back to the full window length, and combines
    the resolutions with learned per-scale weights.
    """

    def __init__(self, in_channels, d_model, strides, dropout):
        super().__init__()
        self.strides = strides
        self.embed = nn.ModuleList(nn.Linear(in_channels, d_model) for _ in strides)
        self.scale_weight = nn.Parameter(torch.ones(len(strides)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: (B, C, T)
        t = x.shape[-1]
        weights = torch.softmax(self.scale_weight, dim=0)
        out = 0.0
        for w, stride, embed in zip(weights, self.strides, self.embed):
            pooled = F.avg_pool1d(x, kernel_size=stride, stride=stride, ceil_mode=True)  # (B, C, T // stride)
            emb = embed(pooled.transpose(1, 2))  # (B, T // stride, d_model)
            emb = F.interpolate(emb.transpose(1, 2), size=t, mode="linear", align_corners=False)
            out = out + w * emb.transpose(1, 2)
        return self.dropout(out)  # (B, T, d_model)


class WindowedAttention(nn.Module):
    """Sliding-window multi-head self-attention (Conformer/Li et al. 2023):
    each timestep attends only to its +/- attn_window/2 neighbors instead of
    the whole sequence, which is what keeps the paper's complexity linear in
    length for very long forecasting horizons. Implemented here as a masked
    full attention -- correct and simple at the window lengths this dataset
    uses; the point of the paper's version is avoiding the O(T^2) score
    matrix for much longer sequences than we have.
    """

    def __init__(self, d_model, n_heads, attn_window, dropout):
        super().__init__()
        self.attn_window = attn_window
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)

    def forward(self, x):
        t = x.shape[1]
        idx = torch.arange(t, device=x.device)
        dist = (idx[:, None] - idx[None, :]).abs()
        mask = dist > (self.attn_window // 2)  # True = blocked from attending
        out, _ = self.attn(x, x, x, attn_mask=mask, need_weights=False)
        return out


class SIRN(nn.Module):
    """Stationary and Instant Recurrent Network (Conformer/Li et al. 2023,
    Eqs 8-11): a GRU pass over the whole input gates a global representation,
    added to a sliding-window local-attention signal and the original input
    (Eq 8). The result is repeatedly re-decomposed into a stationary trend
    and instant (seasonal) residual (Eq 9-10) -- each round convolving the
    previous residual and re-injecting the same windowed-attention signal.
    The trend accumulated across every round is summarized by a second GRU
    and combined with the final residual (Eq 11).
    """

    def __init__(self, d_model, n_heads, attn_window, moving_avg, eta, dropout):
        super().__init__()
        self.global_rnn = nn.GRU(d_model, d_model, batch_first=True)
        self.attn = WindowedAttention(d_model, n_heads, attn_window, dropout)
        self.decomp = SeriesDecomposition(moving_avg)
        self.convs = nn.ModuleList(
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1) for _ in range(eta)
        )
        self.trend_rnn = nn.GRU(d_model, d_model, batch_first=True)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x_in):
        global_repr, _ = self.global_rnn(x_in)
        gate = torch.softmax(global_repr, dim=1)
        attn_out = self.attn(x_in)
        h = gate * x_in + attn_out + x_in

        seasonal, trend = self.decomp(h)
        trend_sum = trend

        for conv in self.convs:
            conv_out = conv(seasonal.transpose(1, 2)).transpose(1, 2)
            seasonal, trend = self.decomp(self.dropout(conv_out) + attn_out)
            trend_sum = trend_sum + trend

        trend_repr, _ = self.trend_rnn(trend_sum)
        return self.out_proj(seasonal + trend_repr)


class RefrigeratorConformerLTSF(nn.Module):
    """Conformer backbone for long-term time-series forecasting (Li et al.
    2023, ICDE) -- architecture only (see module docstring for what's left
    out). Not to be confused with RefrigeratorConformer above (Gulati et al.
    2020): same name, unrelated architecture. Input representation combines
    FFT-based multivariate correlation with multiscale temporal features
    (Eqs 1-6); `e_layers` SIRN blocks then alternate GRU-gated global context,
    sliding-window local attention, and repeated trend/seasonal decomposition
    (Eqs 8-11), before mean-pooling into the same task heads used by every
    other backbone here.

    Input: (B, C_in, T) -> (class logits (B, num_classes), regression out (B, num_reg_targets)).
    """

    def __init__(
        self, in_channels=6, num_classes=6, num_reg_targets=2,
        d_model=64, n_heads=4, e_layers=2, attn_window=24, moving_avg=25, eta=2,
        scales=(1, 2, 4), dropout=0.1,
    ):
        super().__init__()
        self.correlation = MultivariateCorrelation(in_channels, d_model, dropout)
        self.multiscale = MultiscaleDynamics(in_channels, d_model, scales, dropout)

        self.sirn_blocks = nn.ModuleList(
            SIRN(d_model, n_heads, attn_window, moving_avg, eta, dropout) for _ in range(e_layers)
        )
        self.norm = nn.LayerNorm(d_model)

        prev = d_model
        self.cls_head = nn.Sequential(
            nn.Linear(prev, prev // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(prev // 2, num_classes),
        )
        self.reg_head = nn.Sequential(
            nn.Linear(prev, prev // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(prev // 2, num_reg_targets),
        )

    def forward(self, x):
        h = self.correlation(x) + self.multiscale(x)  # (B, T, d_model), Eq 6
        for block in self.sirn_blocks:
            h = block(h)
        h = self.norm(h)
        pooled = h.mean(dim=1)
        return self.cls_head(pooled), self.reg_head(pooled)


class ScaleformerEncoderLayer(nn.Module):
    """Plain pre-norm Transformer encoder layer, used as Scaleformer's
    swappable "forecasting module" F at every scale (the paper is
    architecture-agnostic here; see RefrigeratorScaleformer's docstring).
    """

    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + self.dropout(attn_out)
        x = x + self.dropout(self.ff(self.norm2(x)))
        return x


class ScaleformerBlock(nn.Module):
    """Stack of ScaleformerEncoderLayers -- one shared instance is reused at
    every scale in RefrigeratorScaleformer, matching the paper's emphasis on
    weight-sharing across scales for parameter efficiency.
    """

    def __init__(self, d_model, n_heads, d_ff, n_layers, dropout):
        super().__init__()
        self.layers = nn.ModuleList(
            ScaleformerEncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)
        )

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class RefrigeratorScaleformer(nn.Module):
    """Scaleformer (Shabani et al. 2023, ICLR): iteratively refines a
    representation from the coarsest temporal scale to the original
    resolution, reusing the *same* forecasting-module weights at every scale.
    At each step, the current scale's input -- always freshly downsampled
    (average-pooled) from the original embedded window, never from a running
    hidden state -- is combined with the previous step's output upsampled
    (linear interpolation) into it; both are re-centered by their shared
    temporal mean first ("cross-scale normalization", Eqs 7-8 of the paper),
    which is what keeps errors from compounding across scales. The mean is
    added back after the shared block runs (Algorithm 1), and the carried
    result feeds the next, finer scale.

    Two simplifications from the paper: (1) the paper's forecasting module is
    a full seq2seq transformer with a separate zero-initialized decoder
    predicting a forecast horizon; collapsed here to "combine the current
    scale's signal with the carried-forward representation," since this task
    predicts one outcome for the whole window rather than a future sequence.
    (2) positions are plain absolute sinusoidal embeddings added once at full
    resolution (then naturally smoothed together by average-pooling into
    coarser scales), rather than the paper's explicit per-scale-rescaled
    positional embedding.

    Input: (B, C_in, T) -> (class logits (B, num_classes), regression out (B, num_reg_targets)).
    """

    def __init__(
        self, in_channels=6, num_classes=6, num_reg_targets=2,
        d_model=64, n_heads=4, d_ff=128, n_layers=2, scale_factor=2, num_scales=3, dropout=0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.scale_factor = scale_factor
        self.num_scales = num_scales

        self.value_embedding = nn.Conv1d(
            in_channels, d_model, kernel_size=3, padding=1, padding_mode="replicate",
        )
        self.forecasting_module = ScaleformerBlock(d_model, n_heads, d_ff, n_layers, dropout)
        self.norm = nn.LayerNorm(d_model)

        prev = d_model
        self.cls_head = nn.Sequential(
            nn.Linear(prev, prev // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(prev // 2, num_classes),
        )
        self.reg_head = nn.Sequential(
            nn.Linear(prev, prev // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(prev // 2, num_reg_targets),
        )

    def forward(self, x):
        full = self.value_embedding(x).transpose(1, 2)  # (B, T, d_model), finest resolution
        full = full + _sinusoidal_positions(full.shape[1], self.d_model, full.device)

        carried = None  # previous (coarser) scale's output representation
        for i in reversed(range(self.num_scales)):  # coarsest scale first, finest (i=0) last
            stride = self.scale_factor ** i
            enc = F.avg_pool1d(
                full.transpose(1, 2), kernel_size=stride, stride=stride, ceil_mode=True,
            ).transpose(1, 2)  # (B, T_i, d_model)
            t_i = enc.shape[1]

            if carried is None:
                dec = torch.zeros_like(enc)
            else:
                dec = F.interpolate(
                    carried.transpose(1, 2), size=t_i, mode="linear", align_corners=False,
                ).transpose(1, 2)

            mu = ((enc.mean(dim=1) + dec.mean(dim=1)) / 2).unsqueeze(1)  # Eq 7
            combined = (enc - mu) + (dec - mu)  # Eq 8: cross-scale-normalized combination
            carried = self.forecasting_module(combined) + mu  # Algorithm 1: add the mean back

        h = self.norm(carried)  # finest scale's output, length == original T
        pooled = h.mean(dim=1)
        return self.cls_head(pooled), self.reg_head(pooled)


class DSWEmbedding(nn.Module):
    """Dimension-Segment-Wise embedding (Crossformer, Zhang & Yan 2023): each
    variable's series is split into non-overlapping segments of length
    seg_len, and each segment is linearly embedded into one d_model token --
    preserving both *which timestep range* and *which variable* every token
    came from, rather than flattening variables together (time-as-token
    backbones above) or flattening time together (RefrigeratorITransformer).
    """

    def __init__(self, in_channels, window, seg_len, d_model, dropout):
        super().__init__()
        self.seg_len = seg_len
        self.num_segs = -(-window // seg_len)  # ceil division
        self.padded_len = self.num_segs * seg_len
        self.value_embedding = nn.Linear(seg_len, d_model)
        self.pos_embedding = nn.Parameter(torch.randn(in_channels, self.num_segs, d_model) * 0.02)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: (B, C, T)
        t = x.shape[-1]
        if t < self.padded_len:
            x = F.pad(x, (0, self.padded_len - t), mode="replicate")
        segs = x.unfold(-1, self.seg_len, self.seg_len)  # (B, C, num_segs, seg_len)
        h = self.value_embedding(segs) + self.pos_embedding  # (B, C, num_segs, d_model)
        return self.dropout(h)


class CrossDimensionAttention(nn.Module):
    """Cross-dimension stage of the Two-Stage Attention layer (Crossformer):
    a small fixed number of learnable "router" tokens per segment first
    gather information from all D variables (dispatch), then every variable
    reads back from those routers (receive) -- approximating full D x D
    cross-variable attention in O(D) instead of O(D^2).
    """

    def __init__(self, d_model, n_heads, num_routers, dropout):
        super().__init__()
        self.routers = nn.Parameter(torch.randn(num_routers, d_model) * 0.02)
        self.dispatch = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.receive = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)

    def forward(self, x):
        # x: (N, D, d_model), N = batch * num_segs
        n = x.shape[0]
        routers = self.routers.unsqueeze(0).expand(n, -1, -1)  # (N, num_routers, d_model)
        msg, _ = self.dispatch(routers, x, x, need_weights=False)  # routers gather from all dims
        out, _ = self.receive(x, msg, msg, need_weights=False)  # dims read back from the routers
        return out


class TwoStageAttentionLayer(nn.Module):
    """Two-Stage Attention (TSA) layer (Crossformer, Zhang & Yan 2023):
    standard self-attention across each variable's own segment sequence
    (cross-time), followed by router-mediated attention across variables at
    each segment (cross-dimension) -- factoring what would otherwise be one
    large (D x num_segs)^2 attention into two cheap stages.
    """

    def __init__(self, d_model, n_heads, d_ff, num_routers, dropout):
        super().__init__()
        self.time_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.time_norm1 = nn.LayerNorm(d_model)
        self.time_ff = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model),
        )
        self.time_norm2 = nn.LayerNorm(d_model)

        self.dim_attn = CrossDimensionAttention(d_model, n_heads, num_routers, dropout)
        self.dim_norm1 = nn.LayerNorm(d_model)
        self.dim_ff = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model),
        )
        self.dim_norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: (B, D, S, d_model), D = variables, S = segments
        b, d, s, e = x.shape

        # Cross-Time Stage: self-attention along the segment axis, independently per variable
        h = x.reshape(b * d, s, e)
        attn_out, _ = self.time_attn(h, h, h, need_weights=False)
        h = self.time_norm1(h + self.dropout(attn_out))
        h = self.time_norm2(h + self.dropout(self.time_ff(h)))
        h = h.reshape(b, d, s, e)

        # Cross-Dimension Stage: router-mediated attention along the variable axis, per segment
        h2 = h.permute(0, 2, 1, 3).reshape(b * s, d, e)  # (B*S, D, d_model)
        dim_out = self.dim_attn(h2)
        h2 = self.dim_norm1(h2 + self.dropout(dim_out))
        h2 = self.dim_norm2(h2 + self.dropout(self.dim_ff(h2)))
        return h2.reshape(b, s, d, e).permute(0, 2, 1, 3)  # back to (B, D, S, d_model)


class SegmentMerging(nn.Module):
    """Merges every `win_size` adjacent segments (per variable) into one,
    halving the segment axis between encoder layers -- Crossformer's
    hierarchical pyramid, analogous to Informer's distilling conv above but
    operating on segment tokens instead of raw timesteps.
    """

    def __init__(self, d_model, win_size):
        super().__init__()
        self.win_size = win_size
        self.proj = nn.Linear(win_size * d_model, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        # x: (B, D, S, d_model)
        b, d, s, e = x.shape
        pad = (-s) % self.win_size
        if pad:
            last = x[:, :, -1:, :].expand(b, d, pad, e)
            x = torch.cat([x, last], dim=2)
            s = s + pad
        x = x.reshape(b, d, s // self.win_size, self.win_size * e)
        return self.norm(self.proj(x))


class CrossformerEncoder(nn.Module):
    """Stack of TwoStageAttentionLayers with SegmentMerging interleaved
    between each pair, forming Crossformer's coarsening pyramid over segments.
    """

    def __init__(self, d_model, n_heads, d_ff, num_routers, e_layers, win_size, dropout):
        super().__init__()
        self.tsa_layers = nn.ModuleList(
            TwoStageAttentionLayer(d_model, n_heads, d_ff, num_routers, dropout) for _ in range(e_layers)
        )
        self.merges = nn.ModuleList(
            SegmentMerging(d_model, win_size) for _ in range(e_layers - 1)
        )

    def forward(self, x):
        for i, tsa in enumerate(self.tsa_layers):
            x = tsa(x)
            if i < len(self.merges):
                x = self.merges[i](x)
        return x


class RefrigeratorCrossformer(nn.Module):
    """Crossformer backbone (Zhang & Yan, ICLR 2023): DSW embedding turns
    each variable's window into a grid of (variable, segment) tokens,
    `e_layers` Two-Stage Attention layers mix across segments then across
    variables (via the router mechanism), with segment merging between
    layers building a coarsening pyramid. The final (variable, segment) grid
    is mean-pooled into the same task heads used by every other backbone
    here.

    Input: (B, C_in, T) -> (class logits (B, num_classes), regression out (B, num_reg_targets)).
    """

    def __init__(
        self, in_channels=6, num_classes=6, num_reg_targets=2, window=360,
        d_model=64, n_heads=4, d_ff=128, e_layers=3, seg_len=12, win_size=2,
        num_routers=4, dropout=0.1,
    ):
        super().__init__()
        self.embedding = DSWEmbedding(in_channels, window, seg_len, d_model, dropout)
        self.encoder = CrossformerEncoder(d_model, n_heads, d_ff, num_routers, e_layers, win_size, dropout)
        self.norm = nn.LayerNorm(d_model)

        prev = d_model
        self.cls_head = nn.Sequential(
            nn.Linear(prev, prev // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(prev // 2, num_classes),
        )
        self.reg_head = nn.Sequential(
            nn.Linear(prev, prev // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(prev // 2, num_reg_targets),
        )

    def forward(self, x):
        h = self.embedding(x)  # (B, C_in, num_segs, d_model)
        h = self.encoder(h)
        h = self.norm(h)
        pooled = h.mean(dim=(1, 2))  # pool across variables and segments
        return self.cls_head(pooled), self.reg_head(pooled)


class AdaptiveAdjacency(nn.Module):
    """Self-adaptive adjacency matrix (Graph WaveNet, Wu et al. 2019): since
    the six channels here (Ambient, Temp A, Temp B, Power, Energy, Is Dual)
    have no predefined graph structure, two learnable per-node embeddings
    derive a soft, directed adjacency the model discovers on its own, rather
    than requiring a hand-specified topology the way classic GCN (Kipf &
    Welling, 2017) assumes.
    """

    def __init__(self, num_nodes, embed_dim):
        super().__init__()
        self.e1 = nn.Parameter(torch.randn(num_nodes, embed_dim) * 0.01)
        self.e2 = nn.Parameter(torch.randn(num_nodes, embed_dim) * 0.01)

    def forward(self):
        scores = F.relu(self.e1 @ self.e2.transpose(0, 1))
        return torch.softmax(scores, dim=-1)  # (num_nodes, num_nodes), rows sum to 1


class GraphConvLayer(nn.Module):
    """One graph-convolution step (Kipf & Welling, 2017): node features are
    mixed across the (learned) adjacency, then linearly transformed --
    applied identically at every timestep.
    """

    def __init__(self, d_model, dropout):
        super().__init__()
        self.linear = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h, adj):
        # h: (B, T, num_nodes, d_model), adj: (num_nodes, num_nodes)
        mixed = torch.einsum("nm,btmf->btnf", adj, h)
        return self.dropout(F.relu(self.linear(mixed)))


class SpatioTemporalGNNBlock(nn.Module):
    """One spatio-temporal block: a per-node dilated temporal convolution
    (mixing each channel's own history, channel-independent via grouped
    convolution) followed by a graph-convolution step (mixing across
    channels at each timestep via the shared adjacency) -- the interleaved
    temporal/spatial design used by graph-based multivariate time-series
    models such as Graph WaveNet and MTGNN.
    """

    def __init__(self, d_model, num_nodes, dilation, kernel_size, dropout):
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2
        self.num_nodes = num_nodes
        self.d_model = d_model
        self.temporal_conv = nn.Conv1d(
            d_model * num_nodes, d_model * num_nodes, kernel_size,
            padding=padding, dilation=dilation, groups=num_nodes,
        )
        self.bn = nn.BatchNorm1d(d_model * num_nodes)
        self.graph_conv = GraphConvLayer(d_model, dropout)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h, adj):
        # h: (B, T, num_nodes, d_model)
        b, t, n, f = h.shape
        x = h.permute(0, 2, 3, 1).reshape(b, n * f, t)  # (B, num_nodes * d_model, T)
        x = F.relu(self.bn(self.temporal_conv(x)))
        x = x.reshape(b, n, f, t).permute(0, 3, 1, 2)  # back to (B, T, num_nodes, d_model)

        spatial = self.graph_conv(x, adj)
        return self.norm(h + self.dropout(spatial))


class RefrigeratorGNN(nn.Module):
    """Graph Convolutional Network backbone for multivariate time series:
    treats each of the six channels as a node in a graph and alternates
    per-node dilated temporal convolution with graph convolution across a
    self-adaptive learned adjacency, so cross-channel dependency is modelled
    explicitly through graph message-passing rather than picked up only
    implicitly the way the convolutional/attention backbones above do. The
    final (time, node) grid is mean-pooled into the same task heads used
    elsewhere.

    Input: (B, C_in, T) -> (class logits (B, num_classes), regression out (B, num_reg_targets)).
    """

    def __init__(
        self, in_channels=6, num_classes=6, num_reg_targets=2,
        d_model=32, embed_dim=8, num_layers=3, kernel_size=5, dropout=0.3,
    ):
        super().__init__()
        self.num_nodes = in_channels
        self.d_model = d_model
        self.value_embedding = nn.Conv1d(1, d_model, kernel_size=1)
        self.adjacency = AdaptiveAdjacency(in_channels, embed_dim)
        self.blocks = nn.ModuleList(
            SpatioTemporalGNNBlock(d_model, in_channels, dilation=2**i, kernel_size=kernel_size, dropout=dropout)
            for i in range(num_layers)
        )

        prev = d_model
        self.cls_head = nn.Sequential(
            nn.Linear(prev, prev // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(prev // 2, num_classes),
        )
        self.reg_head = nn.Sequential(
            nn.Linear(prev, prev // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(prev // 2, num_reg_targets),
        )

    def forward(self, x):
        # x: (B, C_in, T)
        b, c, t = x.shape
        h = self.value_embedding(x.reshape(b * c, 1, t))  # (B*C, d_model, T)
        h = h.reshape(b, c, self.d_model, t).permute(0, 3, 1, 2)  # (B, T, C, d_model)

        adj = self.adjacency()
        for block in self.blocks:
            h = block(h, adj)

        pooled = h.mean(dim=(1, 2))  # pool across time and nodes
        return self.cls_head(pooled), self.reg_head(pooled)


# =====================================================================
# PatchTST  ("patchtst")
# =====================================================================
class _TaskHeads(nn.Module):
    """Shared cls_head + reg_head pattern used by every backbone in this file."""

    def __init__(self, prev, num_classes, num_reg_targets, dropout):
        super().__init__()
        self.cls_head = nn.Sequential(
            nn.Linear(prev, prev // 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(prev // 2, num_classes),
        )
        self.reg_head = nn.Sequential(
            nn.Linear(prev, prev // 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(prev // 2, num_reg_targets),
        )

    def forward(self, pooled):
        return self.cls_head(pooled), self.reg_head(pooled)


class RefrigeratorPatchTST(nn.Module):
    """PatchTST backbone (Nie et al., ICLR 2023).

    Two ideas make this the standard strong baseline on limited data:

      1. Patching -- each channel's window is cut into non-overlapping (here)
         patches of `patch_len` timesteps, and each patch is linearly embedded
         into one token. This shortens the attention sequence by a factor of
         `patch_len` and lets each token see a small local sub-window, much
         like this repo's own hand-set windowing but learned.
      2. Channel independence -- every channel is embedded and attended over
         *separately*, sharing the same transformer weights, rather than being
         mixed at the input the way a timestep-token transformer does. On few
         samples this drastically cuts the number of cross-channel parameters
         that can overfit; cross-channel information is recombined only at the
         final pooling before the task heads.

    Encoder-only (no forecasting head), mean-pooling the (channel, patch)
    grid into the same task heads used by every other backbone here.

    Input: (B, C_in, T) -> (class logits (B, num_classes), regression out (B, num_reg_targets)).
    """

    def __init__(
        self, in_channels=6, num_classes=6, num_reg_targets=2, window=360,
        patch_len=24, stride=None, d_model=64, n_heads=4, d_ff=128,
        e_layers=3, dropout=0.1,
    ):
        super().__init__()
        stride = stride if stride is not None else patch_len  # non-overlapping by default
        self.patch_len = patch_len
        self.stride = stride
        self.in_channels = in_channels

        num_patches = (window - patch_len) // stride + 1
        self.num_patches = num_patches

        self.value_embedding = nn.Linear(patch_len, d_model)
        self.pos_embedding = nn.Parameter(torch.randn(1, num_patches, d_model) * 0.02)
        self.dropout = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_ff,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=e_layers)
        self.norm = nn.LayerNorm(d_model)
        self.heads = _TaskHeads(d_model, num_classes, num_reg_targets, dropout)

    def _patchify(self, x):
        # x: (B, C, T) -> (B, C, num_patches, patch_len)
        return x.unfold(dimension=-1, size=self.patch_len, step=self.stride)

    def forward(self, x):
        b, c, t = x.shape
        patches = self._patchify(x)                      # (B, C, P, patch_len)
        p = patches.shape[2]
        tokens = self.value_embedding(patches)           # (B, C, P, d_model)
        tokens = tokens.reshape(b * c, p, -1)            # channel-independent: fold C into batch
        tokens = self.dropout(tokens + self.pos_embedding[:, :p, :])

        h = self.encoder(tokens)                         # (B*C, P, d_model)
        h = self.norm(h)
        h = h.mean(dim=1)                                # pool patches -> (B*C, d_model)
        h = h.reshape(b, c, -1).mean(dim=1)              # pool channels -> (B, d_model)
        return self.heads(h)


# =====================================================================
# TimesNet  ("timesnet")
# =====================================================================
class _InceptionBlock2d(nn.Module):
    """Multi-kernel 2D conv block (the parameter-efficient inception used in
    the TimesNet paper's TimesBlock) -- several odd kernel sizes in parallel,
    summed, so the block sees several 2D receptive fields at once."""

    def __init__(self, in_ch, out_ch, num_kernels=3):
        super().__init__()
        self.convs = nn.ModuleList(
            nn.Conv2d(in_ch, out_ch, kernel_size=2 * i + 1, padding=i)
            for i in range(num_kernels)
        )

    def forward(self, x):
        return sum(conv(x) for conv in self.convs) / len(self.convs)


class _TimesBlock(nn.Module):
    """One TimesBlock (Wu et al., ICLR 2023).

    FFT over the time axis finds the `k` dominant frequencies; for each, the
    1D sequence is folded into a 2D (period x num_periods) image so that
    intra-period and inter-period variation become the two spatial axes, a
    2D inception conv processes it, and the results across the k periods are
    recombined by softmax-over-amplitude weighting. This turns 1D periodic
    structure (here, compressor duty cycles) into 2D locality a conv can
    exploit.
    """

    def __init__(self, seq_len, d_model, d_ff, k=3, num_kernels=3):
        super().__init__()
        self.seq_len = seq_len
        self.k = k
        self.conv = nn.Sequential(
            _InceptionBlock2d(d_model, d_ff, num_kernels), nn.GELU(),
            _InceptionBlock2d(d_ff, d_model, num_kernels),
        )

    def _periods(self, x):
        # x: (B, T, d_model) -> top-k periods by mean spectral amplitude
        xf = torch.fft.rfft(x, dim=1)
        amp = xf.abs().mean(dim=0).mean(dim=-1)          # (freq,)
        amp[0] = 0.0                                     # ignore the DC/trend term
        k = min(self.k, amp.shape[0] - 1)
        _, top = torch.topk(amp, k)
        periods = torch.clamp(x.shape[1] // torch.clamp(top, min=1), min=1)
        weights = amp[top]                               # (k,)
        return periods.tolist(), weights

    def forward(self, x):
        b, t, d = x.shape
        periods, weights = self._periods(x)
        outs = []
        for period in periods:
            period = max(1, int(period))
            pad = (period - (t % period)) % period
            xp = F.pad(x, (0, 0, 0, pad)) if pad else x
            rows = xp.shape[1] // period
            img = xp.reshape(b, rows, period, d).permute(0, 3, 1, 2)  # (B, d_model, rows, period)
            img = self.conv(img)
            back = img.permute(0, 2, 3, 1).reshape(b, rows * period, d)[:, :t, :]
            outs.append(back)
        stack = torch.stack(outs, dim=-1)                # (B, T, d, k)
        w = torch.softmax(weights, dim=0).view(1, 1, 1, -1)
        fused = (stack * w).sum(dim=-1)
        return x + fused                                 # residual


class RefrigeratorTimesNet(nn.Module):
    """TimesNet backbone (Wu et al., ICLR 2023): stacks TimesBlocks that use
    FFT-discovered periodicity to reshape the 1D window into 2D and apply 2D
    inception convolutions. Well matched to refrigerator signals whose
    compressor on/off cycles are strongly periodic. The final sequence
    representation is mean-pooled over time into the same task heads used
    elsewhere. Requires a fixed window length (FFT over the time axis).

    Input: (B, C_in, T) -> (class logits (B, num_classes), regression out (B, num_reg_targets)).
    """

    def __init__(
        self, in_channels=6, num_classes=6, num_reg_targets=2, window=360,
        d_model=32, d_ff=64, e_layers=2, k=3, num_kernels=3, dropout=0.1,
    ):
        super().__init__()
        self.value_embedding = nn.Conv1d(in_channels, d_model, kernel_size=3, padding=1)
        self.pos_embedding = nn.Parameter(torch.randn(1, window, d_model) * 0.02)
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            _TimesBlock(window, d_model, d_ff, k=k, num_kernels=num_kernels)
            for _ in range(e_layers)
        )
        self.norms = nn.ModuleList(nn.LayerNorm(d_model) for _ in range(e_layers))
        self.heads = _TaskHeads(d_model, num_classes, num_reg_targets, dropout)

    def forward(self, x):
        h = self.value_embedding(x).transpose(1, 2)      # (B, T, d_model)
        h = self.dropout(h + self.pos_embedding[:, : h.shape[1], :])
        for block, norm in zip(self.blocks, self.norms):
            h = norm(block(h))
        pooled = h.mean(dim=1)                           # (B, d_model)
        return self.heads(pooled)


# =====================================================================
# ROCKET  ("rocket")
# =====================================================================
class RefrigeratorRocket(nn.Module):
    """ROCKET backbone (Dempster et al., 2020), adapted to this multi-task
    head setup.

    ROCKET is deliberately *not* a trained deep network: it applies a large
    bank of random 1D convolution kernels (random length, weights, bias,
    dilation, padding) to the input and summarizes each kernel's activation
    map by two pooled features -- the max, and the proportion of positive
    values (PPV). Those `2 * num_kernels` features feed a small trained linear
    head. Because the feature extractor is frozen/random and only a linear
    head is learned, ROCKET is one of the strongest and cheapest baselines on
    *small* time-series datasets -- exactly this regime -- so it is included
    as a sanity check on whether the deep backbones earn their complexity.

    The random kernels are created once at init from a fixed generator and
    registered as buffers, so they are identical across folds and saved with
    the checkpoint. Only the linear heads train.

    Input: (B, C_in, T) -> (class logits (B, num_classes), regression out (B, num_reg_targets)).
    """

    def __init__(
        self, in_channels=6, num_classes=6, num_reg_targets=2,
        num_kernels=2000, seed=0, dropout=0.0,
    ):
        super().__init__()
        self.num_kernels = num_kernels
        self.in_channels = in_channels
        g = torch.Generator().manual_seed(seed)

        candidate_lengths = torch.tensor([7, 9, 11])
        weights, biases, dilations, paddings, lengths = [], [], [], [], []
        max_len = int(candidate_lengths.max().item())

        for _ in range(num_kernels):
            length = int(candidate_lengths[torch.randint(len(candidate_lengths), (1,), generator=g)].item())
            w = torch.randn(in_channels, length, generator=g)
            w = w - w.mean()                             # ROCKET mean-centres each kernel
            full = torch.zeros(in_channels, max_len)
            full[:, :length] = w
            weights.append(full)
            biases.append(torch.rand(1, generator=g).item() * 2 - 1)  # U(-1, 1)
            A = torch.log2(torch.tensor((80.0 - 1.0) / (length - 1.0)))
            dil = int(2 ** (torch.rand(1, generator=g).item() * A.item()))
            dilations.append(max(1, dil))
            paddings.append(((length - 1) * dilations[-1]) // 2 if torch.rand(1, generator=g).item() > 0.5 else 0)
            lengths.append(length)

        self.register_buffer("kernel_weights", torch.stack(weights))     # (K, C, max_len)
        self.register_buffer("kernel_biases", torch.tensor(biases))      # (K,)
        self.max_len = max_len
        self.dilations = dilations
        self.paddings = paddings
        self.lengths = lengths

        feat_dim = 2 * num_kernels
        self.feature_norm = nn.BatchNorm1d(feat_dim)
        self.heads = _TaskHeads(feat_dim, num_classes, num_reg_targets, dropout)

    @torch.no_grad()
    def _apply_kernels(self, x):
        # x: (B, C, T).  Each kernel k -> (max_pooled, ppv) -> 2 features.
        feats = []
        for k in range(self.num_kernels):
            w = self.kernel_weights[k, :, : self.lengths[k]].unsqueeze(0)  # (1, C, len)
            out = F.conv1d(
                x, w, bias=self.kernel_biases[k].view(1),
                dilation=self.dilations[k], padding=self.paddings[k],
            )                                            # (B, 1, T')
            out = out.squeeze(1)
            mx = out.max(dim=1).values                   # (B,)
            ppv = (out > 0).float().mean(dim=1)          # (B,)
            feats.append(torch.stack([mx, ppv], dim=1))  # (B, 2)
        return torch.cat(feats, dim=1)                   # (B, 2K)

    def forward(self, x):
        # Feature extraction is frozen/random; grad flows only through the heads.
        feats = self._apply_kernels(x)
        feats = self.feature_norm(feats)
        return self.heads(feats)


# =====================================================================
# sLSTM  ("slstm")  -- the scalar-memory xLSTM cell (Beck et al., 2024)
# =====================================================================
class _SLSTMCell(nn.Module):
    """One sLSTM cell (Beck et al., xLSTM, 2024).

    Modernises the LSTM cell with two changes that stabilise training and
    improve memory revision:
      - exponential gating on the input and forget gates (exp instead of
        sigmoid), which lets the cell revise stored magnitude much more
        sharply than a classic LSTM; and
      - a normaliser state `n` that tracks the running gate mass so the cell
        output can be divided back down (stabilised with a max-based `m`
        state), keeping the exponential gates from blowing up.
    This is the scalar-memory variant of xLSTM (no matrix memory), a drop-in
    recurrent cell.
    """

    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.wi = nn.Linear(input_size, hidden_size)
        self.wf = nn.Linear(input_size, hidden_size)
        self.wz = nn.Linear(input_size, hidden_size)
        self.wo = nn.Linear(input_size, hidden_size)
        self.ri = nn.Linear(hidden_size, hidden_size, bias=False)
        self.rf = nn.Linear(hidden_size, hidden_size, bias=False)
        self.rz = nn.Linear(hidden_size, hidden_size, bias=False)
        self.ro = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x, state):
        h, c, n, m = state
        i_tilde = self.wi(x) + self.ri(h)                # pre-activation input gate
        f_tilde = self.wf(x) + self.rf(h)                # pre-activation forget gate
        z = torch.tanh(self.wz(x) + self.rz(h))          # cell input
        o = torch.sigmoid(self.wo(x) + self.ro(h))       # output gate (kept sigmoid)

        # stabilised exponential gating
        m_new = torch.maximum(f_tilde + m, i_tilde)
        i = torch.exp(i_tilde - m_new)
        f = torch.exp(f_tilde + m - m_new)

        c_new = f * c + i * z
        n_new = f * n + i
        h_new = o * (c_new / (n_new + 1e-6))
        return h_new, (h_new, c_new, n_new, m_new)


class RefrigeratorSLSTM(nn.Module):
    """sLSTM backbone (xLSTM, Beck et al. 2024): a stacked recurrent network
    built from sLSTM cells (exponential gating + normaliser/stabiliser
    states) instead of classic LSTM cells. Included because the plain
    LSTM/GRU baselines are already among the strongest models on this small
    dataset, so the natural question is whether the 2024 revision of the
    same recurrent idea does better. Reads the window step-by-step and feeds
    the final hidden state to the same task heads used elsewhere.

    Input: (B, C_in, T) -> (class logits (B, num_classes), regression out (B, num_reg_targets)).
    """

    def __init__(
        self, in_channels=6, num_classes=6, num_reg_targets=2,
        hidden_size=64, num_layers=2, dropout=0.2,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.cells = nn.ModuleList(
            _SLSTMCell(in_channels if i == 0 else hidden_size, hidden_size)
            for i in range(num_layers)
        )
        self.layer_norms = nn.ModuleList(nn.LayerNorm(hidden_size) for _ in range(num_layers))
        self.dropout = nn.Dropout(dropout)
        self.heads = _TaskHeads(hidden_size, num_classes, num_reg_targets, dropout)

    def _init_state(self, b, device):
        z = lambda: torch.zeros(b, self.hidden_size, device=device)
        return [(z(), z(), z(), z()) for _ in range(self.num_layers)]

    def forward(self, x):
        # x: (B, C, T) -> iterate over T
        b, c, t = x.shape
        seq = x.transpose(1, 2)                          # (B, T, C)
        states = self._init_state(b, x.device)
        h_last = None
        for step in range(t):
            inp = seq[:, step, :]
            for li, (cell, ln) in enumerate(zip(self.cells, self.layer_norms)):
                h, states[li] = cell(inp, states[li])
                h = ln(h)
                inp = self.dropout(h)
            h_last = inp
        return self.heads(h_last)


MODEL_TYPES = {
    "tcn": RefrigeratorCNN,
    "kmean": RefrigeratorKMeanCNN,
    "wavenet": RefrigeratorWaveNetCNN,
    "scinet": RefrigeratorSCINet,
    "lstm": RefrigeratorLSTM,
    "rnn": RefrigeratorRNN,
    "gru": RefrigeratorGRU,
    "autoformer": RefrigeratorAutoformer,
    "informer": RefrigeratorInformer,
    "itransformer": RefrigeratorITransformer,
    "ast": RefrigeratorAST,
    "conformer": RefrigeratorConformer,
    "conformer_ltsf": RefrigeratorConformerLTSF,
    "scaleformer": RefrigeratorScaleformer,
    "crossformer": RefrigeratorCrossformer,
    "gnn": RefrigeratorGNN,
    "patchtst": RefrigeratorPatchTST,
    "timesnet": RefrigeratorTimesNet,
    "rocket": RefrigeratorRocket,
    "slstm": RefrigeratorSLSTM,
}


def count_parameters(model):
    """Trainable parameter count (reported in the revised Table 1)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_model(model_type, **kwargs):
    """Construct a model by CLI-facing name (see MODEL_TYPES: 'tcn', 'kmean', 'wavenet', 'scinet',
    'lstm', 'rnn', 'gru', 'autoformer', 'informer', 'itransformer', 'ast', 'conformer',
    'conformer_ltsf', 'scaleformer', 'crossformer', 'gnn').

    Silently drops any kwarg the target class's __init__ doesn't accept (e.g.
    'window' is only meaningful to 'itransformer'), so callers can pass a
    uniform kwarg set regardless of which backbone is selected.
    """
    try:
        cls = MODEL_TYPES[model_type]
    except KeyError:
        raise ValueError(f"unknown model type {model_type!r}, expected one of {sorted(MODEL_TYPES)}")
    accepted = inspect.signature(cls.__init__).parameters
    kwargs = {k: v for k, v in kwargs.items() if k in accepted}
    return cls(**kwargs)


if __name__ == "__main__":
    for name, model in (
        ("tcn", RefrigeratorCNN()),
        ("kmean", RefrigeratorKMeanCNN()),
        ("wavenet", RefrigeratorWaveNetCNN()),
        ("scinet", RefrigeratorSCINet()),
        ("lstm", RefrigeratorLSTM()),
        ("rnn", RefrigeratorRNN()),
        ("gru", RefrigeratorGRU()),
        ("autoformer", RefrigeratorAutoformer()),
        ("informer", RefrigeratorInformer()),
        ("itransformer", RefrigeratorITransformer()),
        ("ast", RefrigeratorAST()),
        ("conformer", RefrigeratorConformer()),
        ("conformer_ltsf", RefrigeratorConformerLTSF()),
        ("scaleformer", RefrigeratorScaleformer()),
        ("crossformer", RefrigeratorCrossformer()),
        ("gnn", RefrigeratorGNN()),
        ("patchtst", RefrigeratorPatchTST()),
        ("timesnet", RefrigeratorTimesNet()),
        ("rocket", RefrigeratorRocket()),
        ("slstm", RefrigeratorSLSTM()),
    ):
        x = torch.randn(8, 6, 360)
        cls_out, reg_out = model(x)
        print(f"[{name}] class logits shape:", cls_out.shape)
        print(f"[{name}] regression out shape:", reg_out.shape)
        print(f"[{name}] num params:", sum(p.numel() for p in model.parameters()))
