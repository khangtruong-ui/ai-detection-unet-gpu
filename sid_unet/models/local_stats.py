"""Dense version of the local statistics of Wong & Ng, "Local Statistics for Generative Image Detection"
(ICASSP 2025, arXiv:2310.16684), and a small residual head that reads them.

The paper is an **image-level**, camera-against-diffusion detector with three hand-made features. It has no
localization output, so the maps here are our adaptation: each feature is kept per position instead of being
reduced to one number per image. Statistics must be computed on the picture at its own resolution, because
resampling rewrites exactly the pixel correlations they measure.

Channels of :func:`local_statistics`:

* ``logvar_{r,g,b}``: paper feature 2, variance of the 2x2 diagonal and anti-diagonal differences in a
  10 x 10 block, summed (here at every second pixel, not only on a fixed block grid).
* ``corr_{rg,rb,gb}``: paper feature 3, Pearson correlation of those block variances between two colour
  channels, over 5 x 5 neighbouring blocks. The paper does not give its window; 5 is our choice.
* ``cfa_{diag,anti}``: paper feature 1, localized: strength of the period-2 (normalized frequency 0.5)
  component of the high-passed green channel's diagonal differences, the trace of Bayer demosaicing. The
  paper does not give its high-pass filter; a 3 x 3 Laplacian is our choice.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

STAT_CHANNELS = ("logvar_r", "logvar_g", "logvar_b", "corr_rg", "corr_rb", "corr_gb", "cfa_diag", "cfa_anti")
N_STATS = len(STAT_CHANNELS)
BLOCK = 10       # the paper's block size, chosen there to avoid the 8 x 8 JPEG grid
WINDOW = 5       # blocks per side of the correlation window
STRIDE = 2
CFA_WINDOW = 32
_PAIRS = ((0, 1), (0, 2), (1, 2))


def diagonal_differences(x: torch.Tensor) -> tuple:
    """Kernels ``[[1,0],[0,-1]]`` and ``[[0,1],[-1,0]]`` of ``[C, H, W]``, same size (edges replicated)."""
    p = F.pad(x[None], (0, 1, 0, 1), mode="replicate")[0]
    return p[:, :-1, :-1] - p[:, 1:, 1:], p[:, :-1, 1:] - p[:, 1:, :-1]


def block_variance(x: torch.Tensor, block: int = BLOCK, stride: int = STRIDE) -> torch.Tensor:
    """Sum of the block variances of both diagonal differences, ``[C, H, W]`` -> ``[C, H/s, W/s]``."""
    total = 0.0
    for d in diagonal_differences(x):
        d = d[None]
        mean = F.avg_pool2d(d, block, stride=stride, padding=block // 2, count_include_pad=False)
        square = F.avg_pool2d(d * d, block, stride=stride, padding=block // 2, count_include_pad=False)
        total = total + (square - mean * mean).clamp(min=0)
    return total[0]


def local_correlation(v: torch.Tensor, window: int = WINDOW, dilation: int = BLOCK // STRIDE) -> torch.Tensor:
    """Pearson correlation of the channel pairs of ``v`` over a ``window x window`` grid of blocks."""
    pad = dilation * (window // 2)
    v = v.double()
    pairs = torch.stack([v[i] * v[j] for i, j in _PAIRS])
    stacked = torch.cat([v, v * v, pairs])[None]
    stacked = F.pad(stacked, (pad,) * 4, mode="replicate")
    n = stacked.shape[1]
    kernel = stacked.new_full((n, 1, window, window), 1.0 / window ** 2)
    mean = F.conv2d(stacked, kernel, dilation=dilation, groups=n)[0]
    m, m2, mp = mean[:3], mean[3:6], mean[6:]
    var = (m2 - m * m).clamp(min=0)
    out = []
    for k, (i, j) in enumerate(_PAIRS):
        cov = mp[k] - m[i] * m[j]
        out.append((cov / torch.sqrt(var[i] * var[j] + 1e-6)).clamp(-1, 1))
    return torch.stack(out).float()


def cfa_periodicity(green: torch.Tensor, window: int = CFA_WINDOW, stride: int = STRIDE) -> torch.Tensor:
    """``[H, W]`` -> ``[2, H/s, W/s]``: share of the diagonal differences that alternates with period 2."""
    lap = green.new_tensor([[0, -1, 0], [-1, 4, -1], [0, -1, 0]]) / 4.0
    high = F.conv2d(F.pad(green[None, None], (1,) * 4, mode="replicate"), lap[None, None])[0]
    h, w = green.shape
    yy = torch.arange(h, device=green.device)[:, None]
    xx = torch.arange(w, device=green.device)[None, :]
    sign = 1.0 - 2.0 * ((yy + xx) % 2).to(green.dtype)
    out = []
    for d in diagonal_differences(high):
        mag = d.abs()[None]
        args = dict(kernel_size=window, stride=stride, padding=window // 2, count_include_pad=False)
        out.append(F.avg_pool2d(mag * sign, **args).abs() / (F.avg_pool2d(mag, **args) + 1e-3))
    return torch.cat(out, dim=1)[0]


def _minimum_size(x: torch.Tensor, side: int) -> torch.Tensor:
    h, w = x.shape[-2:]
    if h >= side and w >= side:
        return x
    return F.pad(x[None], (0, max(0, side - w), 0, max(0, side - h)), mode="replicate")[0]


@torch.no_grad()
def local_statistics(rgb: torch.Tensor, out_size: int) -> torch.Tensor:
    """``[3, H, W]`` pixels in 0..255 at native resolution -> ``[8, out_size, out_size]``, roughly unit scale."""
    x = _minimum_size(rgb.float(), 64)
    v = block_variance(x)
    corr = local_correlation(v)
    cfa = cfa_periodicity(x[1])
    logvar = (torch.log1p(v) - 4.0) / 3.0
    size = logvar.shape[-2:]
    maps = torch.cat([logvar, corr, F.interpolate(cfa[None] * 5.0, size=size, mode="bilinear",
                                                  align_corners=False)[0]])
    return F.interpolate(maps[None], size=(out_size, out_size), mode="bilinear", align_corners=False,
                         antialias=True)[0]


@torch.no_grad()
def image_features(rgb: torch.Tensor) -> np.ndarray:
    """The paper's image-level features: ``[cfa_percentile x2, log variance x3, mean correlation x3]``."""
    x = _minimum_size(rgb.float(), 64)
    v = block_variance(x, stride=1)
    corr = local_correlation(block_variance(x))
    lap = x.new_tensor([[0, -1, 0], [-1, 4, -1], [0, -1, 0]]) / 4.0
    high = F.conv2d(F.pad(x[1][None, None], (1,) * 4, mode="replicate"), lap[None, None])[0]
    percentiles = []
    for d in diagonal_differences(high):
        g = d[0].abs().cpu().numpy()
        # mean of |difference| along every diagonal, then where frequency 0.5 ranks in its spectrum
        h, w = g.shape
        index = (np.arange(h)[:, None] - np.arange(w)[None, :]) + w - 1
        means = np.bincount(index.ravel(), g.ravel()) / np.maximum(1, np.bincount(index.ravel()))
        means = means[: len(means) // 2 * 2]
        spectrum = np.abs(np.fft.rfft(means - means.mean()))[1:]
        percentiles.append(float((spectrum[:-1] < spectrum[-1]).mean()) if len(spectrum) > 1 else 0.0)
    logvar = torch.log1p(v.flatten(1).mean(1)).cpu().tolist()
    return np.array(percentiles + logvar + corr.flatten(1).mean(1).cpu().tolist(), dtype=np.float32)


def _block(in_ch: int, out_ch: int, dilation: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=dilation, dilation=dilation, bias=False),
        nn.GroupNorm(8, out_ch),
        nn.GELU(),
    )


class LocalStatsHead(nn.Module):
    """Adds a correction to a localizer's logits from its last decoder features and the statistics maps.

    The last convolution starts at zero, so an untrained head leaves the localizer unchanged. Feeding it
    zeros instead of statistics (``channels=()``) is the control arm: same parameters, same training.
    """

    def __init__(self, feat_channels: int = 64, hidden: int = 64,
                 channels: Sequence[int] = tuple(range(N_STATS))) -> None:
        super().__init__()
        self.channels = tuple(int(c) for c in channels)
        keep = torch.zeros(N_STATS)
        keep[list(self.channels)] = 1.0
        self.register_buffer("keep", keep[None, :, None, None])
        self.feat = nn.Conv2d(feat_channels, hidden, 1)
        self.stats = nn.Sequential(_block(N_STATS, hidden), _block(hidden, hidden, 2))
        self.body = nn.Sequential(_block(2 * hidden + 1, hidden), _block(hidden, hidden, 4), _block(hidden, hidden, 8),
                                  _block(hidden, hidden))
        self.out = nn.Conv2d(hidden, 1, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, feat: torch.Tensor, logits: torch.Tensor, stats: torch.Tensor) -> torch.Tensor:
        """``feat`` ``[B, C, h, w]``, ``logits`` ``[B, 1, h, w]``, ``stats`` ``[B, 8, h, w]`` -> logits."""
        x = torch.cat([self.feat(feat), self.stats(stats * self.keep), logits.clamp(-15, 15) / 5.0], dim=1)
        return logits + self.out(self.body(x))
