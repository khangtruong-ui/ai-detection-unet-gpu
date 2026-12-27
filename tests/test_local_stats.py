import numpy as np
import torch

from sid_unet.models.local_stats import (N_STATS, STAT_CHANNELS, LocalStatsHead, image_features,
                                         local_statistics)


def _noise(h=128, w=160, seed=0):
    return torch.randint(0, 256, (3, h, w), generator=torch.Generator().manual_seed(seed)).float()


def test_maps_shape_and_range():
    maps = local_statistics(_noise(), 48)
    assert maps.shape == (N_STATS, 48, 48)
    assert torch.isfinite(maps).all()


def test_small_and_flat_pictures_are_finite():
    maps = local_statistics(torch.full((3, 20, 30), 128.0), 16)
    assert torch.isfinite(maps).all()
    assert maps[3:6].abs().max() == 0  # no variance, no correlation


def test_correlation_tells_shared_from_independent_noise():
    grey = _noise()[:1]
    # channels whose local variance follows the same envelope against independent envelopes
    envelope = torch.linspace(0, 1, 160).repeat(128, 1)
    shared = 128 + (grey.repeat(3, 1, 1) - 128) * envelope
    independent = _noise(seed=1)
    corr = [STAT_CHANNELS.index(n) for n in ("corr_rg", "corr_rb", "corr_gb")]
    assert local_statistics(shared, 32)[corr].mean() > 0.9
    assert local_statistics(independent, 32)[corr].mean() < 0.3


def test_bayer_like_pattern_raises_period_two_response():
    flat = _noise()
    checker = ((torch.arange(128)[:, None] + torch.arange(160)[None]) % 2).float()
    # a green channel whose difference strength alternates on the Bayer lattice
    patterned = flat.clone()
    patterned[1] = 128 + (flat[1] - 128) * (0.2 + 0.8 * checker)
    cfa = [STAT_CHANNELS.index("cfa_diag"), STAT_CHANNELS.index("cfa_anti")]
    assert local_statistics(patterned, 32)[cfa].mean() > 2 * local_statistics(flat, 32)[cfa].mean()


def test_image_features():
    f = image_features(_noise())
    assert f.shape == (8,) and np.isfinite(f).all()


def test_head_starts_as_identity_and_control_ignores_statistics():
    feat, logits = torch.randn(2, 64, 24, 24), torch.randn(2, 1, 24, 24)
    stats = torch.randn(2, N_STATS, 24, 24)
    head = LocalStatsHead(channels=())
    torch.testing.assert_close(head(feat, logits, stats), logits)
    torch.nn.init.ones_(head.out.weight)
    torch.testing.assert_close(head(feat, logits, stats), head(feat, logits, torch.zeros_like(stats)))
    full = LocalStatsHead()
    torch.nn.init.ones_(full.out.weight)
    assert not torch.allclose(full(feat, logits, stats), full(feat, logits, torch.zeros_like(stats)))
