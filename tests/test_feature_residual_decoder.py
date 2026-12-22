"""Tests for the optional zero-initialised FOCAL feature-residual decoder (``feature_residual_decoder``)."""

from __future__ import annotations

import torch

from sid_unet.models.focal import FOCAL
from sid_unet.models.unet import build_model
from sid_unet.utils.config import ConfigDict, DEFAULT_CONFIG, deep_merge


def _make(decoder: bool) -> FOCAL:
    return FOCAL(
        backbone="hrnet",
        finetune_mode="hybrid",
        use_feature_adapter=True,
        cluster_residual_max_scale=2.5,
        detach_refiner_feats=True,
        feature_residual_decoder=decoder,
        feature_residual_max_scale=3.0,
        feature_residual_dim=32,
    )


def test_feature_residual_decoder_zero_init_parity_and_gradient_flow():
    torch.manual_seed(0)
    base = _make(False).eval()
    dec = _make(True).eval()
    assert base.feature_residual is None and dec.feature_residual is not None
    missing = dec.load_state_dict(base.state_dict(), strict=False)
    assert all(k.startswith("feature_residual.") for k in missing.missing_keys)

    x = torch.rand(2, 3, 128, 128)
    with torch.no_grad():
        out_b = base(x, return_dict=True)["mask_logits"]
        out_d = dec(x, return_dict=True)["mask_logits"]
    # zero-init out_conv => exact step-0 parity with the decoder-free model
    assert torch.allclose(out_b, out_d, atol=1e-6)

    # trainable + receives gradient from the mask loss; bounded by feature_residual_max_scale
    dec.train()
    gt = (torch.rand(2, 1, 128, 128) > 0.7).float()
    out = dec(x, gt_masks=gt, return_dict=True)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(out["mask_logits"].float(), gt)
    loss.backward()
    g = dec.feature_residual.out_conv.weight.grad
    assert g is not None and float(g.abs().sum()) > 0.0
    with torch.no_grad():
        dec.eval()
        ref = dec(x, return_dict=True)["mask_logits"]  # same BN state as the shifted pass below
        dec.feature_residual.out_conv.weight.fill_(5.0)
        dec.feature_residual.out_conv.bias.fill_(5.0)
        shifted = dec(x, return_dict=True)["mask_logits"]
    delta = (shifted - ref).abs().max()
    assert 0.5 < float(delta) <= 3.0 + 1e-3  # active, but bounded by feature_residual_max_scale * tanh


def test_feature_residual_decoder_config_plumbing():
    cfg = ConfigDict(deep_merge(DEFAULT_CONFIG, {
        "model": {
            "name": "focal", "backbone": "hrnet", "finetune_mode": "hybrid", "pretrained": True,
            "feature_residual_decoder": True, "feature_residual_max_scale": 2.0, "feature_residual_dim": 32,
        },
    }))
    model = build_model(cfg)
    assert model.feature_residual is not None
    assert model.feature_residual_max_scale == 2.0
