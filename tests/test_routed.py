"""routed model: per-image choice, parity with the offline probe scorer, config wiring."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from sid_unet.models.routed import RoutedLocalizer, build_routed, router_features
from sid_unet.models.unet import build_model

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import probe_fuse  # noqa: E402


class Fixed(nn.Module):
    def __init__(self, logits):
        super().__init__()
        self.logits = logits

    def forward(self, x):
        return self.logits


def _logits(values, side=8):
    """One map per value: the left half at that logit, the right half clearly background."""
    out = torch.full((len(values), 1, side, side), -6.0)
    for i, v in enumerate(values):
        out[i, :, :, : side // 2] = v
    return out


def test_confidence_rule_returns_the_more_confident_mask_per_image():
    a, b = _logits([4.0, 1.0, -6.0]), _logits([1.0, 4.0, 2.0])
    model = RoutedLocalizer(Fixed(a), Fixed(b))
    out = model(torch.zeros(3, 3, 8, 8))
    assert model.last_choice.tolist() == [False, True, True]
    assert torch.equal(out[0], a[0]) and torch.equal(out[1], b[1]) and torch.equal(out[2], b[2])


def test_expert_output_is_resized_to_the_input():
    model = RoutedLocalizer(Fixed(_logits([-6.0])), Fixed((_logits([4.0], side=4), None)))
    assert model(torch.zeros(1, 3, 8, 8)).shape == (1, 1, 8, 8)
    assert model.last_choice.tolist() == [True]


def test_features_and_linear_router_match_the_offline_scorer():
    rng = np.random.default_rng(0)
    a = rng.random((40, 16, 16)).astype(np.float32)
    b = (rng.random((40, 16, 16)) ** 2).astype(np.float32)
    a[0] = b[0] = 0.0  # no foreground at all
    want = np.array([probe_fuse.router_features([a[i], b[i]]) for i in range(40)])
    got = router_features(torch.from_numpy(a), torch.from_numpy(b)).numpy()
    np.testing.assert_allclose(got, want, atol=1e-5)

    choose = probe_fuse.fit_router(want, rng.normal(size=(40, 1)), l2=1.0)
    params = {**choose.params, "theta": choose.params["theta"][0]}
    model = RoutedLocalizer(nn.Identity(), nn.Identity(), rule="linear", router=params)
    mine = model.choose_expert(torch.from_numpy(a), torch.from_numpy(b)).numpy()
    np.testing.assert_array_equal(mine, choose(want) == 0)


def test_bad_settings_are_refused():
    with pytest.raises(ValueError):
        RoutedLocalizer(nn.Identity(), nn.Identity(), rule="union")
    with pytest.raises(ValueError):
        RoutedLocalizer(nn.Identity(), nn.Identity(), rule="linear")
    with pytest.raises(ValueError):
        build_routed({"primary": "x"})


def test_build_model_loads_both_checkpoints(tmp_path, monkeypatch):
    paths = {}
    for name in ("primary", "expert"):
        cfg = {"model": {"name": "unet", "features": [4, 8], "aux_classifier": False}}
        net = build_model(cfg)
        paths[name] = str(tmp_path / f"{name}.pt")
        torch.save({"model_state_dict": net.state_dict(), "config": cfg}, paths[name])
    router = tmp_path / "router.json"
    router.write_text(json.dumps({"mu": [0] * 13, "sd": [1] * 13, "theta": [0] * 26 + [1]}))
    model = build_model({"model": {"name": "routed", **paths, "rule": "linear", "router_path": str(router)}})
    assert isinstance(model, RoutedLocalizer)
    with torch.no_grad():
        assert model.eval()(torch.randn(2, 3, 16, 16)).shape == (2, 1, 16, 16)
    assert model.last_choice.all()  # constant positive predicted gain


def test_averaged_expert_is_the_mean_probability_of_members_and_flips():
    from sid_unet.models.routed import AveragedExpert

    a, b = _logits([4.0, -1.0]), _logits([0.0, 2.0])
    out = AveragedExpert([Fixed(a), Fixed(b)])(torch.zeros(2, 3, 8, 8))
    np.testing.assert_allclose(torch.sigmoid(out), (torch.sigmoid(a) + torch.sigmoid(b)) / 2, atol=1e-6)

    class Left(nn.Module):  # foreground follows the left half of the input, so the flip must be undone
        def forward(self, x):
            return x[:, :1] * 12.0 - 6.0

    x = torch.zeros(1, 3, 8, 8)
    x[..., :4] = 1.0
    out = AveragedExpert([Left()], flip=True)(x)
    np.testing.assert_allclose(torch.sigmoid(out), torch.sigmoid(Left()(x)), atol=1e-6)


def test_build_routed_accepts_a_list_of_experts(tmp_path):
    cfg = {"model": {"name": "unet", "features": [4, 8], "aux_classifier": False}}
    path = str(tmp_path / "net.pt")
    torch.save({"model_state_dict": build_model(cfg).state_dict(), "config": cfg}, path)
    model = build_routed({"primary": path, "expert": [path, {"checkpoint": path}]})
    assert len(model.expert.members) == 2
    assert model.eval()(torch.randn(2, 3, 32, 32)).shape == (2, 1, 32, 32)
