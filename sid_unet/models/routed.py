"""Per-image routing between a primary localizer and an expert (FOCAL + generative-edit specialist).

Neither mask is edited: for every image one of the two is returned whole. Unions and averages do
worse here, because the primary draws a confident region even when it misses.

Two rules, both computed from label-free statistics of the two probability maps:

* ``confidence`` (default, no parameters): take the expert when the mean probability inside its
  foreground is higher than the primary's.
* ``linear``: a ridge regression of the expert's IoU gain, exported by
  ``scripts/probe_fuse.py --save-router``; take the expert when the predicted gain is positive.

The feature layout matches ``scripts/probe_fuse.py`` (:func:`router_features`).
"""
from __future__ import annotations

import json
import os
from typing import Any, Mapping, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

N_FEATURES = 13  # six statistics per model plus their foreground agreement


def map_stats(prob: torch.Tensor) -> torch.Tensor:
    """``[B, H, W]`` probabilities -> ``[B, 6]``: area, fg conf, bg conf, ambiguous share, max, mean."""
    p = prob.flatten(1).float()
    fg = p >= 0.5
    n_fg = fg.sum(1).float()
    n_bg = p.shape[1] - n_fg
    conf_fg = (p * fg).sum(1) / n_fg.clamp(min=1)
    conf_bg = ((1.0 - p) * ~fg).sum(1) / n_bg.clamp(min=1)
    ambiguous = ((p > 0.2) & (p < 0.8)).float().mean(1)
    return torch.stack([n_fg / p.shape[1], conf_fg, conf_bg, ambiguous, p.amax(1), p.mean(1)], dim=1)


def router_features(primary: torch.Tensor, expert: torch.Tensor) -> torch.Tensor:
    """``[B, 13]`` features of two ``[B, H, W]`` probability maps."""
    a, b = primary.flatten(1) >= 0.5, expert.flatten(1) >= 0.5
    union = (a | b).sum(1).float()
    agree = torch.where(union > 0, (a & b).sum(1).float() / union.clamp(min=1), torch.ones_like(union))
    return torch.cat([map_stats(primary), map_stats(expert), agree[:, None]], dim=1)


def _mask_logits(out: Any, size) -> torch.Tensor:
    if isinstance(out, (tuple, list)):
        out = out[0]
    elif isinstance(out, dict):
        out = out["mask_logits"]
    out = out[:, :1].float()
    if out.shape[-2:] != size:
        out = F.interpolate(out, size=size, mode="bilinear", align_corners=False)
    return out


class AveragedExpert(nn.Module):
    """Mean foreground probability of several experts (and optionally of their horizontal flips).

    Returns ``[B, 1, H, W]`` logits of that mean, so it can stand wherever one expert does.
    """

    def __init__(self, members, flip: bool = False) -> None:
        super().__init__()
        if not members:
            raise ValueError("an averaged expert needs at least one member")
        self.members = nn.ModuleList(members)
        self.flip = bool(flip)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = x.shape[-2:]
        total, count = 0.0, 0
        for member in self.members:
            total = total + torch.sigmoid(_mask_logits(member(x), size))
            count += 1
            if self.flip:
                total = total + torch.sigmoid(_mask_logits(member(x.flip(-1)), size)).flip(-1)
                count += 1
        p = (total / count).clamp(1e-6, 1.0 - 1e-6)
        return torch.log(p) - torch.log1p(-p)


class RoutedLocalizer(nn.Module):
    """Return, per image, either the primary's or the expert's ``[B, 1, H, W]`` mask logits."""

    def __init__(
        self,
        primary: nn.Module,
        expert: nn.Module,
        rule: str = "confidence",
        router: Optional[Mapping[str, Any]] = None,
    ) -> None:
        super().__init__()
        if rule not in ("confidence", "linear"):
            raise ValueError(f"Unknown routing rule '{rule}' (expected 'confidence' or 'linear').")
        if (rule == "linear") != (router is not None):
            raise ValueError("router weights are required for rule='linear' and only for it.")
        self.primary, self.expert, self.rule = primary, expert, rule
        if router is not None:
            mu, sd, theta = (torch.tensor(router[k], dtype=torch.float32).flatten() for k in ("mu", "sd", "theta"))
            if (len(mu), len(sd), len(theta)) != (N_FEATURES, N_FEATURES, 2 * N_FEATURES + 1):
                raise ValueError("router weights do not match the two-model feature layout.")
            self.register_buffer("mu", mu)
            self.register_buffer("sd", sd)
            self.register_buffer("theta", theta)
        self.in_channels, self.out_channels = 3, 1
        #: boolean ``[B]`` of the last forward, True where the expert was chosen
        self.last_choice: Optional[torch.Tensor] = None

    def choose_expert(self, primary: torch.Tensor, expert: torch.Tensor) -> torch.Tensor:
        """``[B]`` booleans from two ``[B, H, W]`` probability maps."""
        if self.rule == "confidence":
            return map_stats(expert)[:, 1] > map_stats(primary)[:, 1]
        z = ((router_features(primary, expert) - self.mu) / self.sd).clamp(-5, 5)
        design = torch.cat([z, z ** 2, torch.ones_like(z[:, :1])], dim=1)
        return design @ self.theta > 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = x.shape[-2:]
        a = _mask_logits(self.primary(x), size)
        b = _mask_logits(self.expert(x), size)
        with torch.autocast(device_type=x.device.type, enabled=False):
            use = self.choose_expert(torch.sigmoid(a[:, 0]), torch.sigmoid(b[:, 0]))
        self.last_choice = use.detach()
        return torch.where(use[:, None, None, None], b, a)


def _load_expert(spec, input_size) -> nn.Module:
    """``spec``: a checkpoint reference, or a mapping ``{checkpoint, input_size}``."""
    from sid_unet.models.unet import UNet

    if isinstance(spec, Mapping):
        spec, input_size = spec.get("checkpoint"), spec.get("input_size", input_size)
    if not spec:
        raise ValueError("every expert needs a checkpoint (path or Hugging Face reference).")
    expert = UNet.from_checkpoint(str(spec))
    if input_size:
        if not hasattr(expert, "input_size"):
            raise ValueError("an expert input size needs an expert with an `input_size` setting.")
        expert.input_size = int(input_size)
    return expert


def build_routed(model_cfg: Mapping[str, Any]) -> RoutedLocalizer:
    """Build from config: ``primary`` / ``expert`` are checkpoints (path or Hugging Face reference).

    ``expert`` may also be a list (of references or ``{checkpoint, input_size}``): their probabilities are
    averaged (:class:`AveragedExpert`); ``expert_flip_tta`` adds the horizontally flipped views.
    """
    from sid_unet.models.unet import UNet

    for key in ("primary", "expert"):
        if not model_cfg.get(key):
            raise ValueError(f"routed model needs model.{key} (checkpoint path or Hugging Face reference).")
    primary = UNet.from_checkpoint(str(model_cfg.get("primary")))
    spec, size = model_cfg.get("expert"), model_cfg.get("expert_input_size", None)
    flip = bool(model_cfg.get("expert_flip_tta", False))
    if isinstance(spec, (list, tuple)):
        expert = AveragedExpert([_load_expert(s, size) for s in spec], flip=flip)
    else:
        expert = _load_expert(spec, size)
        if flip:
            expert = AveragedExpert([expert], flip=True)

    rule = str(model_cfg.get("rule", "confidence"))
    router = None
    if rule == "linear":
        path = model_cfg.get("router_path", None)
        if not path or not os.path.isfile(str(path)):
            raise FileNotFoundError(f"rule='linear' needs model.router_path, got {path!r}.")
        with open(str(path)) as handle:
            router = json.load(handle)
    return RoutedLocalizer(primary, expert, rule=rule, router=router)
