"""Per-image routing between a primary localizer and an expert (FOCAL + generative-edit specialist).

Neither mask is edited: for every image one of the two is returned whole. Unions and averages do
worse here, because the primary draws a confident region even when it misses.

Two rules, both computed from label-free statistics of the two probability maps:

* ``confidence`` (default, no parameters): take the expert when the mean probability inside its
  foreground is higher than the primary's.
* ``linear``: a ridge regression of the expert's IoU gain, exported by
  ``scripts/probe_fuse.py --save-router``; take the expert when the predicted gain is positive.

The feature layout matches ``scripts/probe_fuse.py`` (:func:`router_features`).

Two options need the picture at its own resolution, not only the loader's 512 px image
(``docs/zoom_redecode_and_clean_scorecard.md``); ``sid-cross-eval`` passes it as ``images_native``:

* ``expert_native``: the expert reads the native picture resized to ``expert_input_size``.
* ``zoom_factor`` > 0: after routing, the expert re-reads a window ``zoom_factor`` times the box of the
  routed mask, cut from the native picture; the pasted result is kept only if it is more confident.
"""
from __future__ import annotations

import json
import os
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from sid_unet.models.zoom import MIN_SIDE, cut, mask_bbox, square_box
from sid_unet.postprocessing import MaskPostProcessor

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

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


def _fg_confidence(prob: torch.Tensor) -> float:
    fg = prob >= 0.5
    return float(prob[fg].mean()) if fg.any() else 0.0


def _logit(p: torch.Tensor) -> torch.Tensor:
    p = p.clamp(1e-6, 1.0 - 1e-6)
    return torch.log(p) - torch.log1p(-p)


class RoutedLocalizer(nn.Module):
    """Return, per image, either the primary's or the expert's ``[B, 1, H, W]`` mask logits."""

    def __init__(
        self,
        primary: nn.Module,
        expert: nn.Module,
        rule: str = "confidence",
        router: Optional[Mapping[str, Any]] = None,
        native_size: int = 0,
        expert_native: bool = False,
        zoom_factor: float = 0.0,
        zoom_min_side: float = MIN_SIDE,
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

        self.expert_native, self.zoom_factor = bool(expert_native), float(zoom_factor)
        self.zoom_min_side, self.native_size = float(zoom_min_side), int(native_size)
        #: read by ``sid-cross-eval``: pass the pictures at their own resolution as ``images_native``
        self.needs_native_images = self.expert_native or self.zoom_factor > 0
        if self.needs_native_images and self.native_size <= 0:
            raise ValueError("expert_native / zoom_factor need model.expert_input_size (the size crops are read at).")
        #: boolean ``[B]`` of the last forward, True where the zoomed result was kept
        self.last_zoom: Optional[torch.Tensor] = None
        # the MVSS-v1 protocol's post-processing: the zoom window is taken around the mask it would score
        self._post = MaskPostProcessor(min_area=64, fill_holes=True, max_hole_size=256, morphology="open_close",
                                       morph_kernel_size=3, threshold=0.5)

    def choose_expert(self, primary: torch.Tensor, expert: torch.Tensor) -> torch.Tensor:
        """``[B]`` booleans from two ``[B, H, W]`` probability maps."""
        if self.rule == "confidence":
            return map_stats(expert)[:, 1] > map_stats(primary)[:, 1]
        z = ((router_features(primary, expert) - self.mu) / self.sd).clamp(-5, 5)
        design = torch.cat([z, z ** 2, torch.ones_like(z[:, :1])], dim=1)
        return design @ self.theta > 0

    def _read(self, pictures: Sequence[Image.Image], x: torch.Tensor) -> torch.Tensor:
        """Expert probabilities ``[N, 1, native_size, native_size]`` of pictures resized like the loader's."""
        mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
        arr = np.stack([np.asarray(p, dtype=np.uint8) for p in pictures])
        batch = torch.from_numpy(arr).to(x.device).permute(0, 3, 1, 2).float() / 255.0
        batch = (batch - mean) / std
        return torch.sigmoid(_mask_logits(self.expert(batch.to(x.dtype)), batch.shape[-2:]))

    def _zoom(self, prob: torch.Tensor, pictures: Sequence[Image.Image], x: torch.Tensor) -> torch.Tensor:
        """``[B, 1, H, W]`` routed probabilities -> the same, zoomed where that is more confident."""
        frame = prob.shape[-1]
        binary = (prob[:, 0] >= 0.5).to(torch.uint8).cpu().numpy()
        coarse, _ = self._post.process_batch_binary_np(binary[:, None], collect_stats=False)
        todo, boxes = [], []
        for i in range(len(pictures)):
            mask = coarse[i, 0].astype(bool)
            if mask.any():
                todo.append(i)
                boxes.append(square_box(*mask_bbox(mask), self.zoom_factor, self.zoom_min_side, frame))
        kept = torch.zeros(len(pictures), dtype=torch.bool)
        if not todo:
            self.last_zoom = kept
            return prob
        crops = self._read(
            [cut(pictures[i], box, self.native_size, frame) for i, box in zip(todo, boxes)], x).float()
        out = prob.clone()
        for crop, i, (x0, y0, side) in zip(crops, todo, boxes):
            pasted = prob[i, 0].clone()
            pasted[y0:y0 + side, x0:x0 + side] = F.interpolate(
                crop[None], size=(side, side), mode="bilinear", align_corners=False)[0, 0]
            if _fg_confidence(pasted) > _fg_confidence(prob[i, 0]):
                out[i, 0], kept[i] = pasted, True
        self.last_zoom = kept
        return out

    def forward(self, x: torch.Tensor, images_native: Optional[Sequence[Image.Image]] = None) -> torch.Tensor:
        size = x.shape[-2:]
        if self.needs_native_images:
            if images_native is None:
                raise ValueError("this routed model reads pictures at their own resolution (expert_native / "
                                 "zoom_factor); only sid-cross-eval passes them, as `images_native`.")
            if len(images_native) != x.shape[0] or size[0] != size[1]:
                raise ValueError("images_native needs one picture per image and a square input frame.")
        a = _mask_logits(self.primary(x), size)
        if self.expert_native:
            p = self._read([cut(im, (0, 0, size[0]), self.native_size, size[0]) for im in images_native], x)
            b = _logit(F.interpolate(p.float(), size=size, mode="bilinear", align_corners=False))
        else:
            b = _mask_logits(self.expert(x), size)
        with torch.autocast(device_type=x.device.type, enabled=False):
            use = self.choose_expert(torch.sigmoid(a[:, 0]), torch.sigmoid(b[:, 0]))
        self.last_choice = use.detach()
        chosen = torch.where(use[:, None, None, None], b, a)
        if self.zoom_factor > 0:
            chosen = _logit(self._zoom(torch.sigmoid(chosen.float()), images_native, x))
        return chosen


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
    return RoutedLocalizer(
        primary, expert, rule=rule, router=router,
        native_size=int(size or 0),
        expert_native=bool(model_cfg.get("expert_native", False)),
        zoom_factor=float(model_cfg.get("zoom_factor", 0.0) or 0.0),
        zoom_min_side=float(model_cfg.get("zoom_min_side", MIN_SIDE)),
    )
