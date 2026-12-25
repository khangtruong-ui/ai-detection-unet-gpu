"""Native-resolution input and zoom and re-decode in the ``routed`` model, the loader and cross-eval."""
import io
import os
import sys

import numpy as np
import pytest
import torch
from PIL import Image

from sid_unet.models.routed import RoutedLocalizer
from sid_unet.models.zoom import cut, mask_bbox, square_box

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def normalised(pictures, size):
    arr = np.stack([np.asarray(p.resize((size, size), Image.BILINEAR)) for p in pictures])
    return (torch.from_numpy(arr).permute(0, 3, 1, 2).float() / 255 - MEAN) / STD


class Bright(torch.nn.Module):
    """Foreground where the picture is bright, with a chosen certainty; records what it was fed."""

    def __init__(self, certainty: float):
        super().__init__()
        self.certainty, self.seen = certainty, []

    def forward(self, x):
        self.seen.append(tuple(x.shape))
        return ((x[:, :1] > 1.0).float() * 2 - 1) * self.certainty


class Blurry(torch.nn.Module):
    """Unsure on a whole picture, sure when the bright region fills more of the view (a zoomed crop)."""

    def forward(self, x):
        fg = (x[:, :1] > 1.0).float()
        certainty = 1.0 + 8.0 * (fg.mean((1, 2, 3), keepdim=True) > 0.1).float()
        return (fg * 2 - 1) * certainty


def pictures(n=2):
    arr = np.zeros((900, 1200, 3), np.uint8)
    arr[90:270, 120:360] = 255  # 0.1..0.3 of both sides
    return [Image.fromarray(arr) for _ in range(n)]


def test_defaults_do_not_ask_for_native_pictures():
    model = RoutedLocalizer(Bright(1), Bright(2))
    assert not model.needs_native_images
    x = normalised(pictures(), 64)
    assert model(x).shape == (2, 1, 64, 64)


def test_native_expert_reads_the_picture_at_its_own_size_and_requires_it():
    primary, expert = Bright(1), Bright(4)
    model = RoutedLocalizer(primary, expert, native_size=128, expert_native=True)
    native = pictures()
    x = normalised(native, 64)
    with pytest.raises(ValueError, match="own resolution"):
        model(x)
    out = model(x, images_native=native)
    assert out.shape == (2, 1, 64, 64)
    assert expert.seen == [(2, 3, 128, 128)] and primary.seen == [(2, 3, 64, 64)]
    assert model.last_choice.all() and (out[:, 0, 10, 10] > 0).all() and (out[:, 0, 50, 50] < 0).all()


def test_zoom_replaces_only_when_more_confident():
    native = pictures()
    x = normalised(native, 64)
    sure = RoutedLocalizer(Blurry(), Blurry(), native_size=64, zoom_factor=2.0)
    out = torch.sigmoid(sure(x, images_native=native))
    assert sure.last_zoom.all() and out[0, 0, 12, 12] > 0.99

    unsure = RoutedLocalizer(Bright(9), Bright(1), native_size=64, zoom_factor=2.0)
    base = RoutedLocalizer(Bright(9), Bright(1))(x)
    out = unsure(x, images_native=native)
    assert not unsure.last_zoom.any()
    assert torch.allclose(torch.sigmoid(out), torch.sigmoid(base), atol=1e-5)


def test_zoom_leaves_an_empty_mask_alone():
    native = [Image.new("RGB", (300, 200))]
    model = RoutedLocalizer(Bright(1), Bright(2), native_size=64, zoom_factor=2.0)
    out = model(normalised(native, 64), images_native=native)
    assert not model.last_zoom.any() and (out < 0).all()


def test_native_size_is_required():
    with pytest.raises(ValueError, match="expert_input_size"):
        RoutedLocalizer(Bright(1), Bright(2), expert_native=True)


def test_end_to_end_model_matches_the_offline_zoom_variant():
    """The model and ``zoom_fuse``'s ``post:u2:replace:conf`` must cut and paste the same way."""
    import zoom_fuse
    from zoom_probe import protocol_mask, protocol_postprocessor

    native = pictures(1)
    x = normalised(native, 512)
    model = RoutedLocalizer(Blurry(), Blurry(), native_size=64, zoom_factor=2.0)
    out = torch.sigmoid(model(x, images_native=native))[0, 0].numpy()

    base = torch.sigmoid(Blurry()(x))[0, 0].numpy()
    mask = protocol_mask(base, protocol_postprocessor())
    box = square_box(*mask_bbox(mask), 2.0)
    crop = torch.sigmoid(Blurry()(normalised([cut(native[0], box, 64)], 64)))
    crop = torch.nn.functional.interpolate(crop, size=(box[2], box[2]), mode="bilinear", align_corners=False)
    crops = {"u2": [(box, np.round(crop[0, 0].numpy() * 255).astype(np.uint8))]}
    offline = zoom_fuse.variant_map("post:u2:replace:conf", {"routed": base}, crops)
    assert np.abs(out - offline).max() < 2 / 255


def test_loader_keeps_native_pictures_only_on_request(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from sid_unet.dataset.loader import create_eval_dataloader
    from sid_unet.utils.config import load_config

    def png(arr):
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="PNG")
        return {"bytes": buf.getvalue(), "path": None}

    sizes = [(40, 60), (80, 50), (30, 30)]
    pq.write_table(pa.Table.from_pylist([
        {"image": png(np.zeros((h, w, 3), np.uint8)), "mask": png(np.full((h, w), 255, np.uint8)), "dataset": "a"}
        for h, w in sizes]), tmp_path / "cross_test-00000-of-00001.parquet")
    common = [f"data.dataset_name={tmp_path}", "data.batch_size=3", "data.num_workers=1",
              "data.image_size=[32,32]"]
    protocol = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "configs/cross-eval/MVSS-v1-protocol.yaml")
    plain = next(iter(create_eval_dataloader(load_config(protocol, overrides=common))))
    assert "image_native" not in plain
    batch = next(iter(create_eval_dataloader(load_config(protocol, overrides=common + ["data.native_images=true"]))))
    assert [im.size for im in batch["image_native"]] == [(w, h) for h, w in sizes]
    assert batch["image"].shape == (3, 3, 32, 32) and torch.equal(batch["image"], plain["image"])


def test_cross_eval_passes_native_pictures_to_the_model():
    from sid_unet.cross_eval import eval_single_batch
    from sid_unet.metrics.classification import ClassificationMetricTracker
    from sid_unet.metrics.segmentation import SegmentationMetricTracker

    native = pictures()
    batch = {"image": normalised(native, 64), "mask": torch.zeros(2, 1, 64, 64), "label": torch.ones(2).long(),
             "dataset": ["a", "b"], "img_id": ["1", "2"], "image_native": native}
    batch["mask"][:, :, 6:20, 6:20] = 1
    for kept in (None, "b"):
        model = RoutedLocalizer(Bright(1), Bright(4), native_size=64, expert_native=True)
        tracker = SegmentationMetricTracker()
        _, count, _ = eval_single_batch(
            dict(batch), model, lambda out, m, l: (out.mean(), {}), torch.device("cpu"), tracker,
            ClassificationMetricTracker(num_classes=2), dataset_filter=kept)
        assert count == (2 if kept is None else 1) and tracker.compute()[0]["iou"] > 0.7  # one-pixel edges of a 14 px square
