"""Crop geometry, paste-back and variant rules of ``scripts/zoom_probe.py`` / ``zoom_fuse.py``."""
import os
import sys

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

import zoom_fuse  # noqa: E402
import zoom_probe  # noqa: E402
from zoom_probe import FRAME  # noqa: E402


def _inside(box):
    x0, y0, side = box
    return 0 <= x0 and 0 <= y0 and x0 + side <= FRAME and y0 + side <= FRAME


def test_square_box_stays_inside_and_respects_factor_and_minimum():
    x0, y0, side = zoom_probe.square_box(0.9, 0.9, 1.0, 1.0, factor=2.0)
    assert side == int(np.ceil(zoom_probe.MIN_SIDE * FRAME))
    assert (x0 + side, y0 + side) == (FRAME, FRAME)
    wide = zoom_probe.square_box(0.2, 0.45, 0.6, 0.55, factor=2.0)
    assert wide[2] == int(np.ceil(0.8 * FRAME)) and _inside(wide)
    assert zoom_probe.square_box(0.0, 0.0, 0.9, 0.9, factor=2.0) == (0, 0, FRAME)


def test_tiles_cover_the_frame():
    canvas = np.zeros((FRAME, FRAME))
    for x0, y0, side in zoom_probe.tile_boxes():
        assert _inside((x0, y0, side))
        canvas[y0:y0 + side, x0:x0 + side] += 1
    assert canvas.min() >= 1


@pytest.mark.parametrize("seed", range(20))
def test_jittered_box_keeps_the_true_region(seed):
    rng = np.random.default_rng(seed)
    truth = np.zeros((FRAME, FRAME), bool)
    y, x = rng.integers(0, 400, 2)
    h, w = rng.integers(2, 100, 2)
    truth[y:y + h, x:x + w] = True
    x0, y0, side = zoom_probe.jittered_box(truth, 2.0, seed)
    assert _inside((x0, y0, side))
    assert truth[y0:y0 + side, x0:x0 + side].sum() == truth.sum()


def test_scheme_boxes_use_only_the_coarse_mask_except_gt():
    coarse = np.zeros((FRAME, FRAME), bool)
    coarse[10:40, 10:40] = True
    coarse[400:420, 400:420] = True
    empty = np.zeros_like(coarse)
    assert len(zoom_probe.scheme_boxes("u2", coarse, empty, 0)) == 1
    assert len(zoom_probe.scheme_boxes("c2", coarse, empty, 0)) == 2
    assert zoom_probe.scheme_boxes("u2", empty, coarse, 0) == []
    assert len(zoom_probe.scheme_boxes("gt2", empty, coarse, 0)) == 1
    assert zoom_probe.scheme_boxes("full", empty, empty, 0) == [(0, 0, FRAME)]
    with pytest.raises(ValueError):
        zoom_probe.scheme_boxes("zoom", coarse, empty, 0)


def test_crop_image_cuts_the_same_region_of_native_and_frame():
    arr = np.zeros((1024, 2048, 3), np.uint8)
    arr[:512, 1024:] = 255  # top-right quadrant
    native = Image.fromarray(arr)
    frame = native.resize((FRAME, FRAME), Image.BILINEAR)
    for low in (False, True):
        crop = np.asarray(zoom_probe.crop_image(native, frame, (FRAME // 2, 0, FRAME // 2), 64, low))
        assert crop.shape == (64, 64, 3) and crop[1:-1, 1:-1].min() == 255


def test_pack_roundtrip(tmp_path):
    records = [(3, (0, 0, 2), np.array([[1, 2], [3, 4]], np.uint8)), (3, (5, 6, 1), np.array([[9]], np.uint8)),
               (7, (1, 1, 2), np.zeros((2, 2), np.uint8))]
    np.savez(tmp_path / "c.npz", **zoom_probe.pack(records))
    out = zoom_probe.unpack(str(tmp_path / "c.npz"))
    assert sorted(out) == [3, 7] and len(out[3]) == 2
    assert out[3][0][1].tolist() == [[1, 2], [3, 4]] and out[3][1][0] == (5, 6, 1)


def test_paste_modes_and_overlap():
    base = np.full((8, 8), 0.2)
    one, zero = np.full((4, 4), 255, np.uint8), np.zeros((4, 4), np.uint8)
    crops = [((0, 0, 4), one), ((2, 2, 4), zero)]
    out = zoom_fuse.paste(base, crops, "replace")
    assert out[0, 0] == 1 and out[3, 3] == 0.5 and out[5, 5] == 0 and out[7, 7] == 0.2
    assert zoom_fuse.paste(base, crops, "mean")[0, 0] == pytest.approx(0.6)
    assert zoom_fuse.paste(base, crops, "max")[5, 5] == pytest.approx(0.2)
    assert zoom_fuse.paste(base, crops, "replace", outside_zero=True)[7, 7] == 0
    assert zoom_fuse.paste(base, [], "replace") is base


def test_variant_map_fallback_and_options():
    base = np.zeros((FRAME, FRAME))
    maps = {"primary": base, "expert": base, "routed": base}
    on = [((0, 0, 256), np.full((256, 256), 255, np.uint8))]
    crops = {"u2": [], "tiles": on}
    assert zoom_fuse.variant_map("post:u2+tiles:replace", maps, crops)[0, 0] == 1
    assert zoom_fuse.variant_map("post:u2:replace", maps, crops).max() == 0
    assert zoom_fuse.variant_map("post:tiles:replace:side<0.5", maps, crops).max() == 0
    assert zoom_fuse.variant_map("post:tiles:replace:side<0.75", maps, crops).max() == 1
    off = {"tiles": [((0, 0, 256), np.zeros((256, 256), np.uint8))]}
    lit = {"primary": np.full_like(base, 0.9), "expert": base, "routed": np.full_like(base, 0.9)}
    assert zoom_fuse.variant_map("post:tiles:replace:nonempty", lit, off)[0, 0] == 0
    assert zoom_fuse.variant_map("post:tiles:replace:nonempty", lit, {"tiles": [((0, 0, FRAME), np.zeros(
        (FRAME, FRAME), np.uint8))]})[0, 0] == pytest.approx(0.9)
    assert zoom_fuse.variant_map("post:tiles:replace:conf", lit, off)[0, 0] == pytest.approx(0.9)
    # "pre": paste into the specialist, then route against FOCAL by confidence
    assert zoom_fuse.variant_map("pre:tiles:replace", {**maps, "primary": np.full_like(base, 0.6)},
                                 {"tiles": on})[0, 0] == 1


def test_probe_then_fuse_end_to_end(tmp_path, monkeypatch):
    """``zoom_probe.main`` with a stub dataset and model, then ``zoom_fuse.main`` on its output."""
    import torch

    import sid_unet.dataset.loader as loader
    from sid_unet.models.unet import UNet

    n = 3
    images, gts = [], np.zeros((n, FRAME, FRAME), bool)
    for i in range(n):
        arr = np.zeros((600, 900, 3), np.uint8)
        arr[60:180, 90:270] = 255  # 0.1..0.3 of height and width
        images.append({"image": Image.fromarray(arr)})
        gts[i, 51:154, 51:154] = True

    class Dataset:
        data = images

    class Loader:
        dataset = Dataset()

    class Bright(torch.nn.Module):
        """Logit > 0 where the (normalised) picture is bright."""

        def forward(self, x):
            return (x[:, :1] > 1.0).float() * 16 - 8

    monkeypatch.setattr(loader, "create_eval_dataloader", lambda config: Loader())
    monkeypatch.setattr(UNet, "from_checkpoint", classmethod(lambda cls, path, **kw: Bright()))

    probes, out = tmp_path / "probes", tmp_path / "zoom"
    probes.mkdir()
    rows = np.arange(n)
    np.savez(probes / "gt_dev.npz", gt=np.packbits(gts, axis=None), shape=gts.shape,
             dataset=np.array(["a", "a", "b"]), row=rows)
    coarse = (gts * 230).astype(np.uint8)
    coarse[2] = 0  # third image: empty coarse mask, so only the tiles apply
    for name in ("v5", "up768tta"):
        np.savez(probes / f"prob_{name}_dev.npz", prob=coarse, row=rows)

    zoom_probe.main(["--probes", str(probes), "--data-dir", "unused", "--out", str(out), "--crop-size", "64",
                     "--num-workers", "2", "--batch-size", "4", "--precision", "fp32",
                     "--schemes", "full", "u2", "tiles", "gt2"])
    crops = zoom_probe.unpack(str(out / "crop_u2_dev.npz"))
    assert sorted(crops) == [0, 1]
    assert np.load(out / "sizes_dev.npz")["size"].tolist() == [[900, 600]] * n

    zoom_fuse.main(["--probes", str(probes), "--zoom", str(out), "--workers", "1",
                    "--out", str(tmp_path / "r.json")])
    import json

    results = {r["variant"]: r for r in json.loads((tmp_path / "r.json").read_text())}
    assert results[zoom_fuse.PRIMARY]["per_dataset_iou"]["b"] > 0.8  # tiles found what routed missed
    assert results[zoom_fuse.PRIMARY]["delta_iou"] > 0.2
    assert results["ceiling:gt2:outside0"]["iou"] > 0.8
    with pytest.raises(SystemExit):
        zoom_fuse.main(["--probes", str(probes), "--zoom", str(out), "--set", "eval"])


@pytest.mark.parametrize("seed", range(20))
def test_training_zoom_window_contains_the_edit(seed):
    import random

    import train_specialist

    rng = np.random.default_rng(seed)
    mask = np.zeros((300, 500), np.uint8)
    y, x = rng.integers(0, 200), rng.integers(0, 400)
    h, w = rng.integers(1, 100, 2)
    mask[y:y + h, x:x + w] = 255
    x0, y0, side = train_specialist.zoom_window(mask, random.Random(seed))
    assert 0.25 <= side <= 1 and x0 >= 0 and y0 >= 0 and x0 + side <= 1 + 1e-9 and y0 + side <= 1 + 1e-9
    assert x0 <= x / 500 + 1e-9 and (x + w) / 500 <= x0 + side + 1e-9
    assert y0 <= y / 300 + 1e-9 and (y + h) / 300 <= y0 + side + 1e-9
    image, out = train_specialist.augment(Image.new("RGB", (500, 300)), Image.fromarray(mask), 64,
                                          random.Random(seed), zoom_prob=1.0)
    assert image.size == out.size == (64, 64)


def test_augment_is_unchanged_without_zoom():
    import random

    import train_specialist

    arr = np.random.default_rng(0).integers(0, 255, (300, 400, 3), np.uint8)
    mask = np.zeros((300, 400), np.uint8)
    mask[10:60, 10:60] = 255
    for seed in range(5):
        a = train_specialist.augment(Image.fromarray(arr), Image.fromarray(mask), 64, random.Random(seed))
        b = train_specialist.augment(Image.fromarray(arr), Image.fromarray(mask), 64, random.Random(seed), 0.0)
        assert np.array_equal(np.asarray(a[0]), np.asarray(b[0])) and np.array_equal(np.asarray(a[1]), np.asarray(b[1]))


def test_clean_report_on_synthetic_maps(tmp_path):
    import json

    import clean_report

    def cache(folder, truth, v5, spec):
        folder.mkdir()
        rows = np.arange(len(truth))
        np.savez(folder / "gt_eval.npz", gt=np.packbits(truth, axis=None), shape=truth.shape,
                 dataset=np.array(["a"] * len(truth)), row=rows)
        for name, p in (("v5", v5), ("up768tta", spec)):
            np.savez(folder / f"prob_{name}_eval.npz", prob=p, row=rows)

    empty = np.zeros((2, FRAME, FRAME), bool)
    square = empty.copy()
    square[:, 100:200, 100:200] = True
    lit = (square * 250).astype(np.uint8)
    dim = np.zeros_like(lit)
    dim[0, :50, :50] = 140  # one clean image gets a weak region
    cache(tmp_path / "clean", empty, dim, dim)
    cache(tmp_path / "bad", square, lit, lit)
    clean_report.main(["--clean", str(tmp_path / "clean"), "--tampered", str(tmp_path / "bad"),
                       "--tampered-set", "eval", "--out", str(tmp_path / "r.json")])
    report = json.loads((tmp_path / "r.json").read_text())
    assert report["routed"]["clean"]["all"]["share_with_region"] == 0.5
    assert report["routed"]["tampered_iou"] > 0.95
    assert report["routed"]["auroc"]["top1pct"] == 1.0
    assert report["routed"]["gate_specialist"]["0.05"]["clean_flagged"] == 0.0
