"""``scripts/audit_mix.py`` must count rows the way ``scripts/train_specialist.py`` filters them."""
import io
import os
import random
import sys
from collections import Counter

import pytest
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from audit_mix import effective_mix, keep_probability, row_kind  # noqa: E402
from train_specialist import _open, row_to_pair  # noqa: E402


def png(value, mode="L"):
    buf = io.BytesIO()
    Image.new(mode, (8, 8), value).save(buf, "PNG")
    return {"bytes": buf.getvalue()}


IMAGE = png((1, 2, 3), "RGB")


@pytest.mark.parametrize("label, mask, kind, target", [
    (0, None, "authentic", 0),
    (1, png(255), "edited", 255),
    (None, png(0), "untouched", 0),
    (None, None, "no_mask", 255),
])
def test_row_kind_matches_the_trainer(label, mask, kind, target):
    assert row_kind(label, _open(mask)) == kind
    row = {"image": IMAGE, "label": label, "mask": mask}
    keep_all = {"keep_real": 1.0, "keep_synthetic": 1.0}
    assert row_to_pair(row, keep_all, random.Random(0))[1].getextrema()[1] == target
    drop_all = {"keep_real": -1.0, "keep_synthetic": -1.0}
    rejected = row_to_pair(row, drop_all, random.Random(0)) is None
    assert rejected == (kind in ("authentic", "no_mask"))


def test_rejected_rows_move_weight_to_other_sources():
    sources = [{"name": "mixed", "weight": 0.5, "keep_real": 0.2}, {"name": "edits", "weight": 0.5}]
    counts = [Counter(authentic=50, edited=50), Counter(edited=10)]
    report = effective_mix(sources, counts)
    mixed = report["sources"][0]
    assert mixed["config_share"] == 0.5
    assert mixed["effective_share"] == pytest.approx(0.3 / 0.8)  # accepts 0.5 * (0.2 + 1) of its draws
    assert report["empty_target_share"] == pytest.approx(0.05 / 0.8)
    assert keep_probability("authentic", {}) == 0.3
