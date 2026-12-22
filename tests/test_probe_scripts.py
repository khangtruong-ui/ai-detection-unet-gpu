"""Offline fusion tooling: dev/eval split integrity and router bookkeeping."""
import importlib.util
import random
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_eval_split_matches_official_sampler_and_dev_is_disjoint():
    cache = _load("probe_cache")
    labels = ["b"] * 300 + ["a"] * 150 + ["c"] * 90
    got = cache.select_indices(labels, per_dataset=120, dev_per_dataset=40, seed=42)

    # the sampler inside SIDMapDataset: one RNG, domains in sorted order, then row order restored
    rng, want = random.Random(42), []
    for dom in sorted(set(labels)):
        pool = [i for i, d in enumerate(labels) if d == dom]
        want.extend(pool if len(pool) <= 120 else rng.sample(pool, 120))

    assert got["eval"] == sorted(want)
    assert not set(got["eval"]) & set(got["dev"])
    by_dom = {d: sum(labels[i] == d for i in got["dev"]) for d in "abc"}
    assert by_dom == {"a": 30, "b": 40, "c": 0}  # capped by what eval leaves over


def test_router_picks_the_expert_with_positive_predicted_gain():
    fuse = _load("probe_fuse")
    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, 3))
    gains = np.stack([np.where(x[:, 0] > 0, 0.5, -0.5), np.where(x[:, 1] > 1, 0.9, -0.5)], 1)
    choose = fuse.fit_router(x, gains, l2=1.0)
    picks = choose(np.array([[2.0, -1.0, 0.0], [-2.0, 2.0, 0.0], [-2.0, -1.0, 0.0]]))
    assert picks.tolist() == [0, 1, -1]

    base = {"iou": np.array([0.1, 0.2, 0.3])}
    experts = [{"iou": np.array([0.9, 0.0, 0.0])}, {"iou": np.array([0.0, 0.8, 0.0])}]
    assert fuse.routed_metrics(picks, base, experts)["iou"].tolist() == [0.9, 0.8, 0.3]
    assert base["iou"].tolist() == [0.1, 0.2, 0.3]  # inputs untouched
