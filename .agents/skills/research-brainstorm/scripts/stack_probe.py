#!/usr/bin/env python
"""Can a learned per-pixel combiner of cached probability maps beat routing? CPU only.

Image-grouped 5-fold cross-validation on one split (``dev``): boosted trees see, per pixel, every model's
probability, two local averages of it and two whole-image descriptors. The reference is the label-free
confidence routing between ``--baseline`` and ``--expert``.

    python .agents/skills/research-brainstorm/scripts/stack_probe.py \\
        --probes <dir> --baseline v5 --expert base --extra hook768
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts"))
from probe_fuse import image_stats, load_split, paired_ci  # noqa: E402

from sid_unet.postprocessing import MaskPostProcessor  # noqa: E402

WINDOWS = (9, 33)
PIXELS_PER_IMAGE = 1500
FOLDS = 5


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probes", required=True)
    ap.add_argument("--split", default="dev", choices=["dev"], help="the fit uses labels: never eval")
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--expert", required=True)
    ap.add_argument("--extra", nargs="*", default=[])
    args = ap.parse_args()

    names = [args.baseline, args.expert, *args.extra]
    gt, _, probs = load_split(args.probes, args.split, names)
    post = MaskPostProcessor(min_area=64, fill_holes=True, max_hole_size=256, morphology="open_close",
                             morph_kernel_size=3, threshold=0.5)

    def score(mask: np.ndarray, g: np.ndarray) -> float:
        out, _ = post.process_batch_binary_np(mask.astype(np.uint8)[None, None], collect_stats=False)
        m = out[0, 0].astype(bool)
        union = (m | g).sum()
        return float((m & g).sum() / union) if union else 1.0

    def features(i: int) -> np.ndarray:
        planes, scalars = [], []
        for n in names:
            p = probs[n][i].astype(np.float32) / 255.0
            planes.append(p)
            planes.extend(uniform_filter(p, w) for w in WINDOWS)
            stats = image_stats(p)
            scalars.extend(stats[:2])  # predicted area, mean foreground confidence
        flat = [x.ravel() for x in planes]
        flat.extend(np.full(flat[0].size, s, np.float32) for s in scalars)
        return np.stack(flat, axis=1).astype(np.float32)

    todo = np.array([i for i in range(len(gt)) if gt[i].any()])
    rng = np.random.default_rng(0)
    fold = rng.permutation(len(todo)) % FOLDS

    routed, stacked = np.zeros(len(todo)), np.zeros(len(todo))
    for j, i in enumerate(todo):
        a, b = probs[args.baseline][i] / 255.0, probs[args.expert][i] / 255.0
        pick = b if image_stats(b)[1] > image_stats(a)[1] else a
        routed[j] = score(pick >= 0.5, gt[i])

    xs, ys, owner = [], [], []
    for j, i in enumerate(todo):
        f = features(i)
        take = rng.choice(len(f), PIXELS_PER_IMAGE, replace=False)
        xs.append(f[take])
        ys.append(gt[i].ravel()[take])
        owner.append(np.full(PIXELS_PER_IMAGE, j))
    xs, ys, owner = np.concatenate(xs), np.concatenate(ys), np.concatenate(owner)

    thresholds = (0.3, 0.4, 0.5)
    for k in range(FOLDS):
        train = fold[owner] != k
        model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=31,
                                               min_samples_leaf=2000, random_state=0)
        model.fit(xs[train], ys[train])
        predict = lambda i: model.predict_proba(features(i))[:, 1].reshape(gt[i].shape)  # noqa: E731
        # the cut is chosen on training-fold images only
        sample = rng.choice(np.flatnonzero(fold != k), 60, replace=False)
        maps = [predict(todo[j]) for j in sample]
        cut = max(thresholds, key=lambda t: np.mean([score(m >= t, gt[todo[j]]) for m, j in zip(maps, sample)]))
        for j in np.flatnonzero(fold == k):
            stacked[j] = score(predict(todo[j]) >= cut, gt[todo[j]])
        print(f"fold {k}: cut {cut}  stacked {stacked[fold == k].mean():.4f}  routed {routed[fold == k].mean():.4f}",
              flush=True)

    diff = stacked - routed
    print(f"\nmodels={names} images={len(todo)}")
    print(f"routed  {routed.mean():.4f}\nstacked {stacked.mean():.4f}")
    print(f"stacked - routed: {diff.mean():+.4f}  95% CI [{', '.join(f'{v:+.4f}' for v in paired_ci(diff))}]")


if __name__ == "__main__":
    main()
