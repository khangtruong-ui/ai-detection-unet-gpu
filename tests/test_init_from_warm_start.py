"""Tests for ``training.init_from`` warm start (weights-only checkpoint load, fresh schedule/epoch counter)."""

from __future__ import annotations

import os
import tempfile

import torch
from torch.utils.data import DataLoader, Dataset

from sid_unet.training.trainer import Trainer
from sid_unet.utils.config import load_config


class _DS(Dataset):
    def __init__(self, size=4, hw=(32, 32)):
        self.size, self.hw = size, hw

    def __len__(self):
        return self.size

    def __getitem__(self, i):
        return {
            "image": torch.randn(3, *self.hw),
            "mask": torch.ones(1, *self.hw),
            "label": torch.tensor(i % 3, dtype=torch.long),
            "img_id": f"d{i}",
        }


def _cfg(out, epochs):
    return load_config(overrides=[
        f"project.output_dir={out}", "project.device=cpu", f"training.epochs={epochs}",
        "training.batch_size=2", "training.save_latest=true", "model.features=[8, 16]",
        "data.image_size=[32, 32]", "logging.log_interval=1", "logging.save_sample_images=false",
        "training.amp=false",
    ])


def test_init_weights_from_checkpoint_is_weights_only():
    with tempfile.TemporaryDirectory() as src_dir, tempfile.TemporaryDirectory() as dst_dir:
        tl, vl = DataLoader(_DS(4), batch_size=2), DataLoader(_DS(2), batch_size=2)
        t1 = Trainer(config=_cfg(src_dir, 2), train_loader=tl, val_loader=vl)
        t1.train()
        ckpt = os.path.join(src_dir, "checkpoints", "checkpoint_latest.pt")
        assert os.path.exists(ckpt)

        t2 = Trainer(config=_cfg(dst_dir, 1), train_loader=tl, val_loader=vl)
        before = {k: v.clone() for k, v in t2.raw_model.state_dict().items()}
        t2.init_weights_from_checkpoint(ckpt)

        # weights transferred from the source run ...
        src_sd = t1.raw_model.state_dict()
        dst_sd = t2.raw_model.state_dict()
        assert all(torch.allclose(src_sd[k].float(), dst_sd[k].float()) for k in src_sd)
        assert any(not torch.allclose(before[k].float(), dst_sd[k].float()) for k in before)
        # ... but the schedule/bookkeeping is fresh: epoch 1, no history, untouched best score
        assert t2.start_epoch == 1
        assert len(t2.history) == 0
        assert t2.ckpt_manager.best_score == t2.ckpt_manager.best_score  # not NaN
        assert t2.ckpt_manager.best_epoch == -1
        res = t2.train()
        assert [h["epoch"] for h in res["history"]] == [1]
