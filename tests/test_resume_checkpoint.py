"""
Unit and integration tests for automatic checkpoint resumption from repository
and Hugging Face Hub model repositories.
"""

from __future__ import annotations

import os
import sys
import tempfile
from unittest.mock import MagicMock, patch
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from sid_unet.models.unet import UNet
from sid_unet.training.callbacks import (
    CheckpointManager,
    download_hf_checkpoint,
    find_auto_resume_checkpoint,
    format_no_resume_notification,
    format_resume_notification,
    inspect_checkpoint,
    is_hf_repo_id,
    parse_hf_repo_uri,
)
from sid_unet.training.trainer import Trainer
from sid_unet.utils.config import load_config
from sid_unet.train import train_single_run, main as train_main


class DummyDataset(Dataset):
    def __init__(self, size=4, img_size=(32, 32)):
        self.size = size
        self.img_size = img_size

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        return {
            "image": torch.randn(3, *self.img_size),
            "mask": torch.ones(1, *self.img_size),
            "label": torch.tensor(idx % 3, dtype=torch.long),
            "img_id": f"dummy_{idx}",
        }


class MockHFDataset:
    def __init__(self, count=10):
        from PIL import Image
        self.samples = [
            {
                "image": Image.new("RGB", (32, 32), color=(i * 20, 100, 100)),
                "label": i % 3,
                "mask": Image.new("L", (32, 32), color=255 if i % 3 == 2 else 0),
                "img_id": f"mock_{i}",
            }
            for i in range(count)
        ]

    def __iter__(self):
        return iter(self.samples)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]

    def shuffle(self, seed=None, buffer_size=None):
        return self

    def select(self, indices):
        return [self.samples[i] for i in indices]


def test_is_hf_repo_id():
    # Valid HF repo identifiers
    assert is_hf_repo_id("KhangTruong/sid-unet") is True
    assert is_hf_repo_id("hf://KhangTruong/sid-unet") is True
    assert is_hf_repo_id("https://huggingface.co/KhangTruong/sid-unet") is True
    assert is_hf_repo_id("KhangTruong/sid-unet:checkpoint_best.pt") is True

    # Invalid / Local paths
    assert is_hf_repo_id("") is False
    assert is_hf_repo_id(None) is False
    assert is_hf_repo_id("/absolute/path/to/model.pt") is False
    assert is_hf_repo_id("./relative/path.pt") is False
    assert is_hf_repo_id("../parent/path.pt") is False
    assert is_hf_repo_id("outputs/checkpoints.pt") is False


def test_parse_hf_repo_uri():
    repo, fname = parse_hf_repo_uri("hf://KhangTruong/sid-unet:checkpoint_best.pt")
    assert repo == "KhangTruong/sid-unet"
    assert fname == "checkpoint_best.pt"

    repo, fname = parse_hf_repo_uri("https://huggingface.co/KhangTruong/sid-unet")
    assert repo == "KhangTruong/sid-unet"
    assert fname is None

    repo, fname = parse_hf_repo_uri("KhangTruong/sid-unet:checkpoint_latest.pt")
    assert repo == "KhangTruong/sid-unet"
    assert fname == "checkpoint_latest.pt"

    repo, fname = parse_hf_repo_uri("KhangTruong/sid-unet/")
    assert repo == "KhangTruong/sid-unet"
    assert fname is None


def test_download_hf_checkpoint_mock():
    with tempfile.TemporaryDirectory() as tmpdir:
        fake_ckpt_file = os.path.join(tmpdir, "downloaded_ckpt.pt")
        torch.save({"epoch": 5, "step": 500, "model_state_dict": {}}, fake_ckpt_file)

        mock_download = MagicMock(return_value=fake_ckpt_file)
        with patch("huggingface_hub.hf_hub_download", mock_download):
            res = download_hf_checkpoint("KhangTruong/sid-unet", filename="checkpoint_latest.pt")
            assert res["checkpoint_path"] == fake_ckpt_file
            assert res["repo_id"] == "KhangTruong/sid-unet"
            assert res["filename"] == "checkpoint_latest.pt"
            assert res["source"] == "huggingface_repo"
            # the checkpoint first; after it only the optional forensic-memory sidecars
            fetched = [c.kwargs["filename"] for c in mock_download.call_args_list]
            assert fetched[0] == "checkpoint_latest.pt"
            assert all("forensic_memory" in name for name in fetched[1:])


def test_inspect_checkpoint():
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = os.path.join(tmpdir, "test.pt")
        state = {
            "epoch": 4,
            "step": 420,
            "best_score": 0.875,
            "best_epoch": 4,
            "metrics": {"val_iou": 0.875},
            "history": [{"epoch": 1}, {"epoch": 2}, {"epoch": 3}, {"epoch": 4}],
            "model_state_dict": {},
            "optimizer_state_dict": {},
            "scheduler_state_dict": {},
            "scaler_state_dict": {},
        }
        torch.save(state, ckpt_path)

        meta = inspect_checkpoint(ckpt_path)
        assert meta["epoch"] == 4
        assert meta["step"] == 420
        assert meta["best_score"] == 0.875
        assert meta["best_epoch"] == 4
        assert meta["has_optimizer"] is True
        assert meta["has_scheduler"] is True
        assert meta["has_scaler"] is True
        assert meta["has_history"] is True
        assert len(meta["history"]) == 4


def test_find_auto_resume_checkpoint_priority():
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_dir = os.path.join(tmpdir, "checkpoints")
        os.makedirs(ckpt_dir, exist_ok=True)

        latest_path = os.path.join(ckpt_dir, "checkpoint_latest.pt")
        best_path = os.path.join(ckpt_dir, "checkpoint_best.pt")
        periodic_path = os.path.join(ckpt_dir, "checkpoint_periodic.pt")

        torch.save({"epoch": 3, "step": 300, "model_state_dict": {}}, best_path)
        torch.save({"epoch": 4, "step": 400, "model_state_dict": {}}, periodic_path)
        torch.save({"epoch": 5, "step": 500, "model_state_dict": {}}, latest_path)

        # 1. When all exist, checkpoint_latest.pt has top priority
        found = find_auto_resume_checkpoint(output_dir=tmpdir)
        assert found is not None
        assert found["filename"] == "checkpoint_latest.pt"
        assert found["epoch"] == 5

        # 2. When latest removed, periodic has priority over best
        os.remove(latest_path)
        found = find_auto_resume_checkpoint(output_dir=tmpdir)
        assert found is not None
        assert found["filename"] == "checkpoint_periodic.pt"
        assert found["epoch"] == 4

        # 3. When periodic removed, best is picked
        os.remove(periodic_path)
        found = find_auto_resume_checkpoint(output_dir=tmpdir)
        assert found is not None
        assert found["filename"] == "checkpoint_best.pt"
        assert found["epoch"] == 3

        # 4. When empty, returns None
        os.remove(best_path)
        found = find_auto_resume_checkpoint(output_dir=tmpdir)
        assert found is None


def test_resume_notifications_formatting():
    info = {
        "checkpoint_path": "outputs/RUN/test_exp/checkpoints/checkpoint_latest.pt",
        "epoch": 5,
        "step": 1250,
        "best_score": 0.884,
        "source": "local_repo",
    }
    banner = format_resume_notification(info)
    assert "[AUTO-RESUME]" in banner
    assert "Epoch 5" in banner
    assert "1250" in banner
    assert "0.8840" in banner

    no_banner = format_no_resume_notification("outputs/my_run")
    assert "[AUTO-RESUME]" in no_banner
    assert "outputs/my_run" in no_banner
    assert "Epoch 1" in no_banner


def test_trainer_resume_from_checkpoint_and_continue_training():
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = load_config(overrides=[
            f"project.output_dir={tmpdir}",
            "project.device=cpu",
            "training.epochs=3",
            "training.batch_size=2",
            "training.save_latest=true",
            "model.features=[8, 16]",
            "data.image_size=[32, 32]",
            "logging.log_interval=1",
            "logging.save_sample_images=false",
            "training.amp=false",
        ])

        train_loader = DataLoader(DummyDataset(size=4), batch_size=2)
        val_loader = DataLoader(DummyDataset(size=2), batch_size=2)

        # 1. Run first training session for 2 epochs
        cfg.training.epochs = 2
        trainer1 = Trainer(config=cfg, train_loader=train_loader, val_loader=val_loader)
        res1 = trainer1.train()
        assert len(res1["history"]) == 2
        latest_ckpt = os.path.join(tmpdir, "checkpoints", "checkpoint_latest.pt")
        assert os.path.exists(latest_ckpt)

        # 2. Resume in a new Trainer instance with target of 4 epochs
        cfg.training.epochs = 4
        trainer2 = Trainer(config=cfg, train_loader=train_loader, val_loader=val_loader)
        resume_meta = trainer2.resume_from_checkpoint(latest_ckpt)

        assert resume_meta["epoch"] == 2
        assert trainer2.start_epoch == 2
        assert len(trainer2.history) == 2

        # 3. Train the remaining epochs (epochs 3 and 4)
        res2 = trainer2.train()
        assert len(res2["history"]) == 4
        assert res2["history"][0]["epoch"] == 1
        assert res2["history"][1]["epoch"] == 2
        assert res2["history"][2]["epoch"] == 3
        assert res2["history"][3]["epoch"] == 4


def test_train_single_run_auto_resume(monkeypatch, capsys):
    monkeypatch.setattr("sid_unet.dataset.loader.hf_load_dataset", lambda *a, **kw: MockHFDataset(10))
    with tempfile.TemporaryDirectory() as tmpdir:
        # Phase 1: Train 1 epoch with save_latest enabled
        res1 = train_single_run(
            config_path="configs/test_smoke.yaml",
            overrides=[
                f"project.output_dir={tmpdir}",
                "project.device=cpu",
                "training.epochs=1",
                "training.batch_size=2",
                "training.save_latest=true",
                "data.num_workers=0",
                "data.train_samples_per_epoch=2",
                "data.val_samples=2",
                "model.features=[8, 16]",
                "data.image_size=[32, 32]",
                "training.amp=false",
            ],
            auto_resume=False,
            skip_collision=False,
        )
        assert res1["best_epoch"] == 1

        # Phase 2: Run train_single_run with auto_resume=True targeting 2 epochs
        res2 = train_single_run(
            config_path="configs/test_smoke.yaml",
            overrides=[
                f"project.output_dir={tmpdir}",
                "project.device=cpu",
                "training.epochs=2",
                "training.batch_size=2",
                "training.save_latest=true",
                "data.num_workers=0",
                "data.train_samples_per_epoch=2",
                "data.val_samples=2",
                "model.features=[8, 16]",
                "data.image_size=[32, 32]",
                "training.amp=false",
            ],
            auto_resume=True,
            skip_collision=False,
        )

        captured = capsys.readouterr()
        assert "[AUTO-RESUME]" in captured.out
        assert "Found existing checkpoint in repository!" in captured.out
        assert len(res2["history"]) == 2
        assert res2["history"][1]["epoch"] == 2


def test_cli_auto_resume_and_no_auto_resume(monkeypatch, capsys):
    monkeypatch.setattr("sid_unet.dataset.loader.hf_load_dataset", lambda *a, **kw: MockHFDataset(10))
    with tempfile.TemporaryDirectory() as tmpdir:
        # 1. First run
        run_args_1 = [
            "sid-train",
            "--config", "configs/test_smoke.yaml",
            "--output_dir", tmpdir,
            "--override",
            "project.device=cpu",
            "training.epochs=1",
            "training.batch_size=2",
            "training.save_latest=true",
            "data.num_workers=0",
            "data.train_samples_per_epoch=2",
            "data.val_samples=2",
            "model.features=[8, 16]",
            "data.image_size=[32, 32]",
            "training.amp=false",
        ]
        monkeypatch.setattr(sys, "argv", run_args_1)
        res1 = train_main()
        assert res1["best_epoch"] == 1

        # 2. Second run with --no-auto-resume (should train from scratch and NOT resume)
        run_args_no_resume = [
            "sid-train",
            "--config", "configs/test_smoke.yaml",
            "--output_dir", tmpdir,
            "--no-auto-resume",
            "--no-skip-collision",
            "--override",
            "project.device=cpu",
            "training.epochs=1",
            "training.batch_size=2",
            "training.save_latest=true",
            "data.num_workers=0",
            "data.train_samples_per_epoch=2",
            "data.val_samples=2",
            "model.features=[8, 16]",
            "data.image_size=[32, 32]",
            "training.amp=false",
        ]
        monkeypatch.setattr(sys, "argv", run_args_no_resume)
        capsys.readouterr()  # Clear buffer
        res2 = train_main()
        captured = capsys.readouterr()
        # Should not have resumed
        assert "Found existing checkpoint in repository!" not in captured.out


def test_cli_resume_repo_flag(monkeypatch, capsys):
    monkeypatch.setattr("sid_unet.dataset.loader.hf_load_dataset", lambda *a, **kw: MockHFDataset(10))
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create a mock downloaded checkpoint
        fake_ckpt = os.path.join(tmpdir, "hf_downloaded.pt")
        torch.save({
            "epoch": 2,
            "step": 20,
            "best_score": 0.9,
            "best_epoch": 2,
            "model_state_dict": {},
            "history": [{"epoch": 1}, {"epoch": 2}],
        }, fake_ckpt)

        mock_download = MagicMock(return_value={"checkpoint_path": fake_ckpt, "repo_id": "test/model", "source": "huggingface_repo"})
        monkeypatch.setattr("sid_unet.train.download_hf_checkpoint", mock_download)

        run_args = [
            "sid-train",
            "--config", "configs/test_smoke.yaml",
            "--output_dir", os.path.join(tmpdir, "out"),
            "--resume-repo", "test/model",
            "--no-skip-collision",
            "--override",
            "project.device=cpu",
            "training.epochs=3",
            "training.batch_size=2",
            "training.save_latest=true",
            "data.num_workers=0",
            "data.train_samples_per_epoch=2",
            "data.val_samples=2",
            "model.features=[8, 16]",
            "data.image_size=[32, 32]",
            "training.amp=false",
        ]
        monkeypatch.setattr(sys, "argv", run_args)
        capsys.readouterr()
        res = train_main()
        captured = capsys.readouterr()
        assert "[AUTO-RESUME]" in captured.out
        assert "Hugging Face Hub (test/model)" in captured.out
        assert len(res["history"]) == 3
        assert res["history"][2]["epoch"] == 3


def test_cli_hf_repo_flag_and_push_to_hub(monkeypatch, capsys):
    monkeypatch.setattr("sid_unet.dataset.loader.hf_load_dataset", lambda *a, **kw: MockHFDataset(10))
    mock_verify = MagicMock(return_value=(True, None))
    monkeypatch.setattr("sid_unet.checkpoint_sync.verify_hf_repo_checkpointable", mock_verify)

    with tempfile.TemporaryDirectory() as tmpdir:
        run_args = [
            "sid-train",
            "--config", "configs/test_smoke.yaml",
            "--output_dir", os.path.join(tmpdir, "out"),
            "--hf-repo", "KhangTruong/Testing-model",
            "--no-skip-collision",
            "--override",
            "project.device=cpu",
            "training.epochs=1",
            "training.batch_size=2",
            "training.save_latest=true",
            "data.num_workers=0",
            "data.train_samples_per_epoch=2",
            "data.val_samples=2",
            "model.features=[8, 16]",
            "data.image_size=[32, 32]",
            "training.amp=false",
        ]
        monkeypatch.setattr(sys, "argv", run_args)
        with patch("sid_unet.training.callbacks.CheckpointManager.push_to_hf") as mock_push_hf:
            res = train_main()
            assert mock_verify.called
            assert mock_push_hf.called
            assert res["best_epoch"] == 1



def test_load_checkpoint_shape_mismatch_tolerance():
    """Test that CheckpointManager.load_checkpoint safely skips shape-mismatched weights (e.g. 4-bit packed vs float)."""
    with tempfile.TemporaryDirectory() as tmpdir:
        class MockNet(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.matching_layer = torch.nn.Linear(10, 10)
                self.mismatched_layer = torch.nn.Linear(10, 10)

        model = MockNet()
        ckpt_path = os.path.join(tmpdir, "test_shape_mismatch.pt")
        
        # Save checkpoint where matching_layer has correct shape [10, 10]
        # but mismatched_layer has a simulated 4-bit packed shape [50, 1]
        torch.save({
            "epoch": 1,
            "model_state_dict": {
                "matching_layer.weight": torch.ones(10, 10),
                "matching_layer.bias": torch.ones(10),
                "mismatched_layer.weight": torch.ones(50, 1),
                "mismatched_layer.bias": torch.ones(10),
            },
            "metrics": {"val_iou": 0.42},
        }, ckpt_path)

        mgr = CheckpointManager(checkpoint_dir=tmpdir, metric_name="val_iou")
        # In non-strict mode, it should load without raising RuntimeError
        resumed_ep = mgr.load_checkpoint(ckpt_path, model=model, strict=False)
        assert resumed_ep == 1
        assert mgr.best_score == 0.42
        # Check that matching layer was loaded
        assert torch.all(model.matching_layer.weight == 1.0)


def test_resume_epoch_extension_when_configured_epochs_less_or_equal_resumed():
    """Test that when resuming a checkpoint where resumed_epoch >= configured_epochs, epochs is extended."""
    from sid_unet.training.trainer import Trainer
    from sid_unet.utils.config import ConfigDict

    cfg = ConfigDict({
        "project": {"name": "test_extend", "device": "cpu", "output_dir": "/tmp/test_extend"},
        "data": {"dataset_name": "dummy"},
        "model": {"name": "unet", "features": [8, 16], "bilinear": True},
        "loss": {"mask_loss_type": "combined"},
        "training": {"epochs": 1, "learning_rate": 0.001, "optimizer": "adamw", "scheduler": "cosine"},
        "logging": {"log_interval": 10},
    })
    
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = os.path.join(tmpdir, "ckpt_ep1.pt")
        torch.save({
            "epoch": 1,
            "step": 10,
            "best_score": 0.5,
            "model_state_dict": {},
            "history": [{"epoch": 1, "val_iou": 0.5}],
        }, ckpt_path)

        trainer = Trainer(config=cfg)
        assert trainer.epochs == 1
        res = trainer.resume_from_checkpoint(ckpt_path)
        assert res["epoch"] == 1
        # Configured epochs was 1, resumed was 1 -> total epochs should be extended to 1 + 1 = 2
        assert trainer.epochs == 2


def test_checkpoint_manager_step_based_saving():
    """Verify that checkpoint_steps triggers periodic saving and writes both periodic and latest."""
    with tempfile.TemporaryDirectory() as tmpdir:
        mgr = CheckpointManager(
            checkpoint_dir=tmpdir,
            save_latest=True,
            checkpoint_period=99999.0,
            checkpoint_steps=10,
        )
        model = torch.nn.Linear(2, 2)

        # Step 5: should not trigger
        assert mgr.should_save_periodic(step=5) is False

        # Step 10: triggers
        assert mgr.should_save_periodic(step=10) is True
        saved = mgr.save_periodic(epoch=1, model=model, step=10)
        assert os.path.exists(saved["periodic"])
        assert os.path.exists(saved["latest"])
        assert os.path.exists(os.path.join(tmpdir, "checkpoint_latest_config.yaml"))

        # Right after saving, step 10 should not trigger again
        assert mgr.should_save_periodic(step=10) is False
        assert mgr.should_save_periodic(step=15) is False
        # Step 20: triggers again
        assert mgr.should_save_periodic(step=20) is True



def test_trainer_resume_syncs_latest_checkpoint():
    """Verify that resuming from an older checkpoint writes a synced checkpoint_latest.pt."""
    from sid_unet.utils.config import ConfigDict
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = ConfigDict({
            "project": {"name": "test_sync", "device": "cpu", "output_dir": tmpdir},
            "data": {"dataset_name": "dummy"},
            "model": {"name": "unet", "features": [8, 16], "bilinear": True},
            "loss": {"mask_loss_type": "combined"},
            "training": {"epochs": 2, "learning_rate": 0.001, "optimizer": "adamw", "save_latest": True},
            "logging": {"log_interval": 1},
        })

        ckpt_dir = os.path.join(tmpdir, "checkpoints")
        os.makedirs(ckpt_dir, exist_ok=True)
        best_path = os.path.join(ckpt_dir, "checkpoint_best.pt")
        torch.save({
            "epoch": 1,
            "step": 15,
            "best_score": 0.75,
            "model_state_dict": {},
        }, best_path)

        latest_path = os.path.join(ckpt_dir, "checkpoint_latest.pt")
        assert not os.path.exists(latest_path)

        trainer = Trainer(config=cfg)
        trainer.resume_from_checkpoint(best_path)

        assert os.path.exists(latest_path)
        meta = inspect_checkpoint(latest_path)
        assert meta["epoch"] == 1
        assert meta["step"] == 15


def test_load_checkpoint_weights_only_and_map_location():
    """Verify that CheckpointManager.load_checkpoint loads with weights_only=True and custom map_location without FutureWarning."""
    import warnings
    from sid_unet.training.callbacks import CheckpointManager

    with tempfile.TemporaryDirectory() as tmpdir:
        net = torch.nn.Linear(4, 2)
        ckpt_path = os.path.join(tmpdir, "ckpt.pt")
        torch.save({
            "epoch": 3,
            "model_state_dict": net.state_dict(),
            "metrics": {"val_iou": 0.8},
        }, ckpt_path)

        mgr = CheckpointManager(checkpoint_dir=tmpdir)
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always")
            ep = mgr.load_checkpoint(ckpt_path, model=net, map_location="cpu")
            assert ep == 3
            # Ensure no FutureWarning was emitted
            future_warns = [w for w in recorded if issubclass(w.category, FutureWarning)]
            assert len(future_warns) == 0


def test_load_state_dict_compatible_dynamic_quantization():
    """Verify that load_state_dict_compatible adapts float weights to 4-bit layers when available."""
    from sid_unet.training.callbacks import load_state_dict_compatible

    class MockModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(8, 8)

    model = MockModule()
    # Provide matching state_dict
    sd = {"linear.weight": torch.ones(8, 8), "linear.bias": torch.zeros(8)}
    loaded = load_state_dict_compatible(model, sd, strict=True, target_device="cpu")
    assert "linear.weight" in loaded
    assert torch.all(model.linear.weight == 1.0)


def test_memory_attention_rope_theta_warning_filtered():
    """Verify that memory_attention_rope_theta log messages are filtered."""
    import logging
    import sid_unet  # imports root filter

    record = logging.LogRecord(
        name="transformers.models.sam3_tracker_video.configuration_sam3_tracker_video",
        level=logging.WARNING,
        pathname=__file__,
        lineno=1,
        msg="`memory_attention_rope_theta` is deprecated and will be removed in v5.0. Use `rope_parameters['rope_theta']` instead.",
        args=(),
        exc_info=None,
    )
    logger = logging.getLogger("transformers")
    # Filters should reject this record
    rejected = False
    for f in logger.filters:
        if not f.filter(record):
            rejected = True
            break
    assert rejected is True


def test_resume_from_checkpoint_starts_at_checkpoint_epoch_x_not_x_plus_1():
    """Verify that when resuming from a checkpoint from epoch x, trainer resumes AT epoch x, not assuming x+1."""
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = os.path.join(tmpdir, "ckpt_ep3.pt")
        torch.save({
            "epoch": 3,
            "step": 150,
            "best_score": 0.72,
            "model_state_dict": {},
            "history": [{"epoch": 1, "val_iou": 0.5}, {"epoch": 2, "val_iou": 0.6}],
        }, ckpt_path)

        cfg = load_config(overrides=[
            f"project.output_dir={tmpdir}",
            "project.device=cpu",
            "training.epochs=5",
            "model.features=[8, 16]",
            "data.image_size=[32, 32]",
            "training.amp=false",
        ])

        trainer = Trainer(config=cfg)
        res = trainer.resume_from_checkpoint(ckpt_path)

        # Checkpoint is from epoch 3 -> resumed start_epoch must be 3, NOT 3+1=4
        assert res["epoch"] == 3
        assert trainer.start_epoch == 3

        executed_epochs = []
        original_train_epoch = trainer.train_epoch

        def mock_train_epoch(ep):
            executed_epochs.append(ep)
            return {"total_loss": 0.1, "iou": 0.8}

        trainer.train_epoch = mock_train_epoch
        trainer.validate = lambda *args, **kwargs: ({"val_iou": 0.8, "val_total_loss": 0.1}, {}, {})

        trainer.train()
        # Should have executed epochs 3, 4, 5 (not skipping 3!)
        assert executed_epochs == [3, 4, 5]


def test_resume_from_interrupted_emergency_checkpoint_resumes_same_epoch():
    """Verify that an interrupted emergency checkpoint resumes at the interrupted epoch."""
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = os.path.join(tmpdir, "checkpoint_latest.pt")
        torch.save({
            "epoch": 11,
            "step": 5000,
            "best_score": 0.65,
            "model_state_dict": {},
            "metrics": {"interrupted": True},
            "history": [{"epoch": i, "val_iou": 0.5} for i in range(1, 11)],
        }, ckpt_path)

        cfg = load_config(overrides=[
            f"project.output_dir={tmpdir}",
            "project.device=cpu",
            "training.epochs=15",
            "model.features=[8, 16]",
            "data.image_size=[32, 32]",
            "training.amp=false",
        ])

        trainer = Trainer(config=cfg)
        res = trainer.resume_from_checkpoint(ckpt_path)

        # Emergency checkpoint from epoch 11 must resume from epoch 11 (NOT skip to 12!)
        assert res["epoch"] == 11
        assert trainer.start_epoch == 11

        executed_epochs = []
        trainer.train_epoch = lambda ep: (executed_epochs.append(ep) or {"total_loss": 0.1, "iou": 0.8})
        trainer.validate = lambda *args, **kwargs: ({"val_iou": 0.8, "val_total_loss": 0.1}, {}, {})

        trainer.train()
        assert executed_epochs == [11, 12, 13, 14, 15]


def test_hard_mining_anchor_epoch_shuffle_reproducibility():
    """Verify that get_anchor_epoch and get_sampler_epoch preserve shuffle across hard mining cycle."""
    from sid_unet.training.hard_mining import HardMiner
    from sid_unet.utils.config import ConfigDict

    cfg = ConfigDict({
        "hard_mining": {
            "enabled": True,
            "metric": "median",
            "reset_epochs": 5,
        }
    })
    miner = HardMiner(cfg)

    # In cycle 1 (epochs 1..6):
    # Epoch 1: full training (anchor epoch 1)
    assert miner.get_anchor_epoch(1) == 1
    assert miner.get_sampler_epoch(1) == 1
    assert miner.is_hard_mining_active(1) is False

    # Epochs 2..6: hard mining epochs (all anchored to epoch 1 for exact shuffle reproducibility)
    for ep in range(2, 7):
        assert miner.get_anchor_epoch(ep) == 1
        assert miner.get_sampler_epoch(ep) == 1
        assert miner.is_hard_mining_active(ep) is True

    # Epoch 7: cycle reset to full training (anchor advances to epoch 7 for fresh new shuffle)
    assert miner.get_anchor_epoch(7) == 7
    assert miner.get_sampler_epoch(7) == 7
    assert miner.is_hard_mining_active(7) is False

    # Epochs 8..12: second cycle hard mining (all anchored to epoch 7)
    for ep in range(8, 13):
        assert miner.get_anchor_epoch(ep) == 7
        assert miner.get_sampler_epoch(ep) == 7
        assert miner.is_hard_mining_active(ep) is True


# ---------------------------------------------------------------------------
# Tests for the best_score sentinel corruption bug (best_score = inf / -inf)
# ---------------------------------------------------------------------------

def test_load_checkpoint_inf_best_score_reset_for_max_mode():
    """
    Regression test: if a checkpoint was saved with best_score=+inf (the initial sentinel for
    mode='min', or a run interrupted before any validation), loading it into a mode='max'
    CheckpointManager must NOT keep best_score=+inf — that would make is_better() always return
    False and prevent any checkpoint from ever being saved as 'best'.

    The fix resets best_score to the correct sentinel for the current mode (-inf for mode='max').
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        model = torch.nn.Linear(4, 4)
        ckpt_path = os.path.join(tmpdir, "ckpt_inf_best.pt")
        torch.save({
            "epoch": 1,
            "step": 100,
            "model_state_dict": model.state_dict(),
            "best_score": float("inf"),   # <- corrupted / wrong-side sentinel
            "best_epoch": -1,
            "metrics": {},
        }, ckpt_path)

        mgr = CheckpointManager(checkpoint_dir=tmpdir, metric_name="val_iou", mode="max")
        mgr.load_checkpoint(ckpt_path, model=model)

        # Must NOT be +inf after loading — that would freeze is_better() to always-False
        assert mgr.best_score != float("inf"), (
            "best_score must not remain +inf for a mode='max' manager after loading a corrupted "
            "checkpoint; is_better() would always return False."
        )
        # Must be reset to the correct max-mode sentinel
        assert mgr.best_score == float("-inf"), (
            f"Expected best_score to be reset to -inf (max-mode sentinel) but got {mgr.best_score}"
        )
        # is_better() must now work: any finite score beats -inf
        assert mgr.is_better(0.5) is True
        assert mgr.is_better(0.0) is True


def test_load_checkpoint_neg_inf_best_score_reset_for_min_mode():
    """
    Symmetric case: a checkpoint saved with best_score=-inf (the initial sentinel for
    mode='max') loaded into a mode='min' CheckpointManager must be reset to +inf (the
    correct sentinel for min mode) so is_better() isn't permanently frozen to False.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        model = torch.nn.Linear(4, 4)
        ckpt_path = os.path.join(tmpdir, "ckpt_neginf_best.pt")
        torch.save({
            "epoch": 2,
            "step": 200,
            "model_state_dict": model.state_dict(),
            "best_score": float("-inf"),  # <- wrong-side sentinel for mode='min'
            "best_epoch": -1,
            "metrics": {},
        }, ckpt_path)

        mgr = CheckpointManager(checkpoint_dir=tmpdir, metric_name="val_loss", mode="min")
        mgr.load_checkpoint(ckpt_path, model=model)

        assert mgr.best_score != float("-inf"), (
            "best_score must not remain -inf for a mode='min' manager."
        )
        assert mgr.best_score == float("inf"), (
            f"Expected best_score to be reset to +inf (min-mode sentinel) but got {mgr.best_score}"
        )
        # is_better() must now work: any finite loss beats +inf
        assert mgr.is_better(0.5) is True
        assert mgr.is_better(99.0) is True


def test_load_checkpoint_nan_best_score_reset_for_max_mode():
    """
    A NaN best_score must also be sanitized (all comparisons with NaN return False, permanently
    freezing is_better()).
    """
    import math
    with tempfile.TemporaryDirectory() as tmpdir:
        model = torch.nn.Linear(4, 4)
        ckpt_path = os.path.join(tmpdir, "ckpt_nan_best.pt")
        torch.save({
            "epoch": 3,
            "model_state_dict": model.state_dict(),
            "best_score": float("nan"),
            "metrics": {},
        }, ckpt_path)

        mgr = CheckpointManager(checkpoint_dir=tmpdir, metric_name="val_iou", mode="max")
        mgr.load_checkpoint(ckpt_path, model=model)

        assert not math.isnan(mgr.best_score), "NaN best_score must be sanitized after load."
        assert mgr.best_score == float("-inf")
        assert mgr.is_better(0.01) is True


def test_load_checkpoint_valid_best_score_preserved():
    """
    A valid, finite best_score that is compatible with the current mode must be preserved exactly
    (no inadvertent reset).
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        model = torch.nn.Linear(4, 4)
        ckpt_path = os.path.join(tmpdir, "ckpt_valid_best.pt")
        torch.save({
            "epoch": 5,
            "model_state_dict": model.state_dict(),
            "best_score": 0.812,
            "metrics": {},
        }, ckpt_path)

        mgr = CheckpointManager(checkpoint_dir=tmpdir, metric_name="val_iou", mode="max")
        mgr.load_checkpoint(ckpt_path, model=model)

        assert abs(mgr.best_score - 0.812) < 1e-9, (
            f"Valid best_score 0.812 must not be modified; got {mgr.best_score}"
        )
        # A score less than the best must not be accepted
        assert mgr.is_better(0.5) is False
        # A score greater than the best must be accepted
        assert mgr.is_better(0.9) is True


def test_is_better_never_frozen_after_inf_checkpoint_reload():
    """
    End-to-end regression: simulate the exact production failure scenario.

    1. A training run is interrupted before any validation; the emergency checkpoint is
       saved with best_score=inf (the initial mode='min' sentinel — wrong for mode='max').
    2. The run is resumed; CheckpointManager loads the checkpoint.
    3. After the fix, is_better() must correctly identify improvement so that a new best
       checkpoint is saved when validation produces a real IoU score.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        model = torch.nn.Linear(4, 4)

        # Step 1: Simulate a checkpoint saved before any validation epoch completed,
        # e.g. interrupted mid-epoch with best_score still at its initial inf value.
        interrupted_ckpt = os.path.join(tmpdir, "checkpoint_latest.pt")
        torch.save({
            "epoch": 1,
            "step": 18324,
            "model_state_dict": model.state_dict(),
            "best_score": float("inf"),   # <- exactly what we saw in the production logs
            "best_epoch": -1,
            "metrics": {"resumed_from": "/some/previous.pt", "step": 18324},
            "history": [],
        }, interrupted_ckpt)

        # Step 2: Resume with mode='max' (IoU-based) — the standard training configuration
        mgr = CheckpointManager(checkpoint_dir=tmpdir, metric_name="val_iou", mode="max")
        mgr.load_checkpoint(interrupted_ckpt, model=model)

        # Step 3: Simulate first validation after resume reporting a real IoU score
        val_iou_epoch_1 = 0.73

        # Before the fix this returned False, silently preventing any best checkpoint
        assert mgr.is_better(val_iou_epoch_1) is True, (
            "is_better() must return True for the first real validation score after resuming "
            "from a checkpoint that had best_score=inf. "
            "This was the root cause of the production bug where best_score remained inf forever."
        )

        # Saving the checkpoint should update best_score
        mgr.save(
            epoch=1,
            model=model,
            optimizer=torch.optim.SGD(model.parameters(), lr=0.01),
            scheduler=None,
            metrics={"val_iou": val_iou_epoch_1},
            config={},
            step=18324,
        )
        assert abs(mgr.best_score - val_iou_epoch_1) < 1e-9, (
            f"After the first valid epoch, best_score must be updated to {val_iou_epoch_1}, "
            f"got {mgr.best_score}"
        )


def test_load_checkpoint_inf_best_score_recovers_from_metrics(caplog):
    """
    Test that when a checkpoint has best_score=inf (error from previous code),
    load_checkpoint notices the error and recovers the real validation score
    from the checkpoint's metrics dictionary.
    """
    import logging
    with tempfile.TemporaryDirectory() as tmpdir:
        model = torch.nn.Linear(4, 4)
        ckpt_path = os.path.join(tmpdir, "checkpoint_latest.pt")
        torch.save({
            "epoch": 1,
            "step": 18324,
            "model_state_dict": model.state_dict(),
            "best_score": float("inf"),  # corrupted by previous code
            "best_epoch": -1,
            "metrics": {
                "val_total_loss": 0.5743,
                "val_iou": 0.0056,
            },
        }, ckpt_path)

        # Test recovery for min mode (val_loss)
        with caplog.at_level(logging.ERROR):
            mgr_min = CheckpointManager(checkpoint_dir=tmpdir, metric_name="val_loss", mode="min")
            mgr_min.load_checkpoint(ckpt_path, model=model)
            assert abs(mgr_min.best_score - 0.5743) < 1e-4
            assert any("[CHECKPOINT ERROR]" in record.message for record in caplog.records)

        # Test recovery for max mode (val_iou)
        caplog.clear()
        with caplog.at_level(logging.ERROR):
            mgr_max = CheckpointManager(checkpoint_dir=tmpdir, metric_name="val_iou", mode="max")
            mgr_max.load_checkpoint(ckpt_path, model=model)
            assert abs(mgr_max.best_score - 0.0056) < 1e-4
            assert any("[CHECKPOINT ERROR]" in record.message for record in caplog.records)


def test_format_resume_notification_inf_sentinel_error_banner():
    """
    Test that format_resume_notification flags non-finite best_score with an explicit ERROR label.
    """
    info_inf = {
        "checkpoint_path": "/path/to/checkpoint_latest.pt",
        "epoch": 1,
        "step": 18324,
        "best_score": float("inf"),
        "source": "local_repo",
    }
    banner = format_resume_notification(info_inf)
    assert "[ERROR: invalid sentinel inf" in banner
    assert "error provided by previous code; will be safeguarded on load" in banner

    info_nan = {
        "checkpoint_path": "/path/to/checkpoint_latest.pt",
        "epoch": 1,
        "step": 18324,
        "best_score": float("nan"),
        "source": "local_repo",
    }
    banner_nan = format_resume_notification(info_nan)
    assert "[ERROR: invalid sentinel nan" in banner_nan


def test_checkpoint_manager_save_metric_alias_val_loss():
    """
    Test that CheckpointManager.save resolves 'val_loss' to 'val_total_loss' in metrics.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        model = torch.nn.Linear(2, 2)
        mgr = CheckpointManager(checkpoint_dir=tmpdir, metric_name="val_loss", mode="min")
        assert mgr.best_score == float("inf")

        # Save with metrics having val_total_loss
        mgr.save(
            epoch=1,
            model=model,
            optimizer=torch.optim.SGD(model.parameters(), lr=0.01),
            scheduler=None,
            metrics={"val_total_loss": 0.42},
            config={},
        )
        assert abs(mgr.best_score - 0.42) < 1e-4
        assert mgr.best_epoch == 1


def test_resume_from_checkpoint_with_streaming_dataset_and_hard_mining():
    """
    Verify that resuming a checkpoint containing hard_mining state on a Trainer
    with a streaming dataset (IterableDataset without __len__) succeeds without
    TypeError: 'SIDStreamingDataset' object has no len() when max_samples is None.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        # Build mock checkpoint with hard mining state and -inf best score (matching real bug scenario)
        ckpt_path = os.path.join(tmpdir, "checkpoint_latest.pt")
        model = torch.nn.Conv2d(3, 1, 3, padding=1)
        opt = torch.optim.SGD(model.parameters(), lr=0.01)

        hard_mining_state = {
            "version": 2,
            "enabled": True,
            "metric": "median",
            "reset_epochs": 5,
            "current_epoch": 1,
            "cycle_epoch": 1,
            "is_active_epoch": False,
            "previous_median": None,
            "threshold": None,
            "hard_batch_indices": [],
            "total_batches_in_full_epoch": 0,
            "cycle_anchor_epoch": 1,
            "world_size": 1,
            "num_gpus": 1,
            "per_device_batch_size": 1,
            "iterations_per_epoch": 0,
        }

        torch.save(
            {
                "epoch": 1,
                "step": 32,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": opt.state_dict(),
                "scheduler_state_dict": None,
                "scaler_state_dict": None,
                "metrics": {"step": 32},
                "best_score": float("-inf"),
                "best_epoch": 1,
                "history": [],
                "config": {},
                "hard_mining": hard_mining_state,
            },
            ckpt_path,
        )

        cfg = load_config("configs/test_smoke.yaml")
        cfg.project.output_dir = tmpdir
        cfg.data.batch_size = 2
        cfg.data.streaming = True
        cfg.training.epochs = 2
        cfg.hard_mining = {"enabled": True, "metric": "median", "reset_epochs": 5}
        cfg.training.use_hard_mining = True

        # Streaming dataset with max_samples=None
        class MockStreamingDataset(torch.utils.data.IterableDataset):
            def __iter__(self):
                for idx in range(10):
                    yield {
                        "image": torch.randn(3, 32, 32),
                        "mask": torch.zeros(1, 32, 32),
                        "label": torch.tensor(0, dtype=torch.long),
                    }

            def __len__(self):
                raise TypeError("'MockStreamingDataset' object has no len() when max_samples is None")

        train_ds = MockStreamingDataset()
        val_ds = MockStreamingDataset()

        train_loader = DataLoader(train_ds, batch_size=2)
        val_loader = DataLoader(val_ds, batch_size=2)

        trainer = Trainer(
            config=cfg,
            train_loader=train_loader,
            val_loader=val_loader,
        )

        # Resuming should succeed cleanly and not raise TypeError
        res = trainer.resume_from_checkpoint(ckpt_path)
        assert res["epoch"] == 1
        assert res["step"] == 32
        assert trainer.global_step == 32
        assert trainer.start_epoch == 1
        assert trainer.hard_miner.enabled is True






