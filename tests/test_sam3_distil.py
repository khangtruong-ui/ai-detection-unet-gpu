"""
Tests for SAM3-Distil (EfficientSAM3) + LoRA integration.
Verifies model instantiation, PEFT parameter efficiency, forward/backward passes,
predict_mask thresholding, build_model dispatch, and checkpoint restoration.
"""

import os
import tempfile
import pytest
import torch
import torch.nn as nn

pytest.importorskip("sam3", reason="SAM3-Distil requires sam3-distil")
pytest.importorskip("peft", reason="SAM3-Distil requires peft")

from sid_unet.models.sam3_distil import SAM3DistilLoRA, SAM3Distil
from sid_unet.models.unet import build_model, UNet
from sid_unet.utils.config import ConfigDict


@pytest.fixture(scope="module")
def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def test_sam3_distil_init_and_forward_shapes(device):
    """Verify SAM3DistilLoRA forward produces expected mask and aux class shapes."""
    model = SAM3DistilLoRA(
        checkpoint_path=None,
        backbone_type="tinyvit",
        model_name="11m",
        text_encoder_type="MobileCLIP-S0",
        text_encoder_context_length=16,
        lora_r=8,
        lora_alpha=16,
        aux_classifier=True,
        num_classes=3,
        device=device,
    )

    x = torch.randn(2, 3, 256, 256, device=device)
    outputs = model(x)
    assert isinstance(outputs, tuple), "Expected tuple (mask_logits, class_logits)"
    mask_logits, cls_logits = outputs

    assert mask_logits.shape == (2, 1, 256, 256)
    assert cls_logits.shape == (2, 3)


def test_sam3_distil_without_aux_classifier(device):
    """Verify that disabling aux_classifier returns a single mask tensor."""
    model = SAM3DistilLoRA(
        checkpoint_path=None,
        backbone_type="tinyvit",
        model_name="11m",
        text_encoder_type="MobileCLIP-S0",
        text_encoder_context_length=16,
        lora_r=8,
        lora_alpha=16,
        aux_classifier=False,
        device=device,
    )

    x = torch.randn(1, 3, 256, 256, device=device)
    outputs = model(x)
    assert isinstance(outputs, torch.Tensor), "Expected single tensor when aux_classifier=False"
    assert outputs.shape == (1, 1, 256, 256)


def test_sam3_distil_predict_mask(device):
    """Verify predict_mask produces binary masks with correct shape and range."""
    model = SAM3DistilLoRA(
        checkpoint_path=None,
        backbone_type="tinyvit",
        model_name="11m",
        text_encoder_type="MobileCLIP-S0",
        text_encoder_context_length=16,
        lora_r=8,
        lora_alpha=16,
        device=device,
    )

    x = torch.randn(1, 3, 256, 256, device=device)
    pred = model.predict_mask(x, threshold=0.5)
    assert pred.shape == (1, 1, 256, 256)
    unique_vals = set(torch.unique(pred).cpu().tolist())
    assert unique_vals.issubset({0.0, 1.0}), f"Expected binary mask values, got {unique_vals}"


def test_sam3_distil_lora_trainable_parameters(device):
    """Verify that only LoRA and classifier head parameters are trainable."""
    model = SAM3DistilLoRA(
        checkpoint_path=None,
        backbone_type="tinyvit",
        model_name="11m",
        text_encoder_type="MobileCLIP-S0",
        text_encoder_context_length=16,
        lora_r=8,
        lora_alpha=16,
        aux_classifier=True,
        device=device,
    )

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_pct = 100.0 * trainable_params / total_params

    assert trainable_params > 0, "Expected trainable LoRA parameters"
    assert trainable_pct < 3.0, f"Expected < 3% trainable parameters, got {trainable_pct:.2f}%"

    # Base parameters must have requires_grad=False
    for name, param in model.peft_model.named_parameters():
        if "lora_" in name:
            assert param.requires_grad is True, f"LoRA parameter {name} should require grad"
        else:
            assert param.requires_grad is False, f"Base parameter {name} should be frozen"


def test_sam3_distil_backward_gradient_flow(device):
    """Verify that gradients compute and flow exclusively into LoRA adapters."""
    if device == "cpu":
        pytest.skip("Skip CPU backward test to avoid long execution time")

    model = SAM3DistilLoRA(
        checkpoint_path=None,
        backbone_type="tinyvit",
        model_name="11m",
        text_encoder_type="MobileCLIP-S0",
        text_encoder_context_length=16,
        lora_r=8,
        lora_alpha=16,
        aux_classifier=True,
        device=device,
    )

    x = torch.randn(1, 3, 256, 256, device=device)
    mask_logits, cls_logits = model(x)
    loss = mask_logits.sum() + cls_logits.sum()
    loss.backward()

    lora_grads = [p.grad for n, p in model.peft_model.named_parameters() if "lora_" in n and p.grad is not None]
    base_grads = [p.grad for n, p in model.peft_model.named_parameters() if "lora_" not in n and p.grad is not None]

    assert len(lora_grads) > 0, "Expected computed gradients on LoRA parameters"
    assert len(base_grads) == 0, "Base parameters must not have gradients"
    if model.classifier_head is not None:
        assert model.classifier_head.weight.grad is not None


def test_sam3_distil_build_model_and_checkpoint(device):
    """Verify build_model dispatch and UNet.from_checkpoint serialization round-trip."""
    cfg = ConfigDict({
        "project": {"device": device},
        "model": {
            "name": "sam3_distil",
            "backbone": "tinyvit",
            "model_name": "11m",
            "checkpoint_path": None,
            "lora_r": 8,
            "lora_alpha": 16,
            "aux_classifier": True,
        }
    })

    model = build_model(cfg)
    assert isinstance(model, SAM3DistilLoRA)

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = os.path.join(tmpdir, "sam3_distil_test_ckpt.pt")
        torch.save({
            "model_state_dict": model.state_dict(),
            "config": cfg.to_dict(),
            "epoch": 1,
        }, ckpt_path)

        loaded_model, loaded_cfg = UNet.from_checkpoint(
            ckpt_path,
            device=device,
            return_config=True,
        )
        assert isinstance(loaded_model, SAM3DistilLoRA)
        assert loaded_cfg.model.name == "sam3_distil"


def test_sam3_distil_from_pretrained_and_hf_resolution(device):
    """Verify SAM3DistilLoRA.from_pretrained and HF resolution logic."""
    from sid_unet.models.sam3_distil import resolve_sam3_distil_checkpoint
    from unittest.mock import patch
    import sid_unet

    with tempfile.TemporaryDirectory() as tmpdir:
        fake_ckpt = os.path.join(tmpdir, "fake_tinyvit.pt")
        torch.save({"dummy": 1}, fake_ckpt)

        # 1. Local path resolution
        resolved = resolve_sam3_distil_checkpoint(fake_ckpt)
        assert resolved == os.path.abspath(fake_ckpt)

        # 2. HF Hub mock resolution
        with patch("huggingface_hub.hf_hub_download", return_value=fake_ckpt) as mock_hf:
            res_hf = resolve_sam3_distil_checkpoint("Simon7108528/EfficientSAM3:efficientsam3_ft/efficientsam3_tinyvit.pt")
            assert res_hf == fake_ckpt
            # the checkpoint first; after it only the optional forensic-memory sidecars
            fetched = [c.kwargs["filename"] for c in mock_hf.call_args_list]
            assert fetched[0] == "efficientsam3_ft/efficientsam3_tinyvit.pt"
            assert all("forensic_memory" in name for name in fetched[1:])

    # 3. from_pretrained classmethod and sid_unet.from_pretrained
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = ConfigDict({
            "project": {"device": device},
            "model": {
                "name": "sam3_distil",
                "backbone": "tinyvit",
                "model_name": "11m",
                "checkpoint_path": None,
                "lora_r": 8,
                "lora_alpha": 16,
                "aux_classifier": True,
            }
        })
        model = build_model(cfg)
        ckpt_path = os.path.join(tmpdir, "test_ckpt.pt")
        torch.save({
            "model_state_dict": model.state_dict(),
            "config": cfg.to_dict(),
            "epoch": 1,
        }, ckpt_path)

        # Classmethod on UNet
        loaded_unet = UNet.from_pretrained(ckpt_path, device=device)
        assert isinstance(loaded_unet, SAM3DistilLoRA)

        # Top-level sid_unet.from_pretrained
        loaded_top = sid_unet.from_pretrained(ckpt_path, device=device)
        assert isinstance(loaded_top, SAM3DistilLoRA)


def test_sam3_distil_missing_dependency_error():
    """Verify informative ImportError when sam3 dependencies cannot be imported."""
    from unittest.mock import patch

    with patch.dict("sys.modules", {"sam3.model_builder": None}):
        with pytest.raises(ImportError) as excinfo:
            SAM3DistilLoRA(checkpoint_path=None)
        assert "sam3-distil" in str(excinfo.value)
        assert "einops" in str(excinfo.value)
        assert "pycocotools" in str(excinfo.value)


def test_pyproject_sam3_distil_dependencies():
    """Verify that pyproject.toml optional-dependencies include einops and pycocotools."""
    import tomllib

    with open("pyproject.toml", "rb") as f:
        data = tomllib.load(f)

    optional_deps = data.get("project", {}).get("optional-dependencies", {})
    sam3_deps = optional_deps.get("sam3-distil", [])
    all_deps = optional_deps.get("all", [])

    assert any(dep.startswith("einops") for dep in sam3_deps)
    assert any(dep.startswith("pycocotools") for dep in sam3_deps)
    assert any(dep.startswith("einops") for dep in all_deps)
    assert any(dep.startswith("pycocotools") for dep in all_deps)


def test_sam3_distil_activation_checkpointing_preserved(device):
    """
    Verify that SAM3DistilLoRA does not forcefully disable base_model.training during forward.

    Regression test for .logs.txt CUDA launch failure crash:
    Previously, safe_forward_grounding set base_model.training = False whenever find_target was None.
    This disabled activation checkpointing in the SAM3 decoder and segmentation head, ballooning VRAM
    to >11GB and triggering cudaErrorLaunchFailure.
    With the fix, base_model.training is preserved, back_convert and _compute_matching gracefully handle
    None targets, and activation checkpointing remains enabled during training.
    """
    model = SAM3DistilLoRA(
        checkpoint_path=None,
        backbone_type="tinyvit",
        model_name="11m",
        device=device,
    )
    model.train()
    assert model.base_model.training is True, "base_model should be in training mode"
    assert getattr(model.base_model.transformer.decoder, "use_act_checkpoint", False) is True, (
        "Decoder activation checkpointing should be enabled"
    )
    assert getattr(model.base_model, "use_act_checkpoint_seg_head", False) is True, (
        "Segmentation head activation checkpointing should be enabled"
    )

    x = torch.randn(2, 3, 256, 256, device=device)
    out = model(x)
    assert model.base_model.training is True, "base_model must remain in training mode after forward"

    # Verify backward pass computes gradients on LoRA parameters without issue
    loss = out[0].sum() if isinstance(out, tuple) else out.sum()
    loss.backward()

    lora_grads = [p.grad for n, p in model.peft_model.named_parameters() if "lora_" in n and p.grad is not None]
    base_grads = [p.grad for n, p in model.peft_model.named_parameters() if "lora_" not in n and p.grad is not None]
    assert len(lora_grads) > 0, "Expected computed gradients on LoRA parameters"
    assert len(base_grads) == 0, "Base parameters must not have gradients"

    # Verify eval mode properly switches base_model.training to False
    model.eval()
    assert model.base_model.training is False, "base_model must switch to False in eval mode"



