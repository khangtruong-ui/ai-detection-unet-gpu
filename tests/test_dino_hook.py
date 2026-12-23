"""dino_hook: ViT-Hook on a LoRA DINOv3, its boundary loss and the original repository's checkpoint format."""
import importlib.util
import os
import sys

import pytest
import torch
import torch.nn.functional as F

timm = pytest.importorskip("timm")

from sid_unet.losses.auxiliary import build_loss
from sid_unet.models.dino_hook import DinoHookLocalizer, convert_peft_keys
from sid_unet.models.unet import UNet, build_model

# tiny RoPE ViT with the same qkv attention layout as DINOv3 ViT-L; random weights are fine for tests
TINY = "vit_small_patch16_dinov3.lvd1689m"
SMALL = dict(lora_r=4, lora_alpha=8, num_hook=1, conv_inplane=8, heads=6, fpn_dim=32, pos_grid=4,
             hook_checkpoint=False, vit_checkpoint_blocks=())
CFG = {"model": {"name": "dino_hook", "backbone_name": TINY, "pretrained": False, "allow_random_init": True,
                 **{k: (list(v) if isinstance(v, tuple) else v) for k, v in SMALL.items()}}}


def _model(**kwargs):
    return DinoHookLocalizer(TINY, pretrained=False, allow_random_init=True, **{**SMALL, **kwargs})


def test_random_init_refused_by_default():
    with pytest.raises(ValueError):
        DinoHookLocalizer(TINY, pretrained=False)


def test_only_lora_hook_and_decoder_train_and_all_receive_gradient():
    torch.manual_seed(0)
    model = _model().train()
    assert not model.backbone.training, "the frozen backbone stays in eval mode"
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert all(n.startswith(("hook.", "decoder.")) or n.endswith(("lora_A", "lora_B")) for n in trainable)

    out = model(torch.randn(2, 3, 64, 64))
    assert out.shape == (2, 1, 64, 64)
    out.mean().backward()
    # every trainable tensor is used (LoRA of the last block included): DDP would reject unused ones
    unused = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert unused == []


def test_any_input_size_and_fixed_network_size():
    assert _model().eval()(torch.randn(1, 3, 100, 140)).shape == (1, 1, 100, 140)
    assert _model(input_size=96).eval()(torch.randn(1, 3, 64, 48)).shape == (1, 1, 64, 48)


def test_checkpointing_does_not_change_the_output():
    torch.manual_seed(0)
    plain = _model(drop_path=0.0)
    checkpointed = _model(drop_path=0.0, hook_checkpoint=True, vit_checkpoint_blocks=(1, 3))
    checkpointed.load_state_dict(plain.state_dict())
    x = torch.randn(2, 3, 64, 64)
    a, b = plain.train()(x), checkpointed.train()(x)
    assert torch.allclose(a, b, atol=1e-5)


def test_build_and_checkpoint_roundtrip(tmp_path):
    torch.manual_seed(0)
    model = build_model(CFG).eval()
    assert isinstance(model, DinoHookLocalizer)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if p.requires_grad:
                p.add_(0.01)
    x = torch.randn(1, 3, 64, 64)
    want = model(x)
    path = tmp_path / "checkpoint_best.pt"
    torch.save({"model_state_dict": model.state_dict(), "config": CFG, "epoch": 1}, path)
    loaded = UNet.from_checkpoint(str(path), device="cpu")
    assert torch.allclose(loaded.eval()(x), want, atol=1e-5)


def _as_original_checkpoint(model):
    """The trained tensors under the names the original (PEFT based) training script writes."""
    out = {}
    for key, value in model.state_dict().items():
        if key.startswith(("hook.", "decoder.")):
            out[key] = value
        elif key.endswith(("lora_A", "lora_B")):
            out[key.replace(".parametrizations.weight.0.", ".") + ".default.weight"] = value
    return out


def test_loads_original_repository_checkpoint(tmp_path):
    torch.manual_seed(0)
    source = _model().eval()
    with torch.no_grad():
        for p in (p for p in source.parameters() if p.requires_grad):
            p.add_(0.01 * torch.randn_like(p))
    original = _as_original_checkpoint(source)
    assert "backbone.blocks.0.attn.qkv.lora_A.default.weight" in original
    path = tmp_path / "best_model.ckpt"
    torch.save({"model": original, "epoch": 3}, path)

    target = _model().eval()
    target.backbone.load_state_dict(
        {k: v for k, v in source.backbone.state_dict().items() if "lora_" not in k}, strict=False)
    assert target.load_original_checkpoint(str(path))["epoch"] == 3
    x = torch.randn(1, 3, 64, 64)
    assert torch.allclose(target(x), source(x), atol=1e-6)

    del original["backbone.blocks.0.attn.qkv.lora_B.default.weight"]
    torch.save({"model": original}, path)
    with pytest.raises(ValueError, match="missing trained weights"):
        target.load_original_checkpoint(str(path))


def test_parametrized_lora_equals_peft_lora():
    peft = pytest.importorskip("peft")
    torch.manual_seed(0)
    model = _model().eval()
    wrapped = timm.create_model(TINY, pretrained=False, num_classes=0, dynamic_img_size=True).eval()
    peft.inject_adapter_in_model(
        peft.LoraConfig(r=4, lora_alpha=8, target_modules=["qkv"], bias="none"), wrapped)
    with torch.no_grad():
        for block in model.backbone.blocks:
            torch.nn.init.normal_(block.attn.qkv.parametrizations.weight[0].lora_B, std=0.02)
    peft_state = _as_original_checkpoint(model)
    frozen = {k.replace(".parametrizations.weight.original", ".base_layer.weight"): v
              for k, v in model.backbone.state_dict().items() if "lora_" not in k}
    lora = {k[len("backbone."):]: v for k, v in peft_state.items() if k.startswith("backbone.")}
    result = wrapped.load_state_dict({**frozen, **lora}, strict=False)
    assert not result.unexpected_keys
    assert convert_peft_keys(lora).keys() <= set(model.backbone.state_dict())
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        assert torch.allclose(wrapped.forward_features(x), model.backbone.forward_features(x), atol=1e-5)


def _original_loss(logits, mask, edge_weight=20.0, width=7):
    pad = width // 2
    band = F.max_pool2d(mask, width, 1, pad) + F.max_pool2d(-mask, width, 1, pad)
    bce = F.binary_cross_entropy_with_logits(logits, mask)
    return bce + edge_weight * F.binary_cross_entropy_with_logits(logits, mask, weight=band)


def test_square_boundary_loss_matches_the_original():
    torch.manual_seed(0)
    logits = torch.randn(2, 1, 32, 32)
    mask = torch.zeros(2, 1, 32, 32)
    mask[0, :, 4:20, 6:15] = 1
    want = _original_loss(logits, mask)

    loss_fn = build_loss({"loss": {"mask_loss_type": "bce", "edge_weight": 20.0, "edge_kernel_shape": "square",
                                   "aux_weight": 0.0}, "model": {"aux_classifier": False}})
    got, _ = loss_fn(logits, mask)
    assert torch.allclose(got, want, atol=1e-5)

    spec = importlib.util.spec_from_file_location(
        "train_specialist", os.path.join(os.path.dirname(__file__), "..", "scripts", "train_specialist.py"))
    trainer = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = trainer
    spec.loader.exec_module(trainer)
    got = trainer.loss_fn(logits, mask, pos_weight=1.0, bce_weight=1.0, dice_weight=0.0, edge_weight=20.0)
    assert torch.allclose(got, want, atol=1e-5)


def test_lora_warm_start_reproduces_the_source_backbone():
    from sid_unet.models.dino_lora import DinoLoRALocalizer

    torch.manual_seed(0)
    source = DinoLoRALocalizer(TINY, pretrained=False, allow_random_init=True, decoder_dim=64,
                               lora_r=2, lora_alpha=2).eval()
    with torch.no_grad():
        for n, p in source.named_parameters():
            if n.endswith("lora_B"):
                p.normal_(std=0.02)
    target = _model(lora_r=4, lora_alpha=8).eval()
    target.backbone.load_state_dict(
        {k: v for k, v in source.backbone.state_dict().items() if "lora_" not in k}, strict=False)
    assert target.load_lora(source.state_dict(), scaling=1.0) == len(target.backbone.blocks)
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        assert torch.allclose(target.backbone.forward_features(x), source.backbone.forward_features(x), atol=1e-5)


def test_mask_follows_a_mirror_padded_image():
    import numpy as np
    from PIL import Image

    from sid_unet.dataset.mask_utils import pad_mask_like_image

    rng = np.random.default_rng(0)
    original = rng.integers(0, 255, (41, 30, 3), dtype=np.uint8)
    mask = np.zeros((41, 30), dtype=np.uint8)
    mask[35:, 25:] = 255
    padded = Image.fromarray(np.pad(original, ((0, 7), (0, 2), (0, 0)), mode="symmetric"))
    fixed = np.asarray(pad_mask_like_image(padded, Image.fromarray(mask)))
    assert np.array_equal(fixed, np.pad(mask, ((0, 7), (0, 2)), mode="symmetric"))

    # a mismatch that is not mirror padding (e.g. a resized picture) is left to the loader's resize
    resized = Image.fromarray(rng.integers(0, 255, (48, 32, 3), dtype=np.uint8))
    source = Image.fromarray(mask)
    assert pad_mask_like_image(resized, source) is source


def test_slim_checkpoint_keeps_the_backbone_it_was_built_with(tmp_path):
    torch.manual_seed(0)
    source = build_model(CFG).eval()
    with torch.no_grad():
        for p in (p for p in source.parameters() if p.requires_grad):
            p.add_(0.01)
    slim = source.slim_state_dict()
    assert not any(k.startswith("backbone.") and not k.endswith(("lora_A", "lora_B")) for k in slim)
    path = tmp_path / "checkpoint_best.pt"
    torch.save({"model_state_dict": slim, "config": CFG, "epoch": 1}, path)

    torch.manual_seed(0)  # stands in for the same pretrained backbone
    loaded = UNet.from_checkpoint(str(path), device="cpu").eval()
    loaded.backbone.load_state_dict(source.backbone.state_dict())
    x = torch.randn(1, 3, 64, 64)
    assert torch.allclose(loaded(x), source(x), atol=1e-5)

    del slim["decoder.inner.net.0.weight"]
    with pytest.raises(RuntimeError, match="Missing key"):
        build_model(CFG).load_state_dict(slim)
