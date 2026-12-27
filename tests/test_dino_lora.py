"""dino_lora specialist: LoRA starts as identity, only LoRA + decoder train, checkpoints reload."""
import pytest
import torch

timm = pytest.importorskip("timm")

from sid_unet.models.dino_lora import DinoLoRALocalizer
from sid_unet.models.unet import UNet, build_model

# tiny RoPE ViT with the same qkv attention layout as DINOv3; random weights are fine for tests
TINY = "vit_small_patch16_dinov3.lvd1689m"
CFG = {
    "model": {
        "name": "dino_lora", "backbone_name": TINY, "lora_r": 4, "decoder_dim": 64,
        "pretrained": False, "allow_random_init": True,
    }
}


def _model(**kwargs):
    return DinoLoRALocalizer(TINY, pretrained=False, allow_random_init=True, decoder_dim=64, **kwargs)


def test_random_init_refused_by_default():
    with pytest.raises(ValueError):
        DinoLoRALocalizer(TINY, pretrained=False)


def test_lora_is_identity_at_start_and_receives_gradient():
    torch.manual_seed(0)
    model = _model(lora_r=4).eval()
    qkv = model.backbone.blocks[0].attn.qkv
    assert torch.equal(qkv.weight, qkv.parametrizations.weight.original)

    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert not any(n.startswith("backbone.") and not n.endswith(("lora_A", "lora_B")) for n in trainable)

    out = model(torch.randn(2, 3, 64, 64))
    assert out.shape == (2, 1, 64, 64)
    out.mean().backward()
    grads = [p.grad for n, p in model.named_parameters() if n.endswith("lora_B")]
    assert grads and all(g is not None and g.abs().sum() > 0 for g in grads[:-1])


def test_noise_branch_and_input_resize():
    model = _model(lora_r=0, noise_branch=True, input_size=96).eval()
    assert model(torch.randn(1, 3, 64, 48)).shape == (1, 1, 64, 48)


def test_build_and_checkpoint_roundtrip(tmp_path):
    torch.manual_seed(0)
    model = build_model(CFG).eval()
    assert isinstance(model, DinoLoRALocalizer)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n.endswith("lora_B"):
                p.add_(0.01)
    x = torch.randn(1, 3, 64, 64)
    want = model(x)
    path = tmp_path / "checkpoint_best.pt"
    torch.save({"model_state_dict": model.state_dict(), "config": CFG}, path)
    got = UNet.from_checkpoint(str(path), strict=True).eval()(x)
    assert torch.allclose(want, got, atol=1e-5)


def test_depth_truncation_keeps_the_teacher_blocks():
    torch.manual_seed(0)
    full = _model(lora_r=4)
    cut = _model(lora_r=4, depth=6).eval()
    assert len(cut.backbone.blocks) == 6 and cut.layer_indices == [0, 2, 3, 5]
    assert sum(p.numel() for p in cut.parameters()) < sum(p.numel() for p in full.parameters())
    missing, _ = cut.load_state_dict(full.state_dict(), strict=False)
    assert not missing  # a truncated model is warm-started entirely from the full one
    assert cut(torch.randn(1, 3, 64, 64)).shape == (1, 1, 64, 64)
    with pytest.raises(ValueError):
        _model(depth=99)


def test_train_backbone_unfreezes_it():
    model = _model(lora_r=0, train_backbone=True)
    assert all(p.requires_grad for p in model.backbone.parameters())


def test_convnet_backbone_builds_from_config_and_backpropagates():
    cfg = {"model": {**CFG["model"], "backbone_name": "convnext_atto", "train_backbone": True}}
    model = build_model(cfg)
    assert not model.is_vit
    out = model(torch.randn(2, 3, 128, 96))
    assert out.shape == (2, 1, 128, 96)
    out.mean().backward()
    assert model.backbone.stem[0].weight.grad.abs().sum() > 0


def test_dropped_blocks_and_narrow_mlp_rebuild_from_the_checkpoint(tmp_path):
    torch.manual_seed(0)
    cfg = {"model": {**CFG["model"], "drop_blocks": [2, 7], "mlp_hidden": 100, "layer_indices": [2, 4, 7, 9]}}
    model = build_model(cfg).eval()
    assert len(model.backbone.blocks) == 10
    assert model.backbone.blocks[0].mlp.fc1.out_features == 100
    x = torch.randn(1, 3, 64, 64)
    want = model(x)
    path = tmp_path / "checkpoint_best.pt"
    torch.save({"model_state_dict": model.state_dict(), "config": cfg}, path)
    torch.testing.assert_close(UNet.from_checkpoint(str(path), device="cpu")(x), want)
    with pytest.raises(ValueError):
        _model(drop_blocks=[99])


def test_merged_checkpoint_predicts_the_same(tmp_path):
    import os
    import sys

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
    from compress_quant import merge_lora, round_weights

    torch.manual_seed(0)
    model = build_model(CFG).eval()
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n.endswith("lora_B"):
                p.add_(0.01)
    x = torch.randn(1, 3, 64, 64)
    want = model(x)
    assert merge_lora(model) == len(model.backbone.blocks)
    plain = build_model({"model": {**CFG["model"], "lora_r": 0}}).eval()
    plain.load_state_dict(model.state_dict())
    torch.testing.assert_close(plain(x), want)
    state = model.state_dict()
    error = lambda bits: sum(float((round_weights(state, bits)[k] - v).abs().sum()) for k, v in state.items())
    assert error(8) < error(4)
    from compress_quant import pack, unpack

    restored = unpack(pack(state))
    assert all(torch.allclose(restored[k].float(), v.float(), atol=v.abs().max().item() / 100 + 1e-6)
               for k, v in state.items())
