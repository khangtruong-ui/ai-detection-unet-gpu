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
