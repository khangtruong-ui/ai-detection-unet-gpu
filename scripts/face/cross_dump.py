#!/usr/bin/env python
"""Score one group of localizers on one evaluation set and keep per-picture logit histograms (GPU).

    python scripts/face/cross_dump.py --pack /tmp/pack --group ours --seed 42 --set test/ldm --runs DIR --out OUT

Every metric and decision cut is then computed on CPU by ``cross_tables.py``. Histograms use the bins of
``calib_dump.py`` on the 256 x 256 mask grid, so ``calib_analyze.py`` reads the Dolos dumps unchanged.

Groups: ``ours`` (the specialist fine-tunes of PR 55/56, one seed), and the released weights of other work:
``declip`` (ViT-L and ViT-L+RN50, four training generators), ``patches`` (Dolos Patches), ``pscc`` (PSCC-Net),
``trufor``. ``--ext`` holds the clones of their repositories and their weights."""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys
import time
import types

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import probe  # noqa: E402  (puts scripts/ on the path)

GENERATORS = ("ldm", "lama", "pluralistic", "repaint-p2-9k")
DOLOS_SETS = [f"{s}/{g}" for s in ("test", "valid") for g in (*GENERATORS, "real")] + ["valid/pseudo"]
GT = 256
EDGES0, BINS = -16.0, 242  # as calib_dump.py: EDGES = (arange(241) - 160) / 10
CUTS = np.arange(41) / 4.0 - 8.0


def set_rows(pack: str, name: str) -> list:
    folder, split, group = name, None, None
    if "/" in name:  # Dolos cell
        folder, (split, group) = "dolos", name.split("/")
        group = "celebahq/" + ("real" if group == "pseudo" else group)
    with open(os.path.join(pack, folder, "index.jsonl")) as f:
        rows = [json.loads(line) for line in f]
    rows = [r for r in rows if (not split or r["split"] == split) and (not group or r["group"] == group)]
    for r in rows:
        r["image"] = os.path.join(pack, r["image"])
        if r["mask"] not in (None, "full"):
            r["mask"] = os.path.join(pack, r["mask"])
    return sorted(rows, key=lambda r: r["image"])


class Pictures(Dataset):
    """(input tensor, 256 x 256 truth). ``size=None`` keeps the picture size, capped at ``cap`` on the long side.
    ``pseudo`` replaces each authentic picture by a seeded, locally degraded one (as calib_dump.py)."""

    def __init__(self, rows, size, norm, pseudo=False, cap=1536) -> None:
        self.rows, self.size, self.norm, self.pseudo, self.cap = rows, size, norm, pseudo, cap

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        if self.pseudo:
            import adapt

            image = Image.open(self.rows[i]["image"]).convert("RGB")
            image, mask = adapt.pseudo_fake(image, random.Random(911_000 + i))
        else:
            image, mask = probe.open_pair(self.rows[i])
        y = mask.resize((GT, GT), Image.BILINEAR if mask.size != (GT, GT) else Image.NEAREST)
        if self.size:
            image = image.resize((self.size, self.size), Image.BILINEAR)
        elif max(image.size) > self.cap:
            f = self.cap / max(image.size)
            image = image.resize((max(32, round(image.width * f)), max(32, round(image.height * f))), Image.BILINEAR)
        x = torch.from_numpy(np.array(image, np.float32) / 255.0).permute(2, 0, 1)
        mean, std = (torch.tensor(v)[:, None, None] for v in self.norm)
        return (x - mean) / std, torch.from_numpy(np.array(y) >= 128)


NORMS = {"imagenet": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
         "clip": ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
         "half": ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
         "unit": ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))}


def histograms(z: torch.Tensor, y: torch.Tensor):
    """``z`` [b, p] logits, ``y`` [b, p] truth: (pos, neg) counts [b, BINS]."""
    index = torch.ceil((z - EDGES0) * 10.0 - 1e-4).long().clamp(0, BINS - 1)
    index = index + BINS * torch.arange(len(z), device=z.device)[:, None] + BINS * len(z) * y.long()
    count = torch.bincount(index.flatten(), minlength=2 * BINS * len(z)).view(2, len(z), BINS)
    return count[1].int().cpu().numpy(), count[0].int().cpu().numpy()


def to_grid(x: torch.Tensor) -> torch.Tensor:
    """[b, 1, h, w] -> [b, 1, 256, 256]."""
    return x if x.shape[-2:] == (GT, GT) else F.interpolate(x, size=(GT, GT), mode="bilinear", align_corners=False)


def to_logit(prob: torch.Tensor) -> torch.Tensor:
    return torch.logit(prob.float().clamp(0, 1), eps=1e-7)


def mask_iou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    union = (a | b).flatten(2).sum(2)
    return torch.where(union > 0, (a & b).flatten(2).sum(2) / union.clamp(min=1), torch.ones_like(union, dtype=torch.float32))


def boundary_gradient(mask: torch.Tensor, grad: torch.Tensor) -> torch.Tensor:
    m = mask.float()
    edge = m - (-F.max_pool2d(-m, 3, 1, 1))
    return (edge * grad[:, None]).flatten(2).sum(2) / edge.flatten(2).sum(2).clamp(min=1)


# --------------------------------------------------------------------------- model groups
# A group is (size, normalisation, batch, forward) with forward(x, dolos) -> {tag: {"z": [b, 1, 256, 256], ...}}

def ours(args):
    """The specialist, and per training generator: plain (`base`), plain + 0.75 blend, pseudo-fakes alone, PR 55
    (`sbi` = pseudo-fakes + 0.75 blend), erasure (where its weights exist) and the plain + PR 55 ensemble."""
    found = {os.path.basename(os.path.dirname(f)): f
             for d in args.runs for f in sorted(glob.glob(os.path.join(d, "**", "trainable.pt"), recursive=True))}
    names = {n.removeprefix("c_"): n for n in sorted(found, key=lambda n: n.startswith("c_"))}
    model, _ = probe.build(probe.SPECIALIST, lora=True)
    model.cuda().eval()
    model.input_size = 384
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    zero = [p.detach().clone() for _, p in named]
    states = {"zero": zero}
    for src in GENERATORS:
        for kind, tags in (("base", (("base", 1.0), ("blend", 0.75))), ("sbi", (("pseudo", 1.0), ("sbi", 0.75))),
                           ("erase", (("erase", 1.0),))):
            run = f"{src}_{kind}_s{args.seed}"
            if run not in names:
                if kind != "erase":
                    raise SystemExit(f"missing run {run}; found {sorted(found)}")
                print(f"no erasure weights for {run}", flush=True)
                continue
            saved = torch.load(found[names[run]], map_location="cuda", weights_only=True)
            if set(saved) != {n for n, _ in named}:
                raise SystemExit(f"{run} does not match the model")
            for tag, alpha in tags:
                states[f"{src}_{tag}"] = [torch.lerp(a, saved[n].to(a.dtype), alpha) for (n, _), a in zip(named, zero)]
    print("states", list(states), flush=True)
    cuts = torch.tensor(CUTS, dtype=torch.float32, device="cuda")[None, :, None, None]
    dtype = probe.amp_dtype()

    def run(x):
        with torch.autocast("cuda", dtype=dtype):
            z = model(x)
        return to_grid(z.float())

    def forward(x, name):
        dolos, valid = name in DOLOS_SETS, name.startswith("valid/")  # valid only feeds the calibration rules
        if dolos:  # what calib_analyze.py reads besides the histograms (as calib_dump.py)
            gray = F.interpolate(x.float().mean(1, keepdim=True), size=(GT, GT), mode="area")[:, 0]
            grad = torch.zeros_like(gray)
            grad[:, :-1] += (gray[:, 1:] - gray[:, :-1]).abs()
            grad[:, :, :-1] += (gray[:, :, 1:] - gray[:, :, :-1]).abs()
        out, anchor, probs = {}, None, {}
        for tag, state in states.items():
            kind = tag.rsplit("_", 1)[-1]
            if valid and kind not in ("zero", "base", "sbi"):
                continue
            for (_, p), v in zip(named, state):
                p.copy_(v)
            z = run(x)
            out[tag] = {"z": z}
            if kind in ("base", "sbi"):
                probs[tag] = torch.sigmoid(z)
            if dolos and (tag == "zero" or kind in ("base", "sbi")):
                masks = z > cuts
                if tag == "zero":
                    anchor = masks
                else:
                    out[tag]["zero"] = mask_iou(masks, anchor)
                if kind != "sbi":
                    out[tag]["flip"] = mask_iou(masks, run(x.flip(-1)).flip(-1) > cuts)
                    out[tag]["edge"] = boundary_gradient(masks, grad)
        for src in () if valid else GENERATORS:
            out[f"{src}_ens"] = {"z": to_logit(0.5 * (probs[f"{src}_base"] + probs[f"{src}_sbi"]))}
        if args.seed != args.first_seed:
            del out["zero"]  # the same in every seed
        return out

    return 384, NORMS["imagenet"], args.batch, forward


def declip(args):
    import packaging
    import packaging.version

    shim = types.ModuleType("pkg_resources")  # their CLIP copy imports `pkg_resources.packaging`, gone in setuptools 70
    shim.packaging = packaging
    sys.modules["pkg_resources"] = shim
    sys.path.insert(0, os.path.join(args.ext, "DeCLIP"))
    from models.clip import clip
    from models.clip_models import CLIPModelLocalisation

    load_once, cache = clip.load, {}

    def shared_load(name, **kwargs):  # the CLIP backbones are frozen: one copy serves all eight decoders
        if name not in cache:
            cache[name] = load_once(name, **kwargs)
        return cache[name]

    clip.load = shared_load

    models = {}
    for family, arch, folder, stem in (
            ("vit", "ViT-L/14", "backbone_VIT", "ViT_layer20_conv-20"),
            ("fusion", "ViT-L/14,RN50", "backbone_VIT+RN50", "ViT_layer20+RN50_layer3_conv-20")):
        for src in GENERATORS:
            path = os.path.join(args.ext, "declip_weights", folder, f"{stem}_{src}.pth")
            if not os.path.exists(path):
                print(f"no DeCLIP weights {family} {src}", flush=True)
                continue
            saved = torch.load(path, map_location="cpu", weights_only=False)
            model = CLIPModelLocalisation(arch, intermidiate_layer_output="layer20", decoder_type="conv-20")
            missing, unexpected = model.load_state_dict(saved["model"], strict=False)
            lost = [k for k in missing if k.startswith("fc.")]
            if lost or unexpected:
                raise SystemExit(f"{path}: missing decoder keys {lost[:5]}, unexpected {unexpected[:5]}")
            models[f"declip_{family}_{src}"] = model.cuda().eval()
            print(f"loaded {family} {src}: {len(missing)} backbone keys from CLIP", flush=True)

    def forward(x, name):
        out, features = {}, {}  # one backbone pass per family, then each decoder (as their forward, split)
        for tag, model in models.items():
            family = tag.split("_")[1]
            if family not in features:
                f = model.feature_extraction(x)
                features[family] = model._feature_map_transform(f[1:]) if family == "vit" else f
            prob = torch.sigmoid(model.fc(features[family]).float())
            out[tag] = {"z": to_logit(to_grid(prob.view(len(x), 1, GT, GT)))}
        return out

    return 224, NORMS["clip"], args.batch, forward


def patches(args):
    import torchvision.models  # noqa: F401  (its `alexnet` attribute is the builder, not the module)

    for name in ("alexnet", "resnet"):  # removed from torchvision; the Dolos code only imports the name
        module = sys.modules[f"torchvision.models.{name}"]
        if not hasattr(module, "model_urls"):
            module.model_urls = {}
    sys.path.insert(0, os.path.join(args.ext, "dolos"))
    from dolos.methods.patch_forensics.networks.customnet import make_patch_xceptionnet

    models = {}
    for tag, setup in (("patches_full_rp2", "full-supervision/setup-c"),
                       ("patches_weak_rp2", "weak-supervision/setup-b")):
        path = glob.glob(os.path.join(args.ext, "patches_weights", "**", setup, "*.pt"), recursive=True)[0]
        model = make_patch_xceptionnet(layername="block2", frontend=None)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=False))
        models[tag] = model.cuda().eval()

    def forward(x, name):
        return {tag: {"z": to_logit(to_grid(model(x).float().softmax(1)[:, 1:2]))} for tag, model in models.items()}

    return 299, NORMS["half"], args.batch, forward


def pscc(args):
    np.int = int  # removed in numpy 1.24; their code still uses it
    sys.path.insert(0, os.path.join(args.ext, "PSCC-Net"))
    os.chdir(os.path.join(args.ext, "PSCC-Net"))
    from models.NLCDetection import NLCDetection
    from models.seg_hrnet import get_seg_model
    from models.seg_hrnet_config import get_hrnet_cfg
    from utils.config import get_pscc_args

    cfg = get_pscc_args()
    parts = {"HRNet": get_seg_model(get_hrnet_cfg()), "NLCDetection": NLCDetection(cfg)}
    for name, net in parts.items():
        state = torch.load(f"checkpoint/{name}_checkpoint/{name}.pth", map_location="cpu", weights_only=False)
        net.load_state_dict({k.removeprefix("module."): v for k, v in state.items()})
        net.cuda().eval()

    def forward(x, name):
        mask = parts["NLCDetection"](parts["HRNet"](x))[0]  # sigmoid already applied
        mask = F.interpolate(mask, size=x.shape[-2:], mode="bilinear", align_corners=True)
        return {"pscc": {"z": to_logit(to_grid(mask))}}

    return None, NORMS["unit"], 1, forward


def trufor(args):
    from sid_unet.models.trufor import TruFor

    model = TruFor(pretrained=True).cuda().eval()

    def forward(x, name):
        return {"trufor": {"z": to_logit(to_grid(torch.sigmoid(model(x, return_dict=False).float())))}}

    return None, NORMS["unit"], 1, forward


GROUPS = {"ours": ours, "declip": declip, "patches": patches, "pscc": pscc, "trufor": trufor}


@torch.inference_mode()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--group", required=True, choices=list(GROUPS))
    ap.add_argument("--sets", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--ext", default="/tmp/ext")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--first-seed", type=int, default=42)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: pictures per set")
    ap.add_argument("--deadline", type=float, default=0, help="unix time after which no further set is started")
    args = ap.parse_args()
    args.pack, args.out, args.ext = map(os.path.abspath, (args.pack, args.out, args.ext))
    os.makedirs(args.out, exist_ok=True)
    suffix = f"_s{args.seed}" if args.group == "ours" else ""
    todo = [(name, os.path.join(args.out, f"{args.group}{suffix}__{name.replace('/', '-')}.npz")) for name in args.sets]
    todo = [(name, path) for name, path in todo if not os.path.exists(path)]
    if not todo:
        return
    size, norm, batch, forward = GROUPS[args.group](args)
    failed = []
    for name, path in todo:
        if args.deadline and time.time() > args.deadline:
            print(f"deadline: {name} not started", flush=True)
            failed.append(name)
            continue
        try:
            rows = set_rows(args.pack, name)[:args.limit or None]
            if not rows:
                raise ValueError("no rows")
            data = Pictures(rows, size, norm, pseudo=name.endswith("/pseudo"))
            store: dict = {}
            start = time.time()
            for x, y in DataLoader(data, batch_size=batch, num_workers=args.workers, pin_memory=True):
                y = y.cuda().flatten(1)
                for tag, maps in forward(x.cuda(non_blocking=True), name).items():
                    z = maps.pop("z").flatten(1)
                    for key, value in zip(("pos", "neg"), histograms(z, y)):
                        store.setdefault(f"{tag}|{key}", []).append(value)
                    for key, value in maps.items():
                        store.setdefault(f"{tag}|{key}", []).append(value.half().cpu().numpy())
            out = {k: np.concatenate(v) for k, v in store.items()}
            out["fake"] = np.array([r["fake"] for r in rows])
            out["domain"] = np.array([r.get("domain", "") for r in rows])
            np.savez_compressed(path + ".tmp.npz", **out)
            os.replace(path + ".tmp.npz", path)
            minutes = (time.time() - start) / 60
            print(f"DONE {args.group}{suffix} {name} n={len(rows)} {minutes:.1f} min {len(rows) / 60 / minutes:.1f} img/s",
                  flush=True)
        except Exception:  # keep the other sets
            import traceback

            traceback.print_exc()
            failed.append(name)
    if failed:
        raise SystemExit(f"failed sets: {failed}")


if __name__ == "__main__":
    main()
