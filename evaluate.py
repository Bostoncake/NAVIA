"""Evaluate one NAVIA preset on one domain, starting from pretrained weights."""
import argparse
import csv
import random
from pathlib import Path

import numpy as np
import timm
import torch
from torch import nn

from navia.data import loader
from navia.mask import imagenet_r_mask
from navia.siglip import NaviaSigLIP
from navia.vit import NaviaViT


MODELS = {"base": "vit_base_patch16_224.augreg2_in21k_ft_in1k",
          "large": "vit_large_patch16_224.augreg_in21k_ft_in1k",
          "siglip": "vit_so400m_patch14_siglip_378.webli_ft_in1k"}


def seed_rng(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def configure(args):
    siglip = args.backbone == "siglip"
    if siglip:
        if args.r != 8 or args.domain not in {"original", "rendition", "sketch", "v2"}:
            raise ValueError("SigLIP supports r=8 on original, rendition, sketch and v2.")
        if args.lr_delta is None:
            raise ValueError("Select a recorded SigLIP candidate with --lr-delta 0.01 or 0.05.")
        bias_lr = args.lr_delta
        batch_size = 16
    else:
        path = Path(__file__).parent / "configs" / "vit.csv"
        with path.open() as f:
            preset = next((p for p in csv.DictReader(f) if p["backbone"] == args.backbone
                           and int(p["r"]) == args.r and p["domain"] == args.domain), None)
        if preset is None:
            raise ValueError("Unknown backbone/domain/r combination. See configs/vit.csv.")
        layers = list(map(int, preset["bias_layers"].split(",")))
        cls_lr = float(preset["lr_cls"])
        bias_lr = float(preset["lr_bias"])
        batch_size = 64 if args.backbone == "base" else 32
    vit = timm.create_model(MODELS[args.backbone], pretrained=args.checkpoint is None)
    if args.checkpoint:
        vit.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    model = (NaviaSigLIP(vit, num_bgt_layers=6, beta=1., tome_r=args.r) if siglip
             else NaviaViT(vit, args.r, layers)).to(args.device)
    model.requires_grad_(False)
    norms = [p for layer in model.modules() if isinstance(layer, nn.LayerNorm)
             for p in layer.parameters()]
    biases = [p for name, p in model.named_parameters()
              if name.endswith(("cls_ssf_bias", "navia_delta_l"))]
    groups = [{"params": norms, "lr": 0.005}, {"params": biases, "lr": bias_lr}]
    if not siglip:
        groups.append({"params": [vit.cls_token], "lr": cls_lr})
    for group in groups:
        for param in group["params"]:
            param.requires_grad_(True)
    return model, torch.optim.SGD(groups, momentum=0.9), batch_size


def evaluate(args):
    seed_rng(args.seed)
    model, optimizer, batch = configure(args)
    siglip = args.backbone == "siglip"
    features = model.layers_map_features if siglip else model.features
    clean = loader(args.clean, "original", args.backbone, batch, args.workers)
    model.eval()
    with torch.no_grad():
        reference = []
        for images, _ in clean:
            reference.append(features(images.to(args.device)))
            if siglip:
                break
        ref_std, ref_mean = torch.std_mean(torch.cat(reference), dim=0)
        del reference
    model.train(siglip)  # The archived ViT runner keeps eval mode after calibration.
    seed_rng(args.seed)
    target = loader(args.target, args.domain, args.backbone, batch, args.workers)
    correct = total = 0
    for images, labels in target:
        images = images.to(args.device)
        feats = features(images)
        logits = model(images) if siglip else model.vit.head(feats[:, -model.vit.embed_dim:])
        if args.domain == "rendition":
            logits = logits[:, imagenet_r_mask]
        correct += (logits.detach().argmax(1).cpu() == labels).sum().item()
        total += len(labels)
        # A singleton final batch contributes a prediction but has no sample variance.
        if len(labels) > 1:
            std, mean = torch.std_mean(feats, dim=0)
            discrepancy = (std - ref_std).square().mean() + (mean - ref_mean).square().mean()
            entropy = -(logits.softmax(1) * logits.log_softmax(1)).sum(1).mean()
            (entropy + 30 * discrepancy).backward()
            optimizer.step()
            optimizer.zero_grad()
    print(f"{args.backbone} {args.domain} r={args.r} top-1={100 * correct / total:.3f}% (n={total})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", choices=MODELS, required=True)
    parser.add_argument("--domain", required=True)
    parser.add_argument("--r", type=int, required=True)
    parser.add_argument("--clean", required=True, help="ImageNet-1K validation class folders")
    parser.add_argument("--target", required=True, help="Class folders for this domain and severity")
    parser.add_argument("--checkpoint", help="Local timm state_dict for the chosen backbone")
    parser.add_argument("--lr-delta", type=float, choices=[0.01, 0.05], help="SigLIP bias learning rate")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2020)
    parser.add_argument("--device", default="cuda")
    evaluate(parser.parse_args())
