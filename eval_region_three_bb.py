"""Halo V-F, washout I-F, and corr(|grad F|, max(|grad I|, |grad V|)).

One backbone per process. Masks match training (q=0.90, dominance).
Per-image scores, then the unweighted mean over images.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from config import EVAL_DATASETS, ROOT
from dataset import Hinet_Dataset, val_transform
from eval_regional_metrics import masked_corr, masked_mean, sobel_mag
import torch.nn as nn

from loss_v3 import fusion_loss_mef
from metafusion_net import FusionNet
from reconet import Fuser
from rgb2ycbcr import RGB2YCrCb
from test_robust import _align_ir_vis_spatial, _ensure_vis_rgb, fuse_batch, load_model

CKPTS = {
    "ufuser": {
        "Base_Q": "model/20260930-155134-abl-h0-w0-0.729375-best.pth",
        "Ours_Q": "model/20260925-155026-grid-h1-w0p5-0.730767-best.pth",
        "Base_U": "model/20261121-143323-bb-ufuser-base-loss-last.pth",
        "Ours_U": "model/20261121-143323-bb-ufuser-pull1-last.pth",
    },
    "reconet": {
        "Base_Q": "model/20261119-213521-bb-reconet-base-0.693153-best.pth",
        "Ours_Q": "model/20261120-030438-bb-reconet-ours-0.689508-best.pth",
        "Base_U": "model/20261120-164935-bb-reconet-base-loss-last.pth",
        "Ours_U": "model/20261120-164935-bb-reconet-pull1-last.pth",
    },
    "metafusion": {
        "Base_Q": "model/20261123-145615-bb-metafusion-img-qabf-base-0.713921-best.pth",
        "Ours_Q": "model/20261123-145615-bb-metafusion-img-qabf-ours-0.714469-best.pth",
        "Base_U": "model/20261121-141143-bb-metafusion-img-base-last.pth",
        "Ours_U": "model/20261121-141143-bb-metafusion-img-pull1-last.pth",
    },
}
ORDER = ["Base_Q", "Ours_Q", "Base_U", "Ours_U"]
DATASETS = ["MSRS", "LLVIP", "RoadScene", "FMB", "M3FD", "OpIVF"]
KEYS = ("halo_v_minus_f", "wash_i_minus_f", "gmax_halo", "gmax_wash")


def eval_pair(ir, vis_y, fused, loss_mod):
    m_h = loss_mod.get_M_halo_mask_union(ir, vis_y)
    m_w = loss_mod.get_M_bloom_mask_union(ir, vis_y)
    g_f = sobel_mag(fused)
    g_max = torch.maximum(sobel_mag(ir), sobel_mag(vis_y))
    return {
        "halo_v_minus_f": masked_mean(vis_y - fused, m_h),
        "wash_i_minus_f": masked_mean(ir - fused, m_w),
        "gmax_halo": masked_corr(g_f, g_max, m_h),
        "gmax_wash": masked_corr(g_f, g_max, m_w),
    }


class ReCoNetInfer(nn.Module):
    def __init__(self):
        super().__init__()
        self.fuser = Fuser()

    def forward(self, ir, vi):
        return self.fuser(torch.cat([ir, vi], dim=1))


class MetaFusionImageInfer(nn.Module):
    """Fused-image head: last 1x1 conv has 1 output channel, not two weights."""

    def __init__(self):
        super().__init__()
        self.fusion = FusionNet(block_num=3, feature_out=False)
        self.fusion.block2[10] = nn.Conv2d(64, 1, kernel_size=1, stride=1, padding=0)

    def forward(self, ir, vi):
        x = torch.cat([ir, vi, torch.abs(ir - vi), torch.max(ir, vi)], dim=1)
        _, y = self.fusion(x)
        return y


def load_for(backbone: str, ckpt: Path, device):
    if backbone == "ufuser":
        return load_model(str(ckpt), device, backbone="ufuser")
    state = torch.load(ckpt, map_location=device)
    if backbone == "reconet":
        model = ReCoNetInfer().to(device)
    elif backbone == "metafusion":
        model = MetaFusionImageInfer().to(device)
    else:
        raise ValueError(backbone)
    model.load_state_dict(state, strict=True)
    model.eval()
    print(f"Using backbone: {backbone}", flush=True)
    return model


def run_checkpoint(ckpt: Path, device, backbone: str):
    model = load_for(backbone, ckpt, device)
    loss_mod = fusion_loss_mef(q_bright=0.90, delta=0.0).to(device)
    loss_mod.eval()
    data_map = {n: str(p) for n, p in EVAL_DATASETS}
    out = {}
    for name in DATASETS:
        loader = DataLoader(
            Hinet_Dataset(transforms_=val_transform, data_path=data_map[name]),
            batch_size=1,
            shuffle=False,
            num_workers=2,
            drop_last=False,
        )
        sums = {k: 0.0 for k in KEYS}
        counts = {k: 0 for k in KEYS}
        n = 0
        for image_ir, image_vis in loader:
            fused_rgb = fuse_batch(model, image_ir, image_vis, device, ufuser_call="named")
            image_vis = _ensure_vis_rgb(image_vis.to(device))
            image_ir = image_ir.to(device)
            image_ir, image_vis = _align_ir_vis_spatial(image_ir, image_vis)
            vis_y = RGB2YCrCb(image_vis)[:, 0:1]
            fused_y = RGB2YCrCb(fused_rgb)[:, 0:1].clamp(0, 1)
            stats = eval_pair(image_ir[:, :1], vis_y, fused_y, loss_mod)
            for k in KEYS:
                v = stats[k]
                if v == v:
                    sums[k] += v
                    counts[k] += 1
            n += 1
            if n % 150 == 0:
                print(f"  [{name}] {n}/{len(loader)}", flush=True)
        means = {k: sums[k] / max(counts[k], 1) for k in KEYS}
        means["n"] = n
        out[name] = means
        print(
            f"{name}: n={n} V-F={means['halo_v_minus_f']:.4f} "
            f"I-F={means['wash_i_minus_f']:.4f} "
            f"gmax_h={means['gmax_halo']:.3f} gmax_w={means['gmax_wash']:.3f}",
            flush=True,
        )
    del model
    torch.cuda.empty_cache()
    return out


def main():
    bb = sys.argv[1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    summary = {"backbone": bb, "points": {}}
    out_dir = ROOT / "results" / "regional_metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ORDER:
        ckpt = ROOT / CKPTS[bb][name]
        print(f"==== {bb} {name} {ckpt.name} ====", flush=True)
        summary["points"][name] = {
            "checkpoint": str(ckpt),
            "datasets": run_checkpoint(ckpt, device, bb),
        }
    path = out_dir / f"{bb}_three_metrics.json"
    path.write_text(json.dumps(summary, indent=2))
    print("Wrote", path, flush=True)


if __name__ == "__main__":
    main()
