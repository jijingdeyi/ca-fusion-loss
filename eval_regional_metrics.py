"""Region-level metrics inside training-style halo/washout candidate masks."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from config import EVAL_DATASETS, ROOT
from dataset import Hinet_Dataset, val_transform
from loss_v3 import fusion_loss_mef
from rgb2ycbcr import RGB2YCrCb
from test_robust import (
    _align_ir_vis_spatial,
    _ensure_vis_rgb,
    fuse_batch,
    load_model,
)

CKPTS = {
    "old_base": ROOT / "model" / "20260930-155134-abl-h0-w0-0.729375-best.pth",
    "old_ours": ROOT / "model" / "20260925-155026-grid-h1-w0p5-0.730767-best.pth",
    "new_base": ROOT / "model" / "20261121-143323-bb-ufuser-base-loss-last.pth",
    "new_ours": ROOT / "model" / "20261121-143323-bb-ufuser-pull1-last.pth",
}


def sobel_mag(x: torch.Tensor) -> torch.Tensor:
    """x: (1,1,H,W) in [0,1] -> gradient magnitude."""
    kx = torch.tensor(
        [[[[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]]], dtype=x.dtype, device=x.device
    )
    ky = torch.tensor(
        [[[[1, 2, 1], [0, 0, 0], [-1, -2, -1]]]], dtype=x.dtype, device=x.device
    )
    gx = F.conv2d(x, kx, padding=1)
    gy = F.conv2d(x, ky, padding=1)
    return torch.abs(gx) + torch.abs(gy)


def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> float:
    denom = mask.sum().clamp(min=1.0)
    return float((x * mask).sum() / denom)


def masked_corr(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor) -> float:
    m = mask > 0.5
    if int(m.sum()) < 16:
        return float("nan")
    av = a[m].float()
    bv = b[m].float()
    av = av - av.mean()
    bv = bv - bv.mean()
    denom = (av.norm() * bv.norm()).clamp(min=1e-8)
    return float((av * bv).sum() / denom)


def eval_pair(ir, vis_y, fused, loss_mod):
    """All (1,1,H,W) in [0,1]."""
    m_h = loss_mod.get_M_halo_mask_union(ir, vis_y)
    m_w = loss_mod.get_M_bloom_mask_union(ir, vis_y)
    exc_halo = masked_mean(torch.relu(fused - vis_y), m_h)
    pull_ir = masked_mean((fused - ir).abs(), m_h)
    exc_wash = masked_mean(torch.relu(fused - vis_y), m_w)
    g_f = sobel_mag(fused)
    g_v = sobel_mag(vis_y)
    grad_sim = masked_corr(g_f, g_v, m_w)
    return {
        "exc_halo": exc_halo,
        "pull_ir": pull_ir,
        "exc_wash": exc_wash,
        "grad_sim": grad_sim,
        "halo_pix": float(m_h.sum()),
        "wash_pix": float(m_w.sum()),
    }


def run_checkpoint(ckpt: Path, datasets, device, gpu: str):
    model = load_model(str(ckpt), device, backbone="auto")
    loss_mod = fusion_loss_mef(q_bright=0.90, delta=0.0).to(device)
    loss_mod.eval()
    out = {}
    data_map = {n: str(p) for n, p in EVAL_DATASETS}
    for name in datasets:
        path = data_map[name]
        loader = DataLoader(
            Hinet_Dataset(transforms_=val_transform, data_path=path),
            batch_size=1,
            shuffle=False,
            num_workers=2,
            drop_last=False,
        )
        sums = {k: 0.0 for k in ("exc_halo", "pull_ir", "exc_wash", "grad_sim")}
        counts = {k: 0 for k in sums}
        n = 0
        for image_ir, image_vis in loader:
            fused_rgb = fuse_batch(model, image_ir, image_vis, device, ufuser_call="named")
            image_vis = _ensure_vis_rgb(image_vis.to(device))
            image_ir = image_ir.to(device)
            image_ir, image_vis = _align_ir_vis_spatial(image_ir, image_vis)
            vis_y = RGB2YCrCb(image_vis)[:, 0:1]
            fused_y = RGB2YCrCb(fused_rgb)[:, 0:1].clamp(0, 1)
            stats = eval_pair(image_ir[:, :1], vis_y, fused_y, loss_mod)
            for k in sums:
                v = stats[k]
                if v == v:  # not nan
                    sums[k] += v
                    counts[k] += 1
            n += 1
            if n % 50 == 0:
                print(f"  [{name}] {n}/{len(loader)}")
        means = {k: (sums[k] / max(counts[k], 1)) for k in sums}
        means["n"] = n
        out[name] = means
        print(
            f"{name}: ExcHalo={means['exc_halo']:.4f} PullIR={means['pull_ir']:.4f} "
            f"ExcWash={means['exc_wash']:.4f} GradSim={means['grad_sim']:.4f} (n={n})"
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--points", nargs="*", default=list(CKPTS.keys()))
    ap.add_argument(
        "--datasets",
        nargs="*",
        default=["MSRS", "LLVIP", "RoadScene", "FMB", "M3FD", "OpIVF"],
    )
    args = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    summary = {"q_bright": 0.90, "delta": 0.0, "points": {}}
    for pt in args.points:
        ckpt = CKPTS[pt]
        print(f"==== {pt}  {ckpt} ====")
        summary["points"][pt] = {
            "checkpoint": str(ckpt),
            "datasets": run_checkpoint(ckpt, args.datasets, device, args.gpu),
        }

    out_dir = ROOT / "results" / "regional_metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    for pt, blob in summary["points"].items():
        one = {"q_bright": 0.90, "delta": 0.0, "point": pt, **blob}
        path = out_dir / f"ufuser_{pt}.json"
        with open(path, "w") as f:
            json.dump(one, f, indent=2)
        print("Wrote", path)

    # merge all available point files
    merged = {"q_bright": 0.90, "delta": 0.0, "points": {}}
    for pt in CKPTS:
        path = out_dir / f"ufuser_{pt}.json"
        if path.is_file():
            blob = json.loads(path.read_text())
            merged["points"][pt] = {
                "checkpoint": blob.get("checkpoint"),
                "datasets": blob.get("datasets", {}),
            }
    out_json = out_dir / "ufuser_four_points.json"
    with open(out_json, "w") as f:
        json.dump(merged, f, indent=2)
    print("Wrote", out_json)

    print("\n{:<10} {:<10} {:>8} {:>8} {:>8} {:>8}".format(
        "point", "dataset", "ExcHalo", "PullIR", "ExcWash", "GradSim"
    ))
    for pt, blob in merged["points"].items():
        for ds, m in blob["datasets"].items():
            print(
                f"{pt:<10} {ds:<10} {m['exc_halo']:8.4f} {m['pull_ir']:8.4f} "
                f"{m['exc_wash']:8.4f} {m['grad_sim']:8.4f}"
            )


if __name__ == "__main__":
    main()
