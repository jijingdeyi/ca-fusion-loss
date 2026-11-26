"""Signed region scores and gradient correlations on both sources.

Halo mask: mean(V-F), corr(|grad F|, |grad V|), corr(|grad F|, |grad I|).
Washout mask: mean(I-F), corr(|grad F|, |grad V|), corr(|grad F|, |grad I|).
Per-image masked means, then the unweighted mean over images. Same masks as training.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from config import EVAL_DATASETS, ROOT
from dataset import Hinet_Dataset, val_transform
from eval_regional_metrics import CKPTS, masked_corr, masked_mean, sobel_mag
from loss_v3 import fusion_loss_mef
from rgb2ycbcr import RGB2YCrCb
from test_robust import _align_ir_vis_spatial, _ensure_vis_rgb, fuse_batch, load_model

KEYS = (
    "halo_v_minus_f",
    "wash_i_minus_f",
    "grad_fv_halo",
    "grad_fi_halo",
    "grad_fv_wash",
    "grad_fi_wash",
)


def eval_pair(ir, vis_y, fused, loss_mod):
    m_h = loss_mod.get_M_halo_mask_union(ir, vis_y)
    m_w = loss_mod.get_M_bloom_mask_union(ir, vis_y)
    g_f = sobel_mag(fused)
    g_v = sobel_mag(vis_y)
    g_i = sobel_mag(ir)
    return {
        "halo_v_minus_f": masked_mean(vis_y - fused, m_h),
        "wash_i_minus_f": masked_mean(ir - fused, m_w),
        "grad_fv_halo": masked_corr(g_f, g_v, m_h),
        "grad_fi_halo": masked_corr(g_f, g_i, m_h),
        "grad_fv_wash": masked_corr(g_f, g_v, m_w),
        "grad_fi_wash": masked_corr(g_f, g_i, m_w),
    }


def run_checkpoint(ckpt: Path, datasets, device):
    model = load_model(str(ckpt), device, backbone="auto")
    loss_mod = fusion_loss_mef(q_bright=0.90, delta=0.0).to(device)
    loss_mod.eval()
    data_map = {n: str(p) for n, p in EVAL_DATASETS}
    out = {}
    for name in datasets:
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
            if n % 100 == 0:
                print(f"  [{name}] {n}/{len(loader)}", flush=True)
        means = {k: sums[k] / max(counts[k], 1) for k in KEYS}
        means["n"] = n
        out[name] = means
        print(
            f"{name}: n={n} "
            f"halo(V-F)={means['halo_v_minus_f']:.4f} "
            f"wash(I-F)={means['wash_i_minus_f']:.4f} "
            f"gFI_h={means['grad_fi_halo']:.3f} gFV_h={means['grad_fv_halo']:.3f} "
            f"gFV_w={means['grad_fv_wash']:.3f} gFI_w={means['grad_fi_wash']:.3f}",
            flush=True,
        )
    del model
    torch.cuda.empty_cache()
    return out


def main():
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    datasets = ["MSRS", "LLVIP", "RoadScene", "FMB", "M3FD", "OpIVF"]
    summary = {"q_bright": 0.90, "delta": 0.0, "points": {}}
    out_dir = ROOT / "results" / "regional_metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    for pt, ckpt in CKPTS.items():
        print(f"==== {pt} {ckpt} ====", flush=True)
        blob = {"checkpoint": str(ckpt), "datasets": run_checkpoint(ckpt, datasets, device)}
        summary["points"][pt] = blob
        path = out_dir / f"ufuser_{pt}_signed.json"
        path.write_text(json.dumps({"point": pt, **blob}, indent=2))
        print("Wrote", path, flush=True)
    all_path = out_dir / "ufuser_four_points_signed.json"
    all_path.write_text(json.dumps(summary, indent=2))
    print("Wrote", all_path, flush=True)


if __name__ == "__main__":
    main()
