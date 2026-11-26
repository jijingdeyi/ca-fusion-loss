"""Local fluctuation amplitude and turn density inside halo and washout masks.

Amp: mean of the 7x7 local standard deviation of fused luminance.
Freq: (row turns + column turns) / mask area.
A turn is a sign change of the first difference where both jumps exceed 2/255.
Differences and local std are computed on the full image, then read on the mask.
Per-image scores, then the unweighted mean over images.
"""
from __future__ import annotations

import json
import sys

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from config import EVAL_DATASETS, ROOT
from dataset import Hinet_Dataset, val_transform
from eval_region_three_bb import CKPTS, DATASETS, ORDER, load_for
from loss_v3 import fusion_loss_mef
from rgb2ycbcr import RGB2YCrCb
from test_robust import _align_ir_vis_spatial, _ensure_vis_rgb, fuse_batch

WIN = 7
EPS = 2.0 / 255.0
KEYS = ("amp_halo", "freq_halo", "amp_wash", "freq_wash")


def local_std(x: torch.Tensor, k: int = WIN) -> torch.Tensor:
    p = k // 2
    xp = F.pad(x, (p, p, p, p), mode="reflect")
    mean = F.avg_pool2d(xp, k, stride=1)
    mean2 = F.avg_pool2d(xp * xp, k, stride=1)
    return (mean2 - mean.square()).clamp(min=0).sqrt()


def turn_count(x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    dh = x[:, :, :, 1:] - x[:, :, :, :-1]
    left, right = dh[:, :, :, :-1], dh[:, :, :, 1:]
    turn_h = (left * right < 0) & (left.abs() > EPS) & (right.abs() > EPS)
    n_row = (turn_h & (mask[:, :, :, 1:-1] > 0.5)).sum()

    dv = x[:, :, 1:, :] - x[:, :, :-1, :]
    left, right = dv[:, :, :-1, :], dv[:, :, 1:, :]
    turn_v = (left * right < 0) & (left.abs() > EPS) & (right.abs() > EPS)
    n_col = (turn_v & (mask[:, :, 1:-1, :] > 0.5)).sum()
    return n_row, n_col


def region_stats(fused: torch.Tensor, mask: torch.Tensor, amp_map: torch.Tensor):
    m = mask > 0.5
    area = int(m.sum())
    if area == 0:
        return float("nan"), float("nan")
    amp = float(amp_map[m].mean())
    n_row, n_col = turn_count(fused, mask)
    freq = float((n_row + n_col).item()) / area
    return amp, freq


def eval_pair(ir, vis_y, fused, loss_mod):
    m_h = loss_mod.get_M_halo_mask_union(ir, vis_y)
    m_w = loss_mod.get_M_bloom_mask_union(ir, vis_y)
    amp_map = local_std(fused)
    amp_h, freq_h = region_stats(fused, m_h, amp_map)
    amp_w, freq_w = region_stats(fused, m_w, amp_map)
    return {
        "amp_halo": amp_h,
        "freq_halo": freq_h,
        "amp_wash": amp_w,
        "freq_wash": freq_w,
    }


def run_checkpoint(ckpt, device, backbone: str):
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
            f"{name}: n={n} amp_h={means['amp_halo']:.4f} freq_h={means['freq_halo']:.4f} "
            f"amp_w={means['amp_wash']:.4f} freq_w={means['freq_wash']:.4f}",
            flush=True,
        )
    del model
    torch.cuda.empty_cache()
    return out


def main():
    bb = sys.argv[1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    summary = {
        "backbone": bb,
        "window": WIN,
        "eps": EPS,
        "points": {},
    }
    out_dir = ROOT / "results" / "regional_metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ORDER:
        ckpt = ROOT / CKPTS[bb][name]
        print(f"==== {bb} {name} {ckpt.name} ====", flush=True)
        summary["points"][name] = {
            "checkpoint": str(ckpt),
            "datasets": run_checkpoint(ckpt, device, bb),
        }
    path = out_dir / f"{bb}_fluctuation.json"
    path.write_text(json.dumps(summary, indent=2))
    print("Wrote", path, flush=True)


if __name__ == "__main__":
    main()
