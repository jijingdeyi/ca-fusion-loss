"""MSRS extra traditional metrics: EN, SD, AG, CC (no SF)."""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from config import DATA_ROOT
from dataset import Hinet_Dataset, val_transform
from metric import AG_function, CC_function, EN_function, SD_function
from rgb2ycbcr import RGB2YCrCb
from test_robust import (
    _align_ir_vis_spatial,
    _ensure_vis_rgb,
    fuse_batch,
    load_model,
)


def _to_u8(gray: torch.Tensor) -> np.ndarray:
    return (gray.detach().cpu().clamp(0, 1).numpy() * 255.0).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--gpu", default="0")
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.checkpoint, device, backbone="auto")
    data_path = str(DATA_ROOT / "MSRS" / "test")
    loader = DataLoader(
        Hinet_Dataset(transforms_=val_transform, data_path=data_path),
        batch_size=1, shuffle=False, num_workers=4, drop_last=False,
    )
    totals = {k: 0.0 for k in ("en", "sd", "ag", "cc")}
    n = 0
    t0 = time.time()
    for image_ir, image_vis in loader:
        fused_rgb = fuse_batch(model, image_ir, image_vis, device)
        image_vis = _ensure_vis_rgb(image_vis.to(device))
        image_ir, image_vis = _align_ir_vis_spatial(image_ir.to(device), image_vis)
        vis_y = RGB2YCrCb(image_vis)[:, 0:1]
        fused_y = RGB2YCrCb(fused_rgb)[:, 0:1]
        ir_np = _to_u8(image_ir[0, 0])
        vis_np = _to_u8(vis_y[0, 0])
        fused_np = _to_u8(fused_y[0, 0])
        totals["en"] += EN_function(fused_np)
        totals["sd"] += SD_function(fused_np)
        totals["ag"] += AG_function(fused_np)
        totals["cc"] += CC_function(ir_np, vis_np, fused_np)
        n += 1
        if n % 50 == 0 or n == len(loader):
            print(f"[{n}/{len(loader)}]", flush=True)
    means = {k: v / max(n, 1) for k, v in totals.items()}
    means["n"] = n
    means["seconds"] = time.time() - t0
    outdir = os.path.join("results", args.run_name)
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "extra_metrics.json")
    with open(path, "w") as f:
        json.dump({"checkpoint": args.checkpoint, "metrics": means}, f, indent=2)
    print(
        f"{args.run_name}: EN={means['en']:.3f}  SD={means['sd']:.3f}  "
        f"AG={means['ag']:.3f}  CC={means['cc']:.3f}  ({means['seconds']:.1f}s)",
        flush=True,
    )
    print("wrote", path, flush=True)


if __name__ == "__main__":
    main()
