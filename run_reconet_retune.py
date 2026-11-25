"""Retrain ReCoNet at one (lambda_halo, lambda_bloom), eval MSRS, collage vs base."""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torchvision.transforms.functional import to_tensor

from config import ROOT

PY = sys.executable
BASE_CKPT = str(
    ROOT / "model" / "20261119-213521-bb-reconet-base-0.693153-best.pth"
)
VIS_IDS = ["00111D", "00931N", "00634D", "01008N"]
MSRS_TEST = Path(os.environ.get("IVIF_DATA_ROOT", "/data/ykx")) / "MSRS" / "test"


def find_best_ckpt(tag: str) -> str | None:
    hits = sorted(
        glob.glob(str(ROOT / "model" / f"*-{tag}-*-best.pth")),
        key=os.path.getmtime,
    )
    return hits[-1] if hits else None


def run(cmd: list[str], gpu: str) -> None:
    print(">>", " ".join(cmd), flush=True)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu
    env["PYTHONUNBUFFERED"] = "1"
    subprocess.check_call(cmd, cwd=str(ROOT), env=env)


def make_collages(new_ckpt: str, tag: str, gpu: str) -> None:
    from test_robust import load_model, fuse_batch

    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = load_model(BASE_CKPT, device, backbone="reconet").eval()
    new = load_model(new_ckpt, device, backbone="auto").eval()
    out = ROOT / "results" / "cmp_visual" / tag
    out.mkdir(parents=True, exist_ok=True)

    def fuse(model, ir_t, vi_t):
        rgb = fuse_batch(model, ir_t, vi_t, device)
        x = rgb.detach().cpu().clamp(0, 1)[0].numpy()
        return (np.transpose(x, (1, 2, 0)) * 255.0).round().astype(np.uint8)

    def caption(img, title, max_w=420):
        im = Image.fromarray(img)
        if im.width > max_w:
            nh = int(im.height * max_w / im.width)
            im = im.resize((max_w, nh), Image.BICUBIC)
        arr = np.array(im.convert("RGB"))
        bar = Image.new("RGB", (arr.shape[1], 32), (20, 20, 20))
        dr = ImageDraw.Draw(bar)
        try:
            font = ImageFont.truetype(
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16
            )
        except Exception:
            font = ImageFont.load_default()
        dr.text((6, 6), title, fill=(255, 255, 255), font=font)
        return np.concatenate([np.array(bar), arr], 0)

    for sid in VIS_IDS:
        ir = Image.open(MSRS_TEST / "ir" / f"{sid}.png").convert("L")
        vi = Image.open(MSRS_TEST / "vi" / f"{sid}.png").convert("RGB")
        ir_t = to_tensor(ir).unsqueeze(0)
        vi_t = to_tensor(vi).unsqueeze(0)
        vis_np = np.array(vi)
        ir_np = np.array(ir.convert("RGB"))
        base_np = fuse(base, ir_t, vi_t)
        new_np = fuse(new, ir_t, vi_t)
        row = np.concatenate(
            [
                caption(vis_np, f"{sid} VIS"),
                caption(ir_np, "IR"),
                caption(base_np, "ReCoNet Base"),
                caption(new_np, tag),
            ],
            1,
        )
        Image.fromarray(row).save(out / f"collage_{sid}.png")
        print(f"saved {out / f'collage_{sid}.png'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lambda_halo", type=float, required=True)
    parser.add_argument("--lambda_bloom", type=float, required=True)
    parser.add_argument("--tag", type=str, required=True)
    parser.add_argument("--gpu", type=str, default="0")
    args = parser.parse_args()
    gpu = args.gpu
    tag = args.tag
    h, w = args.lambda_halo, args.lambda_bloom

    ckpt = find_best_ckpt(tag)
    if ckpt:
        print(f"[skip train] {tag} -> {ckpt}", flush=True)
    else:
        run(
            [
                PY, "-u", "train_robust.py",
                "--backbone", "reconet",
                "--gpu", gpu,
                "--lambda_halo", str(h),
                "--lambda_bloom", str(w),
                "--tag", tag,
            ],
            gpu,
        )
        ckpt = find_best_ckpt(tag)
        if not ckpt:
            raise FileNotFoundError(f"No best checkpoint after training {tag}")

    metrics = ROOT / "results" / tag / "metrics.json"
    if metrics.is_file():
        print(f"[skip eval] {tag}", flush=True)
    else:
        run(
            [
                PY, "-u", "eval_all_datasets.py",
                "--checkpoint", ckpt,
                "--run-name", tag,
                "--gpu", gpu,
                "--skip-save",
                "--datasets", "MSRS",
            ],
            gpu,
        )

    data = json.loads(metrics.read_text())
    m = (data.get("datasets") or {}).get("MSRS") or {}
    print(
        f"MSRS {tag}: MI={m.get('mi')} Qabf={m.get('qabf')} "
        f"SCD={m.get('scd')} VIF={m.get('vif')} SSIM={m.get('ssim')}",
        flush=True,
    )
    make_collages(ckpt, tag, gpu)
    print("done", tag, flush=True)


if __name__ == "__main__":
    main()
