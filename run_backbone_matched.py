"""
Matched-protocol backbone experiment for the Table 12 reviewer comment.

For each of ReCoNet and MetaFusion, train two models on the same MSRS protocol:
  - base:      lambda_halo=0, lambda_bloom=0  (intensity + gradient only)
  - proposed:  lambda_halo=1, lambda_bloom=0.5

U-fuser already has this pair (abl-h0-w0 vs grid-h1-w0p5); it is not retrained here.
Resume-safe. Scores MSRS after each cell.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from config import ROOT

PY = sys.executable
GPU = os.environ.get("IVIF_GPU", "3")
DATASETS = ["MSRS"]
METRICS = ["mi", "qabf", "scd", "vif", "ssim"]
SUMMARY_CSV = ROOT / "results" / "backbone_matched" / "summary.csv"

CELLS = [
    # backbone, lambda_halo, lambda_bloom, tag
    # MetaFusion's 2-channel mixer saturates under L1-to-max (weights collapse
    # to a 1-hot map and validation never moves). ReCoNet outputs fused Y
    # directly, so it can be trained under the same protocol as U-fuser.
    ("reconet", 0.0, 0.0, "bb-reconet-base"),
    ("reconet", 1.0, 0.5, "bb-reconet-ours"),
]


def find_best_ckpt(tag: str) -> str | None:
    hits = sorted(
        glob.glob(str(ROOT / "model" / f"*-{tag}-*-best.pth")),
        key=os.path.getmtime,
    )
    return hits[-1] if hits else None


def metrics_path(tag: str) -> Path:
    return ROOT / "results" / tag / "metrics.json"


def metrics_complete(tag: str) -> bool:
    p = metrics_path(tag)
    if not p.is_file():
        return False
    try:
        data = json.loads(p.read_text())
    except json.JSONDecodeError:
        return False
    ds = data.get("datasets") or {}
    return all(name in ds for name in DATASETS)


def run(cmd: list[str], gpu: str) -> None:
    print(">>", " ".join(cmd), flush=True)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu
    env["PYTHONUNBUFFERED"] = "1"
    subprocess.check_call(cmd, cwd=str(ROOT), env=env)


def train_cell(backbone: str, h: float, w: float, tag: str, gpu: str) -> str:
    ckpt = find_best_ckpt(tag)
    if ckpt:
        print(f"[skip train] {tag} -> {ckpt}", flush=True)
        return ckpt
    run(
        [
            PY, "-u", "train_robust.py",
            "--backbone", backbone,
            "--gpu", gpu,
            "--lambda_halo", str(h),
            "--lambda_bloom", str(w),
            "--protocol", "qabf",
            "--tag", tag,
        ],
        gpu,
    )
    ckpt = find_best_ckpt(tag)
    if not ckpt:
        raise FileNotFoundError(f"No best checkpoint after training {tag}")
    return ckpt


def eval_cell(ckpt: str, tag: str, gpu: str) -> None:
    if metrics_complete(tag):
        print(f"[skip eval] {tag}", flush=True)
        return
    run(
        [
            PY, "-u", "eval_all_datasets.py",
            "--checkpoint", ckpt,
            "--run-name", tag,
            "--gpu", gpu,
            "--skip-save",
            "--datasets", *DATASETS,
        ],
        gpu,
    )


def write_summary() -> None:
    extra = [
        ("ufuser", 0.0, 0.0, "abl-h0-w0"),
        ("ufuser", 1.0, 0.5, "grid-h1-w0p5"),
    ]
    rows = []
    for backbone, h, w, tag in extra + list(CELLS):
        p = metrics_path(tag)
        row = {
            "backbone": backbone,
            "lambda_halo": h,
            "lambda_bloom": w,
            "objective": "proposed" if (h > 0 or w > 0) else "base",
            "tag": tag,
            "checkpoint": find_best_ckpt(tag) or "",
        }
        if p.is_file():
            data = json.loads(p.read_text())
            m = (data.get("datasets") or {}).get("MSRS") or {}
            for k in METRICS:
                row[k] = m.get(k)
        rows.append(row)
    SUMMARY_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "backbone", "lambda_halo", "lambda_bloom", "objective", "tag", "checkpoint"
    ] + METRICS
    with SUMMARY_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {SUMMARY_CSV}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", default=GPU)
    args = parser.parse_args()
    gpu = args.gpu
    os.chdir(ROOT)
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    n = len(CELLS)
    t0 = time.time()
    for i, (backbone, h, w, tag) in enumerate(CELLS, 1):
        print(
            f"\n======== [{i}/{n}] {tag}  backbone={backbone} h={h} w={w} ========",
            flush=True,
        )
        ckpt = train_cell(backbone, h, w, tag, gpu)
        eval_cell(ckpt, tag, gpu)
        write_summary()
    print(f"Backbone matched pipeline done in {(time.time() - t0) / 3600:.1f} h", flush=True)


if __name__ == "__main__":
    sys.exit(main())
