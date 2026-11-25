"""
Checkpoint-selection ablation (runs after the matched-backbone pipeline).

One U-fuser training under the paper protocol (Qabf still drives LR and early
stop). Independently keep the val-best checkpoint for each of MI / Qabf / SCD /
VIF / SSIM, plus the last epoch. Score all of them on the MSRS test set.

This does not claim a new metric; it checks whether Qabf-based selection is
harmless or helpful on this training trajectory.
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
TAG = "sel-metric"
METRICS = ["mi", "qabf", "scd", "vif", "ssim"]
SUMMARY_CSV = ROOT / "results" / "selection_rule" / "summary.csv"


def run(cmd: list[str], gpu: str) -> None:
    print(">>", " ".join(cmd), flush=True)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu
    env["PYTHONUNBUFFERED"] = "1"
    subprocess.check_call(cmd, cwd=str(ROOT), env=env)


def find_sel_ckpts() -> dict[str, str]:
    found: dict[str, str] = {}
    for name in METRICS:
        hits = sorted(
            glob.glob(str(ROOT / "model" / f"*-{TAG}-sel-{name}-*-best.pth")),
            key=os.path.getmtime,
        )
        if hits:
            found[name] = hits[-1]
    last_hits = sorted(
        glob.glob(str(ROOT / "model" / f"*-{TAG}-last.pth")),
        key=os.path.getmtime,
    )
    if last_hits:
        found["last"] = last_hits[-1]
    qabf_main = sorted(
        glob.glob(str(ROOT / "model" / f"*-{TAG}-*-best.pth")),
        key=os.path.getmtime,
    )
    qabf_main = [p for p in qabf_main if "-sel-" not in os.path.basename(p)]
    if qabf_main:
        found.setdefault("qabf", qabf_main[-1])
    return found


def eval_ckpt(ckpt: str, run_name: str, gpu: str) -> dict:
    out = ROOT / "results" / run_name / "metrics.json"
    if out.is_file():
        data = json.loads(out.read_text())
        return (data.get("datasets") or {}).get("MSRS") or {}
    run(
        [
            PY, "-u", "eval_all_datasets.py",
            "--checkpoint", ckpt,
            "--run-name", run_name,
            "--gpu", gpu,
            "--skip-save",
            "--datasets", "MSRS",
        ],
        gpu,
    )
    data = json.loads(out.read_text())
    return (data.get("datasets") or {}).get("MSRS") or {}


def write_summary(rows: list[dict]) -> None:
    SUMMARY_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["select_by", "checkpoint"] + METRICS
    with SUMMARY_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {SUMMARY_CSV}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", default=GPU)
    parser.add_argument("--skip-train", action="store_true")
    args = parser.parse_args()
    gpu = args.gpu
    os.chdir(ROOT)
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    t0 = time.time()

    ckpts = find_sel_ckpts()
    if not args.skip_train and "qabf" not in ckpts:
        print("======== Qabf selection ablation: train default U-fuser ========", flush=True)
        run(
            [
                PY, "-u", "train_robust.py",
                "--backbone", "ufuser",
                "--gpu", gpu,
                "--lambda_halo", "1.0",
                "--lambda_bloom", "0.5",
                "--tag", TAG,
                "--protocol", "qabf",
                "--save-metric-best",
            ],
            gpu,
        )
        ckpts = find_sel_ckpts()

    if not ckpts:
        raise FileNotFoundError("No selection checkpoints found")

    rows = []
    for key in list(METRICS) + ["last"]:
        ckpt = ckpts.get(key)
        if not ckpt:
            print(f"[skip] missing {key}", flush=True)
            continue
        run_name = f"sel-{key}"
        print(f"==== eval select_by={key}  {ckpt} ====", flush=True)
        m = eval_ckpt(ckpt, run_name, gpu)
        row = {"select_by": key, "checkpoint": ckpt}
        for k in METRICS:
            row[k] = m.get(k)
        rows.append(row)
        write_summary(rows)

    print(f"Selection ablation done in {(time.time() - t0) / 3600:.1f} h", flush=True)


if __name__ == "__main__":
    sys.exit(main())
