"""Train one backbone under the loss protocol: scale-rule λ, cosine, last/EMA."""
from __future__ import annotations

import argparse
import glob
import os
import subprocess
import sys
from pathlib import Path

from config import ROOT

PY = sys.executable


def find_ckpt(tag: str, kind: str) -> str | None:
    hits = sorted(
        glob.glob(str(ROOT / "model" / f"*-{tag}-{kind}.pth")),
        key=os.path.getmtime,
    )
    return hits[-1] if hits else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", default="reconet", choices=["ufuser", "reconet", "metafusion"])
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--pull", type=float, default=None,
                        help="If set, λ_h=λ_w=pull*w_l1*(1-q).")
    parser.add_argument("--lambda_halo", type=float, default=None)
    parser.add_argument("--lambda_bloom", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=200)
    args = parser.parse_args()

    if find_ckpt(args.tag, "last"):
        print(f"[skip train] {args.tag} -> {find_ckpt(args.tag, 'last')}", flush=True)
        return

    cmd = [
        PY, "-u", "train_robust.py",
        "--backbone", args.backbone,
        "--gpu", args.gpu,
        "--tag", args.tag,
        "--protocol", "loss",
        "--epochs", str(args.epochs),
    ]
    if args.pull is not None:
        cmd += ["--pull", str(args.pull)]
    else:
        h = 0.0 if args.lambda_halo is None else args.lambda_halo
        w = 0.0 if args.lambda_bloom is None else args.lambda_bloom
        cmd += ["--lambda_halo", str(h), "--lambda_bloom", str(w)]

    print(">>", " ".join(cmd), flush=True)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = args.gpu
    env["PYTHONUNBUFFERED"] = "1"
    subprocess.check_call(cmd, cwd=str(ROOT), env=env)
    print("last", find_ckpt(args.tag, "last"), flush=True)
    print("ema", find_ckpt(args.tag, "ema"), flush=True)


if __name__ == "__main__":
    main()
