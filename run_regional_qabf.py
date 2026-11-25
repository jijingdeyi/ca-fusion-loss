"""Global vs in-mask vs out-of-mask Qabf, plus brightness inside halo/washout."""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.signal import convolve2d
from torchvision.transforms.functional import to_tensor

from dataset import Hinet_Dataset, val_transform
from loss_v3 import fusion_loss_mef
from rgb2ycbcr import RGB2YCrCb
from test_robust import fuse_batch, load_model, _ensure_vis_rgb, _align_ir_vis_spatial
from torch.utils.data import DataLoader

from config import ROOT


def qabf_maps(pA, pB, pF):
    Tg, kg, Dg = 0.9994, -15, 0.5
    Ta, ka, Da = 0.9879, -22, 0.8
    h1 = np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], np.float32)
    h3 = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], np.float32)

    def convolution(k, data):
        k = np.flip(k)
        data = np.pad(data, ((1, 1), (1, 1)), "constant")
        return convolve2d(data, k, mode="valid")

    def get_array(img):
        SAx = convolution(h3, img)
        SAy = convolution(h1, img)
        gA = np.sqrt(SAx * SAx + SAy * SAy)
        aA = np.zeros_like(img, dtype=np.float64)
        zero = SAx == 0
        aA[~zero] = np.arctan(SAy[~zero] / SAx[~zero])
        aA[zero] = math.pi / 2
        return gA, aA

    def q_pair(aS, gS, aF, gF):
        stronger = gS > gF
        G = np.where(stronger, gF / np.maximum(gS, 1e-12), np.where(gS == gF, gF, gS / np.maximum(gF, 1e-12)))
        A = 1 - np.abs(aS - aF) / (math.pi / 2)
        Qg = Tg / (1 + np.exp(kg * (G - Dg)))
        Qa = Ta / (1 + np.exp(ka * (A - Da)))
        return Qg * Qa

    gA, aA = get_array(pA)
    gB, aB = get_array(pB)
    gF, aF = get_array(pF)
    QAF = q_pair(aA, gA, aF, gF)
    QBF = q_pair(aB, gB, aF, gF)
    nume = QAF * gA + QBF * gB
    w = gA + gB
    return nume, w


def qabf_split(nume, w, mask):
    def _ratio(n, d):
        s = float(d.sum())
        return float(n.sum() / s) if s > 1e-12 else float("nan")

    m = mask.astype(bool)
    return {
        "qabf": _ratio(nume, w),
        "qabf_in": _ratio(nume[m], w[m]) if m.any() else float("nan"),
        "qabf_out": _ratio(nume[~m], w[~m]) if (~m).any() else float("nan"),
    }


def to_u8(t):
    return (t.detach().cpu().clamp(0, 1).numpy() * 255.0).astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--ids", nargs="*", default=None)
    args = parser.parse_args()
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.checkpoint, device, backbone="auto").eval()
    loss = fusion_loss_mef(q_bright=0.90, delta=0.0)
    data_path = Path(os.environ.get("IVIF_DATA_ROOT", "/data/ykx")) / "MSRS" / "test"
    loader = DataLoader(
        Hinet_Dataset(transforms_=val_transform, data_path=str(data_path)),
        batch_size=1, shuffle=False, num_workers=2, drop_last=False,
    )
    want = set(args.ids) if args.ids else None
    rows = []
    acc = {k: 0.0 for k in (
        "qabf", "qabf_halo", "qabf_wash", "qabf_union", "qabf_out",
        "F_halo", "IR_halo", "VIS_halo", "F_wash", "IR_wash", "VIS_wash",
        "absFIR_halo", "absFVIS_wash",
    )}
    n = 0
    ir_files = loader.dataset.files1
    for idx, (image_ir, image_vis) in enumerate(loader):
        stem = Path(ir_files[idx]).stem
        if want is not None and stem not in want:
            continue
        with torch.no_grad():
            fused_rgb = fuse_batch(model, image_ir, image_vis, device)
            image_vis = _ensure_vis_rgb(image_vis.to(device))
            image_ir, image_vis = _align_ir_vis_spatial(image_ir.to(device), image_vis)
            vis_y = RGB2YCrCb(image_vis)[:, 0:1]
            fused_y = RGB2YCrCb(fused_rgb)[:, 0:1]
            m_h = loss.get_M_halo_mask_union(image_ir, vis_y)[0, 0].detach().cpu().numpy() > 0.5
            m_w = loss.get_M_bloom_mask_union(image_ir, vis_y)[0, 0].detach().cpu().numpy() > 0.5
        ir = to_u8(image_ir[0, 0])
        vis = to_u8(vis_y[0, 0])
        fused = to_u8(fused_y[0, 0])
        nume, w = qabf_maps(ir, vis, fused)
        union = m_h | m_w
        s_all = qabf_split(nume, w, np.ones_like(m_h, dtype=bool))
        s_h = qabf_split(nume, w, m_h)
        s_w = qabf_split(nume, w, m_w)
        s_u = qabf_split(nume, w, union)
        s_o = qabf_split(nume, w, ~union)
        f01, i01, v01 = fused / 255.0, ir / 255.0, vis / 255.0
        row = {
            "id": stem,
            "qabf": s_all["qabf"],
            "qabf_halo": s_h["qabf_in"],
            "qabf_wash": s_w["qabf_in"],
            "qabf_union": s_u["qabf_in"],
            "qabf_out": s_o["qabf_in"],
            "F_halo": float(f01[m_h].mean()) if m_h.any() else float("nan"),
            "IR_halo": float(i01[m_h].mean()) if m_h.any() else float("nan"),
            "VIS_halo": float(v01[m_h].mean()) if m_h.any() else float("nan"),
            "F_wash": float(f01[m_w].mean()) if m_w.any() else float("nan"),
            "IR_wash": float(i01[m_w].mean()) if m_w.any() else float("nan"),
            "VIS_wash": float(v01[m_w].mean()) if m_w.any() else float("nan"),
            "absFIR_halo": float(np.abs(f01 - i01)[m_h].mean()) if m_h.any() else float("nan"),
            "absFVIS_wash": float(np.abs(f01 - v01)[m_w].mean()) if m_w.any() else float("nan"),
        }
        rows.append(row)
        for k in acc:
            if row[k] == row[k]:
                acc[k] += row[k]
        n += 1
        if n % 40 == 0:
            print(f"[{n}] {stem} qabf={row['qabf']:.4f} in={row['qabf_union']:.4f} out={row['qabf_out']:.4f}", flush=True)

    outdir = ROOT / "results" / "regional_qabf"
    outdir.mkdir(parents=True, exist_ok=True)
    csv_path = outdir / f"{args.tag}.csv"
    with csv_path.open("w", newline="") as f:
        wri = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wri.writeheader()
        wri.writerows(rows)
    means = {k: acc[k] / max(n, 1) for k in acc}
    print(f"== {args.tag} n={n} ==", flush=True)
    print(
        "Qabf {qabf:.4f}  halo {qabf_halo:.4f}  wash {qabf_wash:.4f}  "
        "union {qabf_union:.4f}  out {qabf_out:.4f}".format(**means),
        flush=True,
    )
    print(
        "halo F/IR/VIS {F_halo:.3f}/{IR_halo:.3f}/{VIS_halo:.3f}  |F-IR| {absFIR_halo:.3f}  "
        "wash F/IR/VIS {F_wash:.3f}/{IR_wash:.3f}/{VIS_wash:.3f}  |F-VIS| {absFVIS_wash:.3f}".format(**means),
        flush=True,
    )
    print("wrote", csv_path, flush=True)


if __name__ == "__main__":
    main()
