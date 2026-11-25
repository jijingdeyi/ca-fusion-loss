"""Build qualitative lambda grids: VIS | IR | halo | wash | fusions."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision.transforms.functional import to_tensor

from config import ROOT
from loss_v3 import fusion_loss_mef
from rgb2ycbcr import RGB2YCrCb
from test_robust import fuse_batch, load_model

MSRS_TEST = Path(os.environ.get("IVIF_DATA_ROOT", "/data/ykx")) / "MSRS" / "test"
OUT = ROOT / "results" / "cmp_visual" / "qual"
SUPP_FIG = ROOT / "supp" / "figures"

RECONET = [
    ("Base (0,0)", "model/20261119-213521-bb-reconet-base-0.693153-best.pth"),
    ("(0.5,0.5)", "model/20261120-134459-bb-reconet-h0p5-w0p5-0.689859-best.pth"),
    ("(1.0,0.5)", "model/20261120-030438-bb-reconet-ours-0.689508-best.pth"),
    ("(2.0,0.5)", "model/20261120-134457-bb-reconet-h2-w0p5-0.689613-best.pth"),
    ("(2.0,1.0)", "model/20261120-134458-bb-reconet-h2-w1-0.684528-best.pth"),
]
UFUSER = [
    ("U-Base", "model/20260930-155134-abl-h0-w0-0.729375-best.pth"),
    ("U-Ours", "model/20260925-155026-grid-h1-w0p5-0.730767-best.pth"),
]
OFFICIAL_RECONET = Path("/data/ykx/sota/MSRS/reconet")
OFFICIAL_EMMA = Path("/data/ykx/sota/MSRS/emma")
OFFICIAL_METAFUSION = Path("/data/ykx/sota/MSRS/metafusion")
METAFUSION_LOSS_PROTO = [
    ("Official", None),
    ("Base", "model/20261121-141143-bb-metafusion-img-base-last.pth"),
    ("(2,2)", "model/20261121-141143-bb-metafusion-img-pull1-last.pth"),
]
UFUSER_LOSS_PROTO = [
    ("EMMA", None),
    ("Base", "model/20261121-143323-bb-ufuser-base-loss-last.pth"),
    ("(2,2)", "model/20261121-143323-bb-ufuser-pull1-last.pth"),
]
LOSS_PROTO = [
    ("Official", None),
    ("Base", "model/20261120-164935-bb-reconet-base-loss-last.pth"),
    ("(2,2)", "model/20261120-164935-bb-reconet-pull1-last.pth"),
]
LOSS_PROTO_IDS = ["00111D", "00357D", "00931N"]
UFUSER_E56 = [
    ("Base", "model/ablation_e56/bb-ufuser-base-loss-e56-last.pth"),
    ("Halo (2,0)", "model/ablation_e56/bb-ufuser-halo-only-e56-last.pth"),
    ("Wash (0,2)", "model/ablation_e56/bb-ufuser-wash-only-e56-last.pth"),
    ("(2,2)", "model/ablation_e56/bb-ufuser-pull1-e56-last.pth"),
]
UFUSER_Q = [
    ("q=0.85", "model/ablation_e56/bb-ufuser-pull1-q085-e56-last.pth"),
    ("q=0.90", "model/ablation_e56/bb-ufuser-pull1-e56-last.pth"),
    ("q=0.95", "model/ablation_e56/bb-ufuser-pull1-q095-e56-last.pth"),
]

WASHOUT_IDS = ["00111D", "00307D", "00427D", "00357D", "01008N", "00890N", "01090N", "00959N"]
HALO_IDS = ["00931N", "00095D", "01527D", "00055D", "00081D", "00646D", "00103D", "01595D"]


def font(size=15):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)
    except Exception:
        return ImageFont.load_default()


def caption(arr: np.ndarray, title: str, max_w: int = 280) -> np.ndarray:
    im = Image.fromarray(arr)
    if im.width > max_w:
        nh = int(im.height * max_w / im.width)
        im = im.resize((max_w, nh), Image.BICUBIC)
    arr = np.array(im.convert("RGB"))
    bar = Image.new("RGB", (arr.shape[1], 28), (24, 24, 24))
    ImageDraw.Draw(bar).text((5, 6), title, fill=(255, 255, 255), font=font())
    return np.concatenate([np.array(bar), arr], 0)


def to_u8_rgb(t: torch.Tensor) -> np.ndarray:
    x = t.detach().cpu().clamp(0, 1)[0].numpy()
    if x.ndim == 3:
        x = np.transpose(x, (1, 2, 0))
        if x.shape[2] == 1:
            x = np.repeat(x, 3, 2)
    else:
        x = np.repeat(x[:, :, None], 3, 2)
    return (x * 255.0).round().astype(np.uint8)


def mask_u8(m: np.ndarray) -> np.ndarray:
    g = (m.astype(np.float32) * 255.0).round().astype(np.uint8)
    return np.stack([g, g, g], 2)


def load_pair(sid: str):
    ir = Image.open(MSRS_TEST / "ir" / f"{sid}.png").convert("L")
    vi = Image.open(MSRS_TEST / "vi" / f"{sid}.png").convert("RGB")
    return to_tensor(ir).unsqueeze(0), to_tensor(vi).unsqueeze(0), np.array(ir.convert("RGB")), np.array(vi)


def _save_sheet(sheet: np.ndarray, name: str):
    for dest in (OUT, SUPP_FIG):
        dest.mkdir(parents=True, exist_ok=True)
        path = dest / f"{name}.png"
        Image.fromarray(sheet).save(path)
        print("wrote", path, sheet.shape, flush=True)


ZOOM_BOXES = {
    "00111D": (118, 188, 200, 270),
    "00357D": (202, 170, 385, 290),
    # third row: original (254,142,424,292), right edge extended by ~1/3 of the box width
    "00931N": (254, 142, 481, 292),
}
ZOOM_OVERLAY_IDS = {"00111D"}
BB_COL_TITLES = [
    ("(a)", "Visible"),
    ("(b)", "Infrared"),
    ("(c)", "ReCoNet Official"),
    ("(d)", "ReCoNet Base"),
    ("(e)", "ReCoNet (2,2)"),
    ("(f)", "MetaFusion Official"),
    ("(g)", "MetaFusion Base"),
    ("(h)", "MetaFusion (2,2)"),
]
PANEL_W = 300
PANEL_GAP = 0
HEADER_H = 48
BOX_COLOR = (220, 30, 30)
BOX_WIDTH = 3
ZOOM_BORDER = 3
ZOOM_FRAC = 0.40
ZOOM_MARGIN = 0


def _truetype(size: int, bold: bool = False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/{name}", size)
    except OSError:
        return ImageFont.load_default()


def _resize_w(im: Image.Image, width: int) -> Image.Image:
    h = max(1, int(round(im.height * width / im.width)))
    return im.resize((width, h), Image.BICUBIC)


def _scale_box(box, src_w, src_h, dst_w, dst_h):
    x0, y0, x1, y1 = box
    return (
        int(round(x0 * dst_w / src_w)),
        int(round(y0 * dst_h / src_h)),
        int(round(x1 * dst_w / src_w)),
        int(round(y1 * dst_h / src_h)),
    )


def _draw_box(im: Image.Image, box) -> Image.Image:
    out = im.copy()
    draw = ImageDraw.Draw(out)
    x0, y0, x1, y1 = box
    for i in range(BOX_WIDTH):
        draw.rectangle([x0 - i, y0 - i, x1 + i, y1 + i], outline=BOX_COLOR)
    return out


def overlay_zoom(im: Image.Image, box, corner: str) -> Image.Image:
    """Draw the source box and paste a red-bordered crop onto a corner."""
    im = im.convert("RGB")
    W, H = im.size
    x0, y0, x1, y1 = [int(v) for v in box]
    x0, x1 = max(0, min(x0, x1)), min(W, max(x0, x1))
    y0, y1 = max(0, min(y0, y1)), min(H, max(y0, y1))
    crop = im.crop((x0, y0, x1, y1))
    tw = max(8, int(round(W * ZOOM_FRAC)))
    th = max(8, int(round(tw * crop.height / max(crop.width, 1))))
    if th > int(H * 0.48):
        th = max(8, int(H * 0.48))
        tw = max(8, int(round(th * crop.width / max(crop.height, 1))))
    zoom = crop.resize((tw, th), Image.BICUBIC)
    bordered = Image.new(
        "RGB",
        (tw + 2 * ZOOM_BORDER, th + 2 * ZOOM_BORDER),
        BOX_COLOR,
    )
    bordered.paste(zoom, (ZOOM_BORDER, ZOOM_BORDER))
    out = _draw_box(im, (x0, y0, x1, y1))
    bw, bh = bordered.size
    if corner == "br":
        px, py = W - bw - ZOOM_MARGIN, H - bh - ZOOM_MARGIN
    else:
        px, py = ZOOM_MARGIN, H - bh - ZOOM_MARGIN
    out.paste(bordered, (px, py))
    return out


def _header_row(titles, col_w: int, gap: int, height: int) -> Image.Image:
    n = len(titles)
    width = n * col_w + (n - 1) * gap
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    x = 0
    for letter, name in titles:
        text = f"{letter} {name}"
        size = 22
        while size >= 18:
            f = _truetype(size, bold=True)
            bb = draw.textbbox((0, 0), text, font=f)
            tw, th = bb[2] - bb[0], bb[3] - bb[1]
            if tw <= col_w - 8:
                break
            size -= 1
        draw.text(
            (x + (col_w - tw) / 2, (height - th) / 2 - 1),
            text,
            fill=(0, 0, 0),
            font=f,
        )
        x += col_w + gap
    return canvas


def fuse_reconet_metafusion(device: torch.device):
    """Visible | IR | ReCoNet Off/Base/(2,2) | MetaFusion Off/Base/(2,2), with overlaid zooms."""
    groups = [
        ("ReCoNet", LOSS_PROTO, OFFICIAL_RECONET),
        ("MetaFusion", METAFUSION_LOSS_PROTO, OFFICIAL_METAFUSION),
    ]
    loaded = []
    for prefix, specs, official_dir in groups:
        models = []
        for lab, ck in specs:
            model = None if ck is None else load_model(str(ROOT / ck), device, backbone="auto").eval()
            models.append((model, official_dir))
        loaded.append(models)

    rows = []
    for sid in LOSS_PROTO_IDS:
        ir_t, vi_t, ir_np, vis_np = load_pair(sid)
        src_h, src_w = vis_np.shape[:2]
        raws = [Image.fromarray(vis_np), Image.fromarray(ir_np)]
        for models in loaded:
            for model, official_dir in models:
                if model is None:
                    rgb = Image.open(official_dir / f"{sid}.png").convert("RGB")
                else:
                    rgb = Image.fromarray(to_u8_rgb(fuse_batch(model, ir_t, vi_t, device)))
                raws.append(rgb)
        box = ZOOM_BOXES[sid]
        panels = []
        for im in raws:
            im = _resize_w(im.convert("RGB"), PANEL_W)
            scaled = _scale_box(box, src_w, src_h, im.width, im.height)
            if sid in ZOOM_OVERLAY_IDS:
                panels.append(overlay_zoom(im, scaled, "br"))
            else:
                panels.append(_draw_box(im, scaled))
        rows.append(panels)

    n = len(BB_COL_TITLES)
    width = n * PANEL_W + (n - 1) * PANEL_GAP
    header = _header_row(BB_COL_TITLES, PANEL_W, PANEL_GAP, HEADER_H)
    row_hs = [max(p.height for p in row) for row in rows]
    height = HEADER_H + sum(row_hs) + (len(rows) - 1) * PANEL_GAP
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    canvas.paste(header, (0, 0))
    y = HEADER_H
    for row, rh in zip(rows, row_hs):
        x = 0
        for panel in row:
            canvas.paste(panel, (x, y + (rh - panel.height) // 2))
            x += PANEL_W + PANEL_GAP
        y += rh + PANEL_GAP
    _save_sheet(np.array(canvas), "reconet_metafusion_loss_protocol")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", default="0")
    parser.add_argument(
        "--sheet",
        choices=["reconet-wash", "reconet-halo", "ufuser-wash", "loss-proto",
                 "ufuser-e56", "ufuser-q", "ufuser-loss-proto", "metafusion-loss-proto",
                 "reconet-metafusion", "all"],
        default="all",
    )
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loss = fusion_loss_mef(q_bright=0.90, delta=0.0)
    OUT.mkdir(parents=True, exist_ok=True)

    def fuse_models(specs, ids, name, official_dir=OFFICIAL_RECONET):
        models = []
        for lab, ck in specs:
            if ck is None:
                models.append((lab, None))
            else:
                models.append((lab, load_model(str(ROOT / ck), device, backbone="auto").eval()))
        rows = []
        for sid in ids:
            ir_t, vi_t, ir_np, vis_np = load_pair(sid)
            with torch.no_grad():
                vis_d = vi_t.to(device)
                ir_d = ir_t.to(device)
                vis_y = RGB2YCrCb(vis_d)[:, 0:1]
                mh = loss.get_M_halo_mask_union(ir_d, vis_y)[0, 0].cpu().numpy() > 0.5
                mw = loss.get_M_bloom_mask_union(ir_d, vis_y)[0, 0].cpu().numpy() > 0.5
            cells = [
                caption(vis_np, f"{sid} VIS"),
                caption(ir_np, "IR"),
                caption(mask_u8(mh), f"halo {100*mh.mean():.1f}%"),
                caption(mask_u8(mw), f"wash {100*mw.mean():.1f}%"),
            ]
            for lab, model in models:
                if model is None:
                    rgb = np.array(Image.open(official_dir / f"{sid}.png").convert("RGB"))
                else:
                    rgb = to_u8_rgb(fuse_batch(model, ir_t, vi_t, device))
                cells.append(caption(rgb, lab))
            h = min(c.shape[0] for c in cells)
            cells = [c[:h] for c in cells]
            rows.append(np.concatenate(cells, 1))
        w = min(r.shape[1] for r in rows)
        sheet = np.concatenate([r[:, :w] for r in rows], 0)
        for dest in (OUT, SUPP_FIG):
            dest.mkdir(parents=True, exist_ok=True)
            path = dest / f"{name}.png"
            Image.fromarray(sheet).save(path)
            print("wrote", path, sheet.shape, flush=True)

    sheets = args.sheet
    if sheets in ("reconet-wash", "all"):
        fuse_models(RECONET, WASHOUT_IDS, "reconet_lambda_washout_more")
    if sheets in ("reconet-halo", "all"):
        fuse_models(RECONET, HALO_IDS, "reconet_lambda_halo_more")
    if sheets in ("ufuser-wash", "all"):
        fuse_models(UFUSER, WASHOUT_IDS + HALO_IDS[:4], "ufuser_base_ours_more")
    if sheets in ("loss-proto", "all"):
        fuse_models(LOSS_PROTO, LOSS_PROTO_IDS, "reconet_loss_protocol")
    if sheets in ("ufuser-e56", "all"):
        fuse_models(UFUSER_E56, LOSS_PROTO_IDS, "ufuser_e56_terms")
    if sheets in ("ufuser-q", "all"):
        fuse_models(UFUSER_Q, LOSS_PROTO_IDS, "ufuser_e56_q")
    if sheets in ("ufuser-loss-proto", "all"):
        fuse_models(
            UFUSER_LOSS_PROTO, LOSS_PROTO_IDS, "ufuser_loss_protocol",
            official_dir=OFFICIAL_EMMA,
        )
    if sheets in ("metafusion-loss-proto", "all"):
        fuse_models(
            METAFUSION_LOSS_PROTO, LOSS_PROTO_IDS, "metafusion_loss_protocol",
            official_dir=OFFICIAL_METAFUSION,
        )
    if sheets in ("reconet-metafusion", "all"):
        fuse_reconet_metafusion(device)


if __name__ == "__main__":
    main()
