"""Term / quantile ablation collages with a red box and a zoomed inset row."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from config import ROOT, TEST_PATH
from test_robust import fuse_batch, load_model, save_tensor_as_image

IR_DIR = Path(TEST_PATH) / "ir"
VI_DIR = Path(TEST_PATH) / "vi"
E56 = ROOT / "model" / "ablation_e56"

TERM_CKPTS = [
    ("Base", E56 / "bb-ufuser-base-loss-e56-last.pth"),
    ("Halo-only", E56 / "bb-ufuser-halo-only-e56-last.pth"),
    ("Washout-only", E56 / "bb-ufuser-wash-only-e56-last.pth"),
    ("Full", E56 / "bb-ufuser-pull1-e56-last.pth"),
]
Q_CKPTS = [
    ("$q$=0.85", E56 / "bb-ufuser-pull1-q085-e56-last.pth"),
    ("$q$=0.90", E56 / "bb-ufuser-pull1-e56-last.pth"),
    ("$q$=0.95", E56 / "bb-ufuser-pull1-q095-e56-last.pth"),
]
# PIL labels cannot render $...$; use plain text on the image.
TERM_LABELS = ["Base", "Halo-only", "Washout-only", "Full"]
Q_LABELS = ["q=0.85", "q=0.90", "q=0.95"]

SCENES = [
    # 00111D/00931N recovered from the published jpgs in supp/Figures/.
    {"name": "00111D.png", "box": (118, 188, 200, 270)},
    {"name": "00357D.png", "box": (202, 170, 385, 290)},
    # same crop as 00931N_term_ablation.png: down by h/3, right edge extended by w/3
    {"name": "00931N.png", "box": (254, 192, 481, 292)},
]

PANEL_W = 340
GAP = 0
BAR = 36
BOX_COLOR = (220, 30, 30)
BOX_WIDTH = 3
ZOOM_BORDER = 4


def font(size: int):
    try:
        return ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size
        )
    except OSError:
        return ImageFont.load_default()


def to_pil(t: torch.Tensor) -> Image.Image:
    x = t.detach().cpu().clamp(0, 1)[0]
    arr = (x.numpy().transpose(1, 2, 0) * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr)


def draw_box(im: Image.Image, box) -> Image.Image:
    out = im.copy()
    draw = ImageDraw.Draw(out)
    x0, y0, x1, y1 = box
    for i in range(BOX_WIDTH):
        draw.rectangle([x0 - i, y0 - i, x1 + i, y1 + i], outline=BOX_COLOR)
    return out


def labeled(im: Image.Image, text: str) -> Image.Image:
    canvas = Image.new("RGB", (im.width, im.height + BAR), (255, 255, 255))
    canvas.paste(im, (0, BAR))
    draw = ImageDraw.Draw(canvas)
    f = font(18)
    bbox = draw.textbbox((0, 0), text, font=f)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text(((im.width - tw) / 2, (BAR - th) / 2 - 1), text, fill=(0, 0, 0), font=f)
    return canvas


def resize_w(im: Image.Image, width: int) -> Image.Image:
    h = int(round(im.height * width / im.width))
    return im.resize((width, h), Image.Resampling.BICUBIC)


def collage(panels: list[tuple[str, Image.Image]], box, out: Path) -> None:
    fulls, zooms = [], []
    for title, im in panels:
        fulls.append(labeled(resize_w(draw_box(im, box), PANEL_W), title))
        zoom = resize_w(im.crop(box), PANEL_W)
        bordered = Image.new(
            "RGB",
            (zoom.width + 2 * ZOOM_BORDER, zoom.height + 2 * ZOOM_BORDER),
            BOX_COLOR,
        )
        bordered.paste(zoom, (ZOOM_BORDER, ZOOM_BORDER))
        zooms.append(bordered)
    row_h1 = max(im.height for im in fulls)
    row_h2 = max(im.height for im in zooms)
    n = len(fulls)
    width = n * PANEL_W + (n - 1) * GAP
    canvas = Image.new("RGB", (width, row_h1 + GAP + row_h2), (255, 255, 255))
    x = 0
    for full, zoom in zip(fulls, zooms):
        canvas.paste(full, (x, 0))
        canvas.paste(zoom, (x, row_h1 + GAP))
        x += PANEL_W + GAP
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)
    print("wrote", out, canvas.size, flush=True)


def fuse_all(device, ckpts, sid: str, cache_dir: Path) -> dict[str, Image.Image]:
    ir = Image.open(IR_DIR / sid).convert("L")
    vi = Image.open(VI_DIR / sid).convert("RGB")
    from torchvision.transforms.functional import to_tensor
    ir_t = to_tensor(ir).unsqueeze(0)
    vi_t = to_tensor(vi).unsqueeze(0)
    out = {"IR": ir.convert("RGB"), "Visible": vi}
    for lab, ck in ckpts:
        png = cache_dir / lab.replace(" ", "_").replace("=", "") / sid
        png.parent.mkdir(parents=True, exist_ok=True)
        if png.is_file():
            out[lab] = Image.open(png).convert("RGB")
            continue
        model = load_model(str(ck), device, backbone="ufuser").eval()
        with torch.no_grad():
            rgb = fuse_batch(model, ir_t, vi_t, device)
        save_tensor_as_image(rgb[0], str(png))
        out[lab] = to_pil(rgb)
        del model
        torch.cuda.empty_cache()
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", default="4")
    parser.add_argument("--outdir", default=str(ROOT / "results" / "term_ablation"))
    parser.add_argument("--supp", default=str(ROOT / "supp" / "figures"))
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    outdir = Path(args.outdir)
    supp = Path(args.supp)
    cache = outdir / "fused_e56"

    jobs = [
        ("00111D.png", "00111D_wash_ablation.png", TERM_CKPTS, TERM_LABELS, True),
        ("00357D.png", "00357D_wash_ablation.png", TERM_CKPTS, TERM_LABELS, True),
        ("00931N.png", "00931N_term_ablation.png", TERM_CKPTS, TERM_LABELS, True),
        ("00111D.png", "00111D_q_ablation.png", Q_CKPTS, Q_LABELS, False),
        ("00357D.png", "00357D_q_ablation.png", Q_CKPTS, Q_LABELS, False),
    ]
    boxes = {s["name"]: s["box"] for s in SCENES}
    for sid, fname, ckpts, labels, with_src in jobs:
        fused = fuse_all(device, ckpts, sid, cache)
        labs = list(zip([p[0] for p in ckpts], labels))
        panels = []
        if with_src:
            panels += [("IR", fused["IR"]), ("Visible", fused["Visible"])]
        for ck_lab, show in labs:
            panels.append((show, fused[ck_lab]))
        path = outdir / fname
        collage(panels, boxes[sid], path)
        dst = supp / fname
        Image.open(path).save(dst)
        print("copied", dst, flush=True)


if __name__ == "__main__":
    main()
