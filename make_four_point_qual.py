"""Four-point recipe qualitative grids: Base_Q / Ours_Q / Base_U / Ours_U."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from torchvision import transforms

from config import EVAL_DATASETS, ROOT
from fig_text import draw_label, load_font, measure_label
from test_robust import fuse_batch, load_model, save_tensor_as_image

DATA_ROOTS = {name: path for name, path in EVAL_DATASETS}
FUSE_ROOT = ROOT / "results" / "cmp_visual" / "four_points"
OUT_DIRS = [ROOT / "supp" / "figures", ROOT / "supp" / "Figures"]
# Figure style (user-locked): no panel seams; column titles (a)(b)… once, centered,
# large type with true subscripts; row titles fully visible (never clipped).
# Title px must stay large: at linewidth the sheet is ~0.2×, so 26px ≈ 5–6 pt.
GAP = 0
ROW_GAP = 0
TARGET_W = 360
COL_TITLE_SIZE = 28
COL_TITLE_SIZE_MIN = 24
LABEL_H = 52
ROW_TITLE_SIZE = 28
ROW_TITLE_PAD = 28
to_tensor = transforms.ToTensor()
COL_NAMES = ["VIS", "IR", "Base_Q", "Ours_Q", "Base_U", "Ours_U"]

# backbone -> working-point -> checkpoint
CKPTS = {
    "ufuser": {
        "old_base": "model/20260930-155134-abl-h0-w0-0.729375-best.pth",
        "old_ours": "model/20260925-155026-grid-h1-w0p5-0.730767-best.pth",
        "new_base": "model/20261121-143323-bb-ufuser-base-loss-last.pth",
        "new_ours": "model/20261121-143323-bb-ufuser-pull1-last.pth",
    },
    "reconet": {
        "old_base": "model/20261119-213521-bb-reconet-base-0.693153-best.pth",
        "old_ours": "model/20261120-030438-bb-reconet-ours-0.689508-best.pth",
        "new_base": "model/20261120-164935-bb-reconet-base-loss-last.pth",
        "new_ours": "model/20261120-164935-bb-reconet-pull1-last.pth",
    },
    "metafusion": {
        "old_base": None,  # filled after qabf train
        "old_ours": None,
        "new_base": "model/20261121-141143-bb-metafusion-img-base-last.pth",
        "new_ours": "model/20261121-141143-bb-metafusion-img-pull1-last.pth",
    },
}

POINT_ORDER = ["old_base", "old_ours", "new_base", "new_ours"]

SCENES = [
    {"out": "fourpt_msrs_00111D.png", "ds": "MSRS", "stem": "00111D", "ext": ".png",
     "rois": [{"color": (255, 220, 0), "box": (118, 188, 200, 270)}]},
    # 00931N: from (254,142,424,292); top down by h/3, right extend by w/3
    {"out": "fourpt_msrs_00931N.png", "ds": "MSRS", "stem": "00931N", "ext": ".png",
     "rois": [{"color": (255, 220, 0), "box": (254, 192, 481, 292)}]},
    # 00357D: match 00357D_wash_ablation.png
    {"out": "fourpt_msrs_00357D.png", "ds": "MSRS", "stem": "00357D", "ext": ".png",
     "rois": [{"color": (255, 220, 0), "box": (202, 170, 385, 290)}]},
    {"out": "fourpt_fmb_00043.png", "ds": "FMB", "stem": "00043", "ext": ".png", "rois": []},
    {"out": "fourpt_m3fd_00725.png", "ds": "M3FD", "stem": "00725", "ext": ".png", "rois": []},
    {"out": "fourpt_road_31.png", "ds": "RoadScene", "stem": "31", "ext": ".jpg", "rois": []},
    {"out": "fourpt_llvip_12.png", "ds": "LLVIP", "stem": "12", "ext": ".jpg",
     "rois": [{"color": (255, 220, 0), "box": (338, 887, 425, 971)}]},
    {"out": "fourpt_opivf_27.png", "ds": "OpIVF", "stem": "27", "ext": ".png", "rois": []},
]


def load_pair(root: Path, stem: str, prefer_ext: str):
    ir_path = vi_path = None
    for ext in (prefer_ext, ".png", ".jpg", ".jpeg", ".bmp"):
        if ir_path is None and (root / "ir" / f"{stem}{ext}").is_file():
            ir_path = root / "ir" / f"{stem}{ext}"
        if vi_path is None and (root / "vi" / f"{stem}{ext}").is_file():
            vi_path = root / "vi" / f"{stem}{ext}"
    if ir_path is None or vi_path is None:
        raise FileNotFoundError(f"Missing pair {stem} under {root}")
    ir = to_tensor(Image.open(ir_path).convert("L")).unsqueeze(0)
    vis = to_tensor(Image.open(vi_path).convert("RGB")).unsqueeze(0)
    return ir, vis


def annotate(im: Image.Image, rois) -> Image.Image:
    if not rois:
        return im
    out = im.copy()
    draw = ImageDraw.Draw(out)
    for roi in rois:
        x0, y0, x1, y1 = roi["box"]
        color = roi["color"]
        for i in range(3):
            draw.rectangle([x0 - i, y0 - i, x1 + i, y1 + i], outline=color)
    return out


def fuse_one(model, device, scene, cache_tag: str) -> Image.Image:
    root = DATA_ROOTS[scene["ds"]]
    outdir = FUSE_ROOT / cache_tag / scene["ds"]
    outdir.mkdir(parents=True, exist_ok=True)
    out = outdir / f"{scene['stem']}.png"
    if not out.is_file():
        ir, vis = load_pair(root, scene["stem"], scene["ext"])
        fused = fuse_batch(model, ir, vis, device, ufuser_call="named")
        save_tensor_as_image(fused[0], str(out))
    return Image.open(out).convert("RGB")


def resize_w(im: Image.Image, width: int) -> Image.Image:
    return im.resize((width, max(1, int(im.height * width / im.width))), Image.BICUBIC)


def header_row(col_w: int, n: int, gap: int) -> Image.Image:
    """Centered (a)/(b)/... column titles with true subscripts, once above the grid."""
    width = n * col_w + (n - 1) * gap
    canvas = Image.new("RGB", (width, LABEL_H), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    x = 0
    for i, name in enumerate(COL_NAMES[:n]):
        text = f"({chr(ord('a') + i)}) {name}"
        # Prefer a large readable size; only shrink if a label truly overflows the column.
        size = COL_TITLE_SIZE
        f = load_font(size)
        while size > COL_TITLE_SIZE_MIN:
            tw, _ = measure_label(draw, text, f, main_size=size)
            if tw <= col_w - 8:
                break
            size -= 1
            f = load_font(size)
        draw_label(
            draw,
            (x + col_w / 2, LABEL_H / 2),
            text,
            f,
            main_size=size,
            fill=(0, 0, 0),
            anchor="mm",
        )
        x += col_w + gap
    return canvas


def hstack_panels(panels: list[Image.Image], width: int) -> Image.Image:
    resized = [resize_w(p.convert("RGB"), width) for p in panels]
    h = max(p.height for p in resized)
    total_w = width * len(resized) + GAP * (len(resized) - 1)
    sheet = Image.new("RGB", (total_w, h), (255, 255, 255))
    x = 0
    for p in resized:
        sheet.paste(p, (x, (h - p.height) // 2))
        x += width + GAP
    return sheet


def _row_label_width(labels: list[str]) -> int:
    """Width fits the longest line in any row title (no clipping)."""
    f = load_font(ROW_TITLE_SIZE)
    draw = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    max_w = 0
    for text in labels:
        for line in text.split("\n"):
            bb = draw.textbbox((0, 0), line, font=f)
            max_w = max(max_w, bb[2] - bb[0])
    return int(max_w + ROW_TITLE_PAD)


def _row_label_strip(text: str, height: int, width: int) -> Image.Image:
    """Left-side row title; supports '\\n' for two-line labels."""
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    lines = text.split("\n")
    f = load_font(ROW_TITLE_SIZE)
    sizes = []
    for line in lines:
        bb = draw.textbbox((0, 0), line, font=f)
        sizes.append((bb[2] - bb[0], bb[3] - bb[1]))
    total_h = sum(h for _, h in sizes) + 6 * (len(lines) - 1)
    y = (height - total_h) / 2
    for line, (tw, th) in zip(lines, sizes):
        draw.text(((width - tw) / 2, y), line, fill=(0, 0, 0), font=f)
        y += th + 6
    return canvas


def stack_with_header(
    rows: list[Image.Image],
    row_labels: list[str] | None = None,
) -> Image.Image:
    """One centered lettered header, then image rows (optional left row titles)."""
    n = len(COL_NAMES)
    label_w = _row_label_width(row_labels) if row_labels else 0
    header = header_row(TARGET_W, n, GAP)
    if label_w:
        # blank corner above the row-label column
        corner = Image.new("RGB", (label_w, header.height), (255, 255, 255))
        headed = Image.new("RGB", (label_w + header.width, header.height), (255, 255, 255))
        headed.paste(corner, (0, 0))
        headed.paste(header, (label_w, 0))
        header = headed

    body = []
    for i, r in enumerate(rows):
        if row_labels:
            strip = _row_label_strip(row_labels[i], r.height, label_w)
            row = Image.new("RGB", (label_w + r.width, r.height), (255, 255, 255))
            row.paste(strip, (0, 0))
            row.paste(r, (label_w, 0))
            body.append(row)
        else:
            body.append(r)

    w = max(header.width, max(r.width for r in body))
    padded = []
    for r in [header, *body]:
        if r.width != w:
            canvas = Image.new("RGB", (w, r.height), (255, 255, 255))
            canvas.paste(r, (0, 0))
            r = canvas
        padded.append(r)
    height = sum(r.height for r in padded) + ROW_GAP * (len(padded) - 1)
    sheet = Image.new("RGB", (w, height), (255, 255, 255))
    y = 0
    for r in padded:
        sheet.paste(r, (0, y))
        y += r.height + ROW_GAP
    return sheet


def save_sheet(sheet: Image.Image, name: str) -> None:
    for out_dir in OUT_DIRS:
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / name
        sheet.save(path, quality=95)
        print("wrote", path)


def resolve_metafusion_ckpts(mapping: dict) -> dict:
    out = dict(mapping)
    if out.get("old_base") is None:
        hits = sorted((ROOT / "model").glob("*-bb-metafusion-img-qabf-base-*-best.pth"))
        out["old_base"] = str(hits[-1].relative_to(ROOT)) if hits else None
    if out.get("old_ours") is None:
        hits = sorted((ROOT / "model").glob("*-bb-metafusion-img-qabf-ours-*-best.pth"))
        out["old_ours"] = str(hits[-1].relative_to(ROOT)) if hits else None
    return out


def scene_panels(backbone: str, scene: dict, get_fused) -> list[Image.Image]:
    root = DATA_ROOTS[scene["ds"]]
    ir_img = Image.open(next((root / "ir").glob(f"{scene['stem']}.*"))).convert("RGB")
    vi_img = Image.open(next((root / "vi").glob(f"{scene['stem']}.*"))).convert("RGB")
    panels = [
        annotate(vi_img, scene.get("rois", [])),
        annotate(ir_img, scene.get("rois", [])),
    ]
    for pt in POINT_ORDER:
        panels.append(annotate(get_fused(pt), scene.get("rois", [])))
    return panels


def compose_scene(backbone: str, scene: dict, get_fused) -> None:
    row = hstack_panels(scene_panels(backbone, scene, get_fused), TARGET_W)
    save_sheet(stack_with_header([row]), f"{backbone}_{scene['out']}")


def build_paper_composites() -> None:
    """Multi-row sheets with a single centered (a)–(f) header."""
    scene_by_stem = {s["stem"]: s for s in SCENES}

    def panels_for(backbone: str, stem: str) -> list[Image.Image]:
        scene = scene_by_stem[stem]

        def get_fused(pt, _scene=scene, _bb=backbone):
            cached = FUSE_ROOT / f"{_bb}_{pt}" / _scene["ds"] / f"{_scene['stem']}.png"
            if not cached.is_file():
                raise FileNotFoundError(cached)
            return Image.open(cached).convert("RGB")

        return scene_panels(backbone, scene, get_fused)

    # ReCoNet / MetaFusion × washout(00357D) + halo(00931N)
    rows = [
        hstack_panels(panels_for("reconet", "00357D"), TARGET_W),
        hstack_panels(panels_for("reconet", "00931N"), TARGET_W),
        hstack_panels(panels_for("metafusion", "00357D"), TARGET_W),
        hstack_panels(panels_for("metafusion", "00931N"), TARGET_W),
    ]
    row_labels = [
        "ReCoNet\nwashout",
        "ReCoNet\nhalo",
        "MetaFusion\nwashout",
        "MetaFusion\nhalo",
    ]
    save_sheet(stack_with_header(rows, row_labels), "reconet_metafusion_fourpt_msrs.png")

    # Transfer: one sheet per dataset, ReCoNet / MetaFusion stacked
    transfer = [
        ("00043", "reconet_metafusion_fourpt_fmb.png"),
        ("00725", "reconet_metafusion_fourpt_m3fd.png"),
        ("31", "reconet_metafusion_fourpt_road.png"),
        ("12", "reconet_metafusion_fourpt_llvip.png"),
    ]
    bb_labels = ["ReCoNet", "MetaFusion"]
    for stem, out_name in transfer:
        rows = [
            hstack_panels(panels_for("reconet", stem), TARGET_W),
            hstack_panels(panels_for("metafusion", stem), TARGET_W),
        ]
        save_sheet(stack_with_header(rows, bb_labels), out_name)


def build_backbone(backbone: str, device: torch.device, from_cache: bool = False):
    mapping = dict(CKPTS[backbone])
    if backbone == "metafusion":
        mapping = resolve_metafusion_ckpts(mapping)
    missing = [k for k in POINT_ORDER if not mapping.get(k)]
    if missing and not from_cache:
        raise FileNotFoundError(f"{backbone} missing ckpts for {missing}")

    models = {}
    if not from_cache:
        for pt in POINT_ORDER:
            ckpt = ROOT / mapping[pt]
            print(f"load {backbone}/{pt}: {ckpt}")
            models[pt] = load_model(str(ckpt), device, backbone="auto")

    for scene in SCENES:
        def get_fused(pt, _scene=scene):
            tag = f"{backbone}_{pt}"
            cached = FUSE_ROOT / tag / _scene["ds"] / f"{_scene['stem']}.png"
            if from_cache:
                if not cached.is_file():
                    raise FileNotFoundError(cached)
                return Image.open(cached).convert("RGB")
            return fuse_one(models[pt], device, _scene, tag)

        compose_scene(backbone, scene, get_fused)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", nargs="+", default=["ufuser"],
                    choices=["ufuser", "reconet", "metafusion", "all"])
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--from-cache", action="store_true",
                    help="Rebuild labeled sheets from cached fused images only")
    ap.add_argument("--composites-only", action="store_true",
                    help="Only rebuild multi-row paper composites from cache")
    args = ap.parse_args()
    if args.composites_only:
        build_paper_composites()
        return
    bbs = ["ufuser", "reconet", "metafusion"] if "all" in args.backbone else args.backbone
    device = torch.device("cpu" if args.from_cache else ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        torch.cuda.set_device(int(args.gpu))
    for bb in bbs:
        build_backbone(bb, device, from_cache=args.from_cache)
    if set(bbs) >= {"reconet", "metafusion"} or "all" in args.backbone:
        build_paper_composites()


if __name__ == "__main__":
    main()
