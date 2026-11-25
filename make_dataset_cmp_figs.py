"""Rebuild per-dataset qualitative comparison grids with four U-fuser recipes."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision import transforms

from config import EVAL_DATASETS, ROOT
from test_robust import fuse_batch, load_model, save_tensor_as_image

SOTA = Path("/data/ykx/sota")
OUT_DIRS = [
    ROOT / "supp" / "Figures",
    ROOT / "supp" / "figures",
]
# Prefer four-point caches (Base_Q / Ours_Q / Base_U / Ours_U); fall back to fuse.
FOURPT_ROOT = ROOT / "results" / "cmp_visual" / "four_points"
FUSE_ROOT = ROOT / "results" / "cmp_visual" / "qual_main"
RECIPE_CKPTS = {
    "Base_Q": ROOT / "model" / "20260930-155134-abl-h0-w0-0.729375-best.pth",
    "Ours_Q": ROOT / "model" / "20260925-155026-grid-h1-w0p5-0.730767-best.pth",
    "Base_U": ROOT / "model" / "20261121-143323-bb-ufuser-base-loss-last.pth",
    "Ours_U": ROOT / "model" / "20261121-143323-bb-ufuser-pull1-last.pth",
}
RECIPE_CACHE_TAGS = {
    "Base_Q": "ufuser_old_base",
    "Ours_Q": "ufuser_old_ours",
    "Base_U": "ufuser_new_base",
    "Ours_U": "ufuser_new_ours",
}
RECIPE_ORDER = ["Base_Q", "Ours_Q", "Base_U", "Ours_U"]

# Method order matches the existing paper figures (SAGE omitted).
METHODS = [
    ("didfuse", "didfuse"),
    ("rfnnest", "rfnnest"),
    ("mfeif", "mfeif"),
    ("sdnet", "sdnet"),
    ("piafusion", "piafusion"),
    ("reconet", "reconet"),
    ("swinfusion", "swinfusion"),
    ("tardal", "tardal"),
    ("cddfuse", "cddfuse"),
    ("lrrnet", "lrrnet"),
    ("metafusion", "metafusion"),
    ("segmif", "segmif"),
    ("emma", "emma"),
    ("gifnet", "gifnet"),
]

# annotations use original IR/VIS pixel coordinates
SCENES = [
    {
        "out": "00111D_cmp.jpg",
        "ds": "MSRS",
        "stem": "00111D",
        "ext": ".png",
        "rois": [{"color": (255, 220, 0), "box": (118, 188, 200, 270), "zoom": "br"}],
    },
    {
        "out": "00931N_cmp.jpg",
        "ds": "MSRS",
        "stem": "00931N",
        "ext": ".png",
        # box only (no inset zoom): halo cars + sidewalk pedestrian
        "rois": [
            {"color": (255, 220, 0), "box": (254, 192, 481, 292)},
            {"color": (0, 220, 0), "box": (560, 200, 630, 360)},
        ],
    },
    {
        "out": "FMB_00043_cmp.jpg",
        "ds": "FMB",
        "stem": "00043",
        "ext": ".png",
        "rois": [],
    },
    {
        "out": "M3FD_00725_cmp.jpg",
        "ds": "M3FD",
        "stem": "00725",
        "ext": ".png",
        "rois": [],
    },
    {
        "out": "road_31_cmp.png",
        "ds": "RoadScene",
        "stem": "31",
        "ext": ".jpg",
        "rois": [],
    },
    {
        "out": "llvip_12_cmp.jpg",
        "ds": "LLVIP",
        "stem": "12",
        "ext": ".jpg",
        "rois": [
            {"color": (255, 220, 0), "box": (338, 887, 425, 971), "zoom": "br"},
            {"color": (0, 220, 0), "box": (582, 622, 653, 729), "zoom": "tr"},
        ],
    },
    {
        "out": "OpIVF_27.jpg",
        "ds": "OpIVF",
        "stem": "27",
        "ext": ".png",
        "rois": [],
        # halo transects: Base_U near-saturated / flatter; Ours_U clearly lower
        "lines": [
            {"color": (255, 220, 0), "y": 117, "x0": 48, "x1": 148},
            {"color": (0, 220, 0), "y": 127, "x0": 58, "x1": 198},
        ],
    },
]

DATA_ROOTS = {name: path for name, path in EVAL_DATASETS}
NCOLS = 5
GAP = 6
LABEL_COLOR = (255, 220, 0)
BOX_WIDTH = 3
ZOOM_BORDER = 4
ZOOM_FRAC = 0.28  # zoom tile side relative to panel width

to_tensor = transforms.ToTensor()


def font(size: int):
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            pass
    return ImageFont.load_default()


def find_source(root: Path, stem: str, prefer_ext: str) -> Path:
    for sub in ("ir", "vi"):
        pass
    for ext in (prefer_ext, ".png", ".jpg", ".jpeg", ".bmp"):
        p = root / "ir" / f"{stem}{ext}"
        if p.is_file():
            return p
    raise FileNotFoundError(f"IR missing for {stem} under {root}")


def load_pair(root: Path, stem: str, prefer_ext: str):
    ir_path = None
    vi_path = None
    for ext in (prefer_ext, ".png", ".jpg", ".jpeg", ".bmp"):
        if ir_path is None and (root / "ir" / f"{stem}{ext}").is_file():
            ir_path = root / "ir" / f"{stem}{ext}"
        if vi_path is None and (root / "vi" / f"{stem}{ext}").is_file():
            vi_path = root / "vi" / f"{stem}{ext}"
    if ir_path is None or vi_path is None:
        raise FileNotFoundError(f"Missing pair {stem} under {root}")
    ir = to_tensor(Image.open(ir_path).convert("L")).unsqueeze(0)
    vis = to_tensor(Image.open(vi_path).convert("RGB")).unsqueeze(0)
    return ir, vis, ir_path, vi_path


def resolve_recipe(scene, label: str) -> Path:
    """Return a fused image for one of Base_Q / Ours_Q / Base_U / Ours_U."""
    tag = RECIPE_CACHE_TAGS[label]
    fourpt = FOURPT_ROOT / tag / scene["ds"] / f"{scene['stem']}.png"
    if fourpt.is_file():
        return fourpt
    # legacy qual_main names
    legacy = {
        "Base_U": FUSE_ROOT / "base" / scene["ds"] / f"{scene['stem']}.png",
        "Ours_U": FUSE_ROOT / "ours" / scene["ds"] / f"{scene['stem']}.png",
    }.get(label)
    if legacy is not None and legacy.is_file():
        return legacy
    raise FileNotFoundError(f"missing fused {label} for {scene['ds']}/{scene['stem']}")


def fuse_recipe(model, device, scene, label: str) -> Path:
    outdir = FUSE_ROOT / label / scene["ds"]
    outdir.mkdir(parents=True, exist_ok=True)
    out = outdir / f"{scene['stem']}.png"
    if out.is_file():
        return out
    root = DATA_ROOTS[scene["ds"]]
    ir, vis, _, _ = load_pair(root, scene["stem"], scene["ext"])
    fused = fuse_batch(model, ir, vis, device, ufuser_call="named")
    save_tensor_as_image(fused[0], str(out))
    print("fused", label, out)
    return out


def open_rgb(path: Path, size=None) -> Image.Image:
    im = Image.open(path).convert("RGB")
    if size is not None and im.size != size:
        im = im.resize(size, Image.BICUBIC)
    return im


def resolve_method(ds: str, stem: str, method: str, prefer_ext: str) -> Path:
    folder = SOTA / ds / method
    for ext in (prefer_ext, ".png", ".jpg", ".jpeg"):
        p = folder / f"{stem}{ext}"
        if p.is_file():
            return p
    hits = list(folder.glob(f"{stem}.*"))
    if hits:
        return hits[0]
    raise FileNotFoundError(f"{folder}/{stem}.*")


def _zoom_keep_aspect(crop: Image.Image, max_side: int) -> Image.Image:
    """Enlarge crop with longest side = max_side; never force a square."""
    cw, ch = crop.size
    if cw <= 0 or ch <= 0:
        return crop
    if cw >= ch:
        nw = max_side
        nh = max(1, int(round(ch * max_side / cw)))
    else:
        nh = max_side
        nw = max(1, int(round(cw * max_side / ch)))
    return crop.resize((nw, nh), Image.BICUBIC)


def annotate(im: Image.Image, rois, lines=None) -> Image.Image:
    out = im.copy()
    draw = ImageDraw.Draw(out)
    W, H = out.size
    zooms = []
    for roi in rois:
        x0, y0, x1, y1 = roi["box"]
        color = roi["color"]
        for i in range(BOX_WIDTH):
            draw.rectangle([x0 - i, y0 - i, x1 + i, y1 + i], outline=color)
        corner = roi.get("zoom")
        if not corner:
            continue
        crop = im.crop((x0, y0, x1, y1))
        max_side = max(48, int(W * ZOOM_FRAC))
        zoom = _zoom_keep_aspect(crop, max_side)
        bordered = Image.new(
            "RGB",
            (zoom.width + 2 * ZOOM_BORDER, zoom.height + 2 * ZOOM_BORDER),
            color,
        )
        bordered.paste(zoom, (ZOOM_BORDER, ZOOM_BORDER))
        zooms.append((corner, bordered, color))

    # place zooms (only when roi requests a corner via "zoom")
    placed = []
    for corner, bordered, color in zooms:
        bw, bh = bordered.size
        if corner == "br":
            px, py = W - bw - 4, H - bh - 4
        elif corner == "bl":
            px, py = 4, H - bh - 4
        elif corner == "tr":
            px, py = W - bw - 4, 4
        else:
            px, py = 4, 4
        # avoid overlap with previously placed
        for qx, qy, qw, qh in placed:
            if not (px + bw < qx or px > qx + qw or py + bh < qy or py > qy + qh):
                if corner.endswith("r"):
                    px = max(4, qx - bw - 6)
                else:
                    px = min(W - bw - 4, qx + qw + 6)
        out.paste(bordered, (px, py))
        placed.append((px, py, bw, bh))

    if lines:
        for ln in lines:
            draw.line(
                [(ln["x0"], ln["y"]), (ln["x1"], ln["y"])],
                fill=ln["color"],
                width=2,
            )
    return out


def label_panel(im: Image.Image, text: str) -> Image.Image:
    out = im.copy()
    draw = ImageDraw.Draw(out)
    f = font(max(18, im.width // 28))
    # yellow text with dark outline for readability
    x, y = 8, 6
    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1)):
        draw.text((x + dx, y + dy), text, font=f, fill=(0, 0, 0))
    draw.text((x, y), text, font=f, fill=LABEL_COLOR)
    return out


def collage(panels: list[tuple[str, Image.Image]], out_path: Path) -> None:
    # resize all to the first panel's size (IR native after annotate)
    base_w, base_h = panels[0][1].size
    # keep a readable panel width
    target_w = min(640, base_w)
    if base_w != target_w:
        scale = target_w / base_w
        target_h = int(base_h * scale)
        sized = []
        for name, im in panels:
            sized.append((name, im.resize((target_w, target_h), Image.BICUBIC)))
        panels = sized
        base_w, base_h = target_w, target_h

    n = len(panels)
    nrows = (n + NCOLS - 1) // NCOLS
    canvas_w = NCOLS * base_w + (NCOLS - 1) * GAP
    canvas_h = nrows * base_h + (nrows - 1) * GAP
    canvas = Image.new("RGB", (canvas_w, canvas_h), (0, 0, 0))
    for i, (name, im) in enumerate(panels):
        r, c = divmod(i, NCOLS)
        x = c * (base_w + GAP)
        y = r * (base_h + GAP)
        canvas.paste(label_panel(im, name), (x, y))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix.lower() in {".jpg", ".jpeg"}:
        canvas.save(out_path, quality=95, subsampling=0)
    else:
        canvas.save(out_path)
    print("wrote", out_path, canvas.size)


def build_scene(scene) -> None:
    root = DATA_ROOTS[scene["ds"]]
    ir_path = find_source(root, scene["stem"], scene["ext"])
    # matching vi
    _, _, _, vi_path = load_pair(root, scene["stem"], scene["ext"])
    # use VIS size as canvas size for all (color panels); IR converted to RGB
    vis0 = open_rgb(vi_path)
    size = vis0.size
    ir_im = open_rgb(ir_path, size)
    vis_im = vis0

    rois = scene.get("rois", [])
    lines = scene.get("lines")

    panels: list[tuple[str, Image.Image]] = [
        ("IR", annotate(ir_im, rois, lines)),
        ("VIS", annotate(vis_im, rois, lines)),
    ]
    for label, key in METHODS:
        p = resolve_method(scene["ds"], scene["stem"], key, scene["ext"])
        panels.append((label, annotate(open_rgb(p, size), rois, lines)))

    for label in RECIPE_ORDER:
        p = resolve_recipe(scene, label)
        panels.append((label, annotate(open_rgb(p, size), rois, lines)))

    for out_dir in OUT_DIRS:
        collage(panels, out_dir / scene["out"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--from-cache", action="store_true",
                    help="Only rebuild collages; do not run fusion")
    ap.add_argument("--stem", nargs="*", default=None,
                    help="Optional scene stem filter, e.g. 00931N")
    args = ap.parse_args()

    scenes = SCENES
    if args.stem:
        want = set(args.stem)
        scenes = [s for s in SCENES if s["stem"] in want]
        if not scenes:
            raise SystemExit(f"no scenes match {args.stem}")

    if not args.from_cache:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print("device", device)
        for label, ckpt in RECIPE_CKPTS.items():
            if not ckpt.is_file():
                raise SystemExit(f"missing checkpoint {ckpt}")
            # skip fuse if four-point cache already covers every scene
            missing = [s for s in scenes if not (
                FOURPT_ROOT / RECIPE_CACHE_TAGS[label] / s["ds"] / f"{s['stem']}.png"
            ).is_file()]
            if not missing:
                print(f"cache hit {label}")
                continue
            model = load_model(str(ckpt), device, backbone="auto")
            for scene in missing:
                fuse_recipe(model, device, scene, label)
            del model
            torch.cuda.empty_cache()

    for scene in scenes:
        build_scene(scene)
    print("done")


if __name__ == "__main__":
    main()
