"""YOLOv5 visualize four recipes + EMMA on fixed MSRS detect scenes."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fig_text import draw_label, load_font  # noqa: E402

PY = "/home/ykx/micromamba/envs/reconet/bin/python"
YOLO = Path("/home/ykx/yolov5")
WEIGHTS = YOLO / "yolov5s.pt"
OUT_FIG = ROOT / "supp" / "figures"
OUT_FIG2 = ROOT / "supp" / "Figures"
VIS_ROOT = ROOT / "results" / "MSRS_detect_vis"

SCENES = ["1252", "1195", "1482"]
METHODS = [
    ("emma", Path("/data/ykx/sota/MSRS_detect/emma"), "EMMA"),
    ("qabf-base", ROOT / "results" / "MSRS_detect" / "qabf-base", "Base_Q"),
    ("h1w0p5", ROOT / "results" / "MSRS_detect" / "h1w0p5", "Ours_Q"),
    ("ufuser-200-base", ROOT / "results" / "MSRS_detect" / "ufuser-200-base", "Base_U"),
    ("ufuser-200-pull1", ROOT / "results" / "MSRS_detect" / "ufuser-200-pull1", "Ours_U"),
]


def run_detect(tag: str, src_dir: Path):
    out = VIS_ROOT / tag
    # skip if all scenes exist
    if all((out / f"{s}.png").is_file() for s in SCENES):
        print("skip detect", tag)
        return out
    tmp = VIS_ROOT / f"_tmp_{tag}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    for s in SCENES:
        src = src_dir / f"{s}.png"
        if not src.is_file():
            raise FileNotFoundError(src)
        shutil.copy(src, tmp / f"{s}.png")
    cmd = [
        PY,
        str(YOLO / "detect.py"),
        "--weights",
        str(WEIGHTS),
        "--source",
        str(tmp),
        "--img",
        "640",
        "--conf",
        "0.25",
        "--device",
        "0",
        "--project",
        str(VIS_ROOT),
        "--name",
        tag,
        "--exist-ok",
        "--save-txt",
        "--nosave",  # we'll save ourselves? actually need saved images
    ]
    # remove nosave - we need images
    cmd = [c for c in cmd if c != "--nosave"]
    print(">>", " ".join(cmd))
    subprocess.check_call(cmd, cwd=str(YOLO))
    # detect.py writes to VIS_ROOT/tag/
    return VIS_ROOT / tag


def panel(scene: str):
    imgs = []
    labels = []
    for tag, _, lab in METHODS:
        path = VIS_ROOT / tag / f"{scene}.png"
        if not path.is_file():
            # yolo sometimes keeps original name
            hits = list((VIS_ROOT / tag).glob(f"{scene}.*"))
            if not hits:
                raise FileNotFoundError(path)
            path = hits[0]
        imgs.append(Image.open(path).convert("RGB"))
        labels.append(lab)
    # resize to common height
    h = min(im.height for im in imgs)
    resized = []
    for im in imgs:
        w = int(im.width * h / im.height)
        resized.append(im.resize((w, h), Image.BICUBIC))
    gap = 0
    label_h = 36
    total_w = sum(im.width for im in resized) + gap * (len(resized) - 1)
    sheet = Image.new("RGB", (total_w, h + label_h), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    f = load_font(22)
    x = 0
    for im, lab in zip(resized, labels):
        draw_label(
            draw,
            (x + im.width / 2, label_h / 2),
            lab,
            f,
            main_size=22,
            fill=(0, 0, 0),
            anchor="mm",
        )
        sheet.paste(im, (x, label_h))
        x += im.width + gap
    for out_dir in (OUT_FIG, OUT_FIG2):
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"msrs_detect_{scene}.jpg"
        sheet.save(path, quality=92)
        print("wrote", path)


def main():
    VIS_ROOT.mkdir(parents=True, exist_ok=True)
    # EMMA already visualized under sota; copy
    emma_vis = Path("/data/ykx/sota/MSRS_detect_vis/emma")
    dst = VIS_ROOT / "emma"
    dst.mkdir(parents=True, exist_ok=True)
    for s in SCENES:
        src = emma_vis / f"{s}.png"
        if src.is_file():
            shutil.copy(src, dst / f"{s}.png")
        else:
            run_detect("emma", Path("/data/ykx/sota/MSRS_detect/emma"))
            break
    for tag, src, _ in METHODS:
        if tag == "emma":
            continue
        run_detect(tag, src)
    for s in SCENES:
        panel(s)


if __name__ == "__main__":
    main()
