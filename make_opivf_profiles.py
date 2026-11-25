"""Rebuild OpIVF halo transect profiles to match OpIVF_27 panel set."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from config import EVAL_DATASETS, ROOT
from make_dataset_cmp_figs import (
    FOURPT_ROOT,
    METHODS,
    RECIPE_CACHE_TAGS,
    RECIPE_ORDER,
    SOTA,
)

ROOT_DATA = dict(EVAL_DATASETS)["OpIVF"]
STEM = "27"
OUT_DIRS = [ROOT / "supp" / "figures", ROOT / "supp" / "Figures"]

# Keep in sync with make_dataset_cmp_figs OpIVF scene "lines"
LINES = [
    ("27_profile_01.png", 117, 48, 148),  # yellow / upper halo
    ("27_profile_02.png", 127, 58, 198),  # green / lower halo
]

COLORS = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
    "#aec7e8", "#ffbb78", "#98df8a", "#ff9896", "#c5b0d5",
    "#c49c94", "#f7b6d2", "#c7c7c7", "#dbdb8d", "#9edae5",
]


def to_gray(im: Image.Image) -> np.ndarray:
    arr = np.asarray(im.convert("RGB"), dtype=np.float32)
    return 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]


def load_rgb(path: Path, size) -> Image.Image:
    im = Image.open(path).convert("RGB")
    if im.size != size:
        im = im.resize(size, Image.BICUBIC)
    return im


def resolve_sota(key: str) -> Path:
    folder = SOTA / "OpIVF" / key
    for ext in (".png", ".jpg", ".jpeg"):
        p = folder / f"{STEM}{ext}"
        if p.is_file():
            return p
    hits = list(folder.glob(f"{STEM}.*"))
    if not hits:
        raise FileNotFoundError(folder / STEM)
    return hits[0]


def profile(gray: np.ndarray, y: int, x0: int, x1: int) -> np.ndarray:
    y = int(np.clip(y, 0, gray.shape[0] - 1))
    x0 = int(np.clip(x0, 0, gray.shape[1] - 1))
    x1 = int(np.clip(x1, 0, gray.shape[1] - 1))
    if x1 < x0:
        x0, x1 = x1, x0
    return gray[y, x0 : x1 + 1]


def main() -> None:
    ir_p = next((ROOT_DATA / "ir").glob(f"{STEM}.*"))
    vi_p = next((ROOT_DATA / "vi").glob(f"{STEM}.*"))
    size = Image.open(vi_p).size

    panels: list[tuple[str, np.ndarray]] = [
        ("IR", to_gray(load_rgb(ir_p, size))),
        ("VIS", to_gray(load_rgb(vi_p, size))),
    ]
    for lab, key in METHODS:
        panels.append((lab, to_gray(load_rgb(resolve_sota(key), size))))
    for lab in RECIPE_ORDER:
        tag = RECIPE_CACHE_TAGS[lab]
        p = FOURPT_ROOT / tag / "OpIVF" / f"{STEM}.png"
        if not p.is_file():
            raise FileNotFoundError(p)
        panels.append((lab, to_gray(load_rgb(p, size))))

    n = len(panels)
    ncols = 5
    nrows = (n + ncols - 1) // ncols

    for out_name, y, x0, x1 in LINES:
        fig, axes = plt.subplots(nrows, ncols, figsize=(14, 2.2 * nrows), sharey=True)
        axes = np.atleast_2d(axes)
        xs = np.arange(x1 - x0 + 1)
        for i, (lab, gray) in enumerate(panels):
            r, c = divmod(i, ncols)
            ax = axes[r, c]
            curve = profile(gray, y, x0, x1)
            ax.plot(xs, curve, color=COLORS[i % len(COLORS)], lw=1.4)
            ax.set_title(lab, fontsize=11, color=COLORS[i % len(COLORS)], pad=2)
            ax.set_xlim(0, len(xs) - 1)
            ax.set_ylim(150, 260)
            ax.grid(True, alpha=0.25, lw=0.5)
            ax.tick_params(labelsize=8)
        for j in range(n, nrows * ncols):
            r, c = divmod(j, ncols)
            axes[r, c].axis("off")
        fig.tight_layout(pad=0.6)
        for d in OUT_DIRS:
            d.mkdir(parents=True, exist_ok=True)
            path = d / out_name
            fig.savefig(path, dpi=160, bbox_inches="tight")
            print("wrote", path)
        plt.close(fig)


if __name__ == "__main__":
    main()
