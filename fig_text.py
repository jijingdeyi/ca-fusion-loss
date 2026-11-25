"""PIL helpers for paper figure labels with true subscripts (Base_Q → Base₊Q)."""
from __future__ import annotations

import re

from PIL import ImageDraw, ImageFont

_PART = re.compile(r"_\{([^}]+)\}|_([A-Za-z0-9]+)|([^_]+)")


def parse_label(text: str) -> list[tuple[str, str]]:
    """Split label into ('main'|'sub', text). `_Q` / `_{Q}` become subscripts."""
    parts: list[tuple[str, str]] = []
    for m in _PART.finditer(text):
        if m.group(1) is not None:
            parts.append(("sub", m.group(1)))
        elif m.group(2) is not None:
            parts.append(("sub", m.group(2)))
        else:
            parts.append(("main", m.group(3)))
    return parts or [("main", text)]


def load_font(size: int, bold: bool = True) -> ImageFont.ImageFont:
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/{name}", size)
    except OSError:
        return ImageFont.load_default()


def _sub_font(font_main: ImageFont.ImageFont, main_size: int | None) -> ImageFont.ImageFont:
    size = main_size if main_size is not None else getattr(font_main, "size", 18)
    sub_size = max(9, int(round(float(size) * 0.72)))
    try:
        return ImageFont.truetype(font_main.path, sub_size)  # type: ignore[attr-defined]
    except Exception:
        return load_font(sub_size)


def measure_label(
    draw: ImageDraw.ImageDraw,
    text: str,
    font_main: ImageFont.ImageFont,
    font_sub: ImageFont.ImageFont | None = None,
    main_size: int | None = None,
) -> tuple[float, float]:
    fs = font_sub or _sub_font(font_main, main_size)
    width = 0.0
    height = 0.0
    for kind, s in parse_label(text):
        f = fs if kind == "sub" else font_main
        bb = draw.textbbox((0, 0), s, font=f)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        width += tw
        height = max(height, th + (3 if kind == "sub" else 0))
    return width, height


def draw_label(
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float],
    text: str,
    font_main: ImageFont.ImageFont,
    *,
    font_sub: ImageFont.ImageFont | None = None,
    main_size: int | None = None,
    fill=(0, 0, 0),
    outline=None,
    anchor: str = "lt",
) -> tuple[float, float]:
    """Draw label with `_Q`-style subscripts.

    anchor: ``lt`` (default), ``mt`` (top-centered), ``mm`` (centered).
    outline: RGB tuple drawn as a 1px halo (for overlays on imagery).
    """
    fs = font_sub or _sub_font(font_main, main_size)
    parts = parse_label(text)
    widths: list[float] = []
    heights: list[float] = []
    fonts: list[ImageFont.ImageFont] = []
    for kind, s in parts:
        f = fs if kind == "sub" else font_main
        bb = draw.textbbox((0, 0), s, font=f)
        widths.append(bb[2] - bb[0])
        heights.append(bb[3] - bb[1])
        fonts.append(f)
    total_w = sum(widths)
    total_h = max((h + (3 if p[0] == "sub" else 0)) for p, h in zip(parts, heights))

    ax, ay = xy
    if anchor in ("mt", "mm", "mb", "ct", "cm", "cb"):
        ax -= total_w / 2
    if anchor in ("mm", "cm", "lm", "rm"):
        ay -= total_h / 2
    elif anchor in ("mb", "cb", "lb", "rb"):
        ay -= total_h

    x = ax
    for (kind, s), f, tw, th in zip(parts, fonts, widths, heights):
        # Drop subscripts below the main baseline.
        dy = (total_h - th) * (0.62 if kind == "sub" else 0.12)
        px, py = x, ay + dy
        if outline is not None:
            for dx, oy in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1)):
                draw.text((px + dx, py + oy), s, font=f, fill=outline)
        draw.text((px, py), s, font=f, fill=fill)
        x += tw
    return total_w, total_h
