"""All text goes through Pillow and the TTFs in `assets/fonts/` (spec 9.2)."""

from functools import cache, lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from doorwatch import paths
from doorwatch.render.theme import RGB

SANS = "Inter"
MONO = "JetBrainsMono"

Font = ImageFont.FreeTypeFont


@cache
def load_font(family: str, weight: str, px: int) -> Font:
    return ImageFont.truetype(str(paths.fonts_dir() / f"{family}-{weight}.ttf"), px)


def measure(text: str, font: Font) -> tuple[int, int]:
    """Width and height of the inked text in pixels."""
    left, top, right, bottom = font.getbbox(text, anchor="ls")
    return int(np.ceil(right - left)), int(np.ceil(bottom - top))


def fit_font(text: str, family: str, weight: str, max_px: int, min_px: int, max_width: int) -> Font:
    """The largest font from `max_px` down whose text fits `max_width`, else the `min_px` one."""
    for px in range(max_px, min_px, -1):
        font = load_font(family, weight, px)
        if measure(text, font)[0] <= max_width:
            return font
    return load_font(family, weight, min_px)


def draw_text(
    image: Image.Image,
    xy: tuple[float, float],
    text: str,
    font: Font,
    fill: RGB,
    anchor: str = "la",
) -> None:
    ImageDraw.Draw(image).text(xy, text, font=font, fill=fill, anchor=anchor)


@lru_cache(maxsize=1024)
def _sprite(text: str, font: Font, fill: RGB) -> tuple[np.ndarray, int, int]:
    """RGBA pixels of the text and their offset from the baseline origin."""
    left, top, right, bottom = (int(v) for v in font.getbbox(text, anchor="ls"))
    left, top, right, bottom = left - 1, top - 1, right + 2, bottom + 2
    image = Image.new("RGBA", (right - left, bottom - top), (*fill, 0))
    ImageDraw.Draw(image).text((-left, -top), text, font=font, fill=(*fill, 255), anchor="ls")
    return np.array(image), left, top


@lru_cache(maxsize=256)
def cap_height(font: Font) -> int:
    return int(-font.getbbox("H", anchor="ls")[1])


def blit_text(
    canvas: np.ndarray,
    xy: tuple[float, float],
    text: str,
    font: Font,
    fill: RGB,
    anchor: str = "lm",
    opacity: float = 1.0,
) -> None:
    """Blit cached text onto an RGB array.

    `anchor` is horizontal (l, m, r) then vertical: `m` centres on the capital height, so strings
    with descenders or rings share a baseline; `s` is the baseline itself.
    """
    if not text or opacity <= 0:
        return
    sprite, left, top = _sprite(text, font, fill)
    x, y = xy
    if anchor[0] != "l":
        width = font.getlength(text)
        x -= width / 2 if anchor[0] == "m" else width
    if anchor[1] == "m":
        y += cap_height(font) / 2
    x0, y0 = round(x) + left, round(y) + top
    h, w = sprite.shape[:2]
    cx0, cy0 = max(x0, 0), max(y0, 0)
    cx1, cy1 = min(x0 + w, canvas.shape[1]), min(y0 + h, canvas.shape[0])
    if cx0 >= cx1 or cy0 >= cy1:
        return
    part = sprite[cy0 - y0 : cy1 - y0, cx0 - x0 : cx1 - x0]
    alpha = part[..., 3:].astype(np.uint16)
    if opacity < 1:
        alpha = (alpha * round(opacity * 255)) // 255
    target = canvas[cy0:cy1, cx0:cx1]
    target[:] = (target * (255 - alpha) + part[..., :3] * alpha + 127) // 255
