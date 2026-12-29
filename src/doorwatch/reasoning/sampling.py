"""Which frames a window looks at, and the images the model gets from them."""

import io
import math
from collections.abc import Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from doorwatch import paths
from doorwatch.config import ReasonerConfig
from doorwatch.schemas import CueName, Person

_GAP_PX = 4
_DARK = (16, 16, 16)
_EPS = 1e-6

_CUE_PHRASES: dict[CueName, str] = {  # the order here is the order in the hint line
    CueName.IN_ENTRY_ZONE: "someone is at the entrance",
    CueName.DWELL: "someone has stayed at the entrance for a while",
    CueName.CROUCHING: "someone is crouching",
    CueName.ARM_RAISED: "someone has an arm raised",
    CueName.STRIKE_MOTION: "a fast hitting or kicking motion",
    CueName.REPEATED_STRIKES: "repeated fast hitting or kicking motions",
    CueName.LOOKING_AROUND: "someone keeps looking around",
    CueName.SNEAKING_GAIT: "someone moves in a crouch",
    CueName.HANDS_AT_LOCK: "hands at the lock",
    CueName.LEFT_THROUGH_ENTRY: "someone left the view at the entrance",
    CueName.MOTION_NO_PERSON: "motion in the picture but no person was found",
}


def sample_times(t_start: float, t_end: float, n: int) -> list[float]:
    """`n` times evenly spaced from `t_start` to `t_end` inclusive, oldest first."""
    if n == 1:
        return [t_end]
    step = (t_end - t_start) / (n - 1)
    return [t_start + i * step for i in range(n - 1)] + [t_end]


def sample_frame_idxs(t_start: float, t_end: float, n: int, fps: float, n_frames: int) -> list[int]:
    """The frame current at each sample time, so never one after `t_end`. No duplicates."""
    idxs = (
        min(max(math.floor(t * fps + _EPS), 0), n_frames - 1)
        for t in sample_times(t_start, t_end, n)
    )
    return list(dict.fromkeys(idxs))


def crop_box(
    persons_per_frame: Sequence[Sequence[Person]],
    frame_w: int,
    frame_h: int,
    small_person_frac: float,
    crop_expand: float,
) -> tuple[int, int, int, int] | None:
    """One crop around everybody in the window, or `None` if nobody is there or they are big."""
    boxes = [person.box_xyxy for persons in persons_per_frame for person in persons]
    if not boxes or max(y1 - y0 for _, y0, _, y1 in boxes) >= small_person_frac * frame_h:
        return None
    left = max(min(box[0] for box in boxes), 0.0)
    top = max(min(box[1] for box in boxes), 0.0)
    right = min(max(box[2] for box in boxes), float(frame_w))
    bottom = min(max(box[3] for box in boxes), float(frame_h))
    aspect = frame_w / frame_h
    width = max(right - left, (bottom - top) * aspect) * crop_expand
    w = min(max(math.ceil(width), 1), frame_w)
    h = min(max(round(w / aspect), 1), frame_h)
    x0 = min(max(round((left + right - w) / 2), 0), frame_w - w)
    y0 = min(max(round((top + bottom - h) / 2), 0), frame_h - h)
    return x0, y0, x0 + w, y0 + h


def _tile(
    frame: np.ndarray,
    long_side_px: int,
    crop: tuple[int, int, int, int] | None,
    number: int,
) -> Image.Image:
    image = Image.fromarray(frame)
    if crop is not None:
        image = image.crop(crop)
    image.thumbnail((long_side_px, long_side_px), Image.Resampling.LANCZOS)  # never upscales

    size = max(14, min(image.size) // 12)
    font = ImageFont.truetype(str(paths.fonts_dir() / "JetBrainsMono-Bold.ttf"), size)
    draw = ImageDraw.Draw(image)
    pad = size // 4
    text = str(number)
    _, _, text_w, text_h = draw.textbbox((pad, pad), text, font=font)
    draw.rectangle((0, 0, text_w + pad, text_h + pad), fill=_DARK)
    draw.text((pad, pad), text, font=font, fill=(255, 255, 255))
    return image


def build_contact_sheet(
    frames: Sequence[np.ndarray],
    long_side_px: int,
    crop: tuple[int, int, int, int] | None = None,
) -> Image.Image:
    """RGB frames as numbered tiles in time order, `ceil(sqrt(n))` columns."""
    tiles = [_tile(frame, long_side_px, crop, i) for i, frame in enumerate(frames, start=1)]
    cols = math.ceil(math.sqrt(len(tiles)))
    rows = math.ceil(len(tiles) / cols)
    tile_w, tile_h = tiles[0].size
    size = (cols * tile_w + (cols - 1) * _GAP_PX, rows * tile_h + (rows - 1) * _GAP_PX)
    sheet = Image.new("RGB", size, _DARK)
    for i, tile in enumerate(tiles):
        row, col = divmod(i, cols)
        sheet.paste(tile, (col * (tile_w + _GAP_PX), row * (tile_h + _GAP_PX)))
    return sheet


def encode_jpeg(image: Image.Image, quality: int = 90) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


def build_images(
    frames: Sequence[np.ndarray],
    persons_per_frame: Sequence[Sequence[Person]],
    cfg: ReasonerConfig,
) -> tuple[list[bytes], bool]:
    """The JPEGs for one window, and whether they were cropped around the people."""
    frame_h, frame_w = frames[0].shape[:2]
    crop = crop_box(persons_per_frame, frame_w, frame_h, cfg.small_person_frac, cfg.crop_expand)
    if cfg.layout == "contact_sheet":
        images = [build_contact_sheet(frames, cfg.frame_long_side_px, crop)]
    else:
        images = [
            _tile(frame, cfg.frame_long_side_px, crop, i) for i, frame in enumerate(frames, start=1)
        ]
    return [encode_jpeg(image) for image in images], crop is not None


def cue_hint_text(active_cues: Sequence[tuple[CueName, int | None]], enabled: bool) -> str:
    """The hint line of the prompt: no track ids and no numbers, the frames are unlabelled."""
    if not enabled:
        return "(not provided)"
    names = {cue for cue, _ in active_cues}
    return "; ".join(text for cue, text in _CUE_PHRASES.items() if cue in names) or "none"
