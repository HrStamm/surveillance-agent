"""The two pictures a clip is vetted from: a contact sheet and a coordinate grid."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from doorwatch import paths
from doorwatch.io import video

_FONT_FILE = "JetBrainsMono-Medium.ttf"
_JPEG_QUALITY = 88
_TEXT = (255, 255, 255)
_BACKING = (0, 0, 0)
_GRID_LINE = (255, 220, 0, 150)


def _font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(paths.fonts_dir() / _FONT_FILE), size)


def _label(
    draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, font: ImageFont.FreeTypeFont
) -> None:
    """White text on a dark box whose top left corner is at `xy`, kept inside the picture."""
    pad = 3
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    width, height = right - left + 2 * pad, bottom - top + 2 * pad
    x = max(0, min(xy[0], draw.im.size[0] - width))
    y = max(0, min(xy[1], draw.im.size[1] - height))
    draw.rectangle((x, y, x + width - 1, y + height - 1), fill=_BACKING)
    draw.text((x + pad - left, y + pad - top), text, font=font, fill=_TEXT)


def contact_sheet(
    video_path: str | Path,
    out_path: str | Path,
    *,
    n: int = 12,
    cols: int = 4,
    max_width: int = 1600,
) -> Path:
    """`n` evenly spaced frames, first and last included, each labelled with time and index."""
    if n < 1 or cols < 1:
        raise ValueError("n and cols must be at least 1")
    info = video.probe(video_path, count_frames=True)
    if info.n_frames < 1:
        raise ValueError(f"no frames in {video_path}")
    last = info.n_frames - 1
    idxs = sorted({round(i * last / max(n - 1, 1)) for i in range(n)})

    tile_w = min(max_width // cols, info.width)
    tile_h = max(1, round(info.height * tile_w / info.width))
    rows = -(-len(idxs) // cols)
    sheet = Image.new("RGB", (cols * tile_w, rows * tile_h), _BACKING)
    draw = ImageDraw.Draw(sheet)
    font = _font(max(10, tile_w // 25))
    for position, (idx, frame) in enumerate(
        zip(idxs, video.read_frames(video_path, idxs), strict=True)
    ):
        x, y = position % cols * tile_w, position // cols * tile_h
        sheet.paste(
            Image.fromarray(frame).resize((tile_w, tile_h), Image.Resampling.LANCZOS), (x, y)
        )
        _label(draw, (x + 4, y + 4), f"t={idx / info.fps:.2f}s  f{idx}", font)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, "JPEG", quality=_JPEG_QUALITY)
    return out_path


def grid_frame(video_path: str | Path, out_path: str | Path, *, step: int = 100) -> Path:
    """The first frame at full size with labelled grid lines every `step` pixels."""
    if step < 1:
        raise ValueError("step must be at least 1")
    image = Image.fromarray(video.read_frame(video_path, 0))
    draw = ImageDraw.Draw(image, "RGBA")
    width, height = image.size
    for x in range(step, width, step):
        draw.line((x, 0, x, height - 1), fill=_GRID_LINE, width=1)
    for y in range(step, height, step):
        draw.line((0, y, width - 1, y), fill=_GRID_LINE, width=1)

    # Labels go on top of all lines. Each is centred on its line; 0 is labelled once.
    font = _font(max(12, min(width, height) // 60))
    _label(draw, (0, 0), "0", font)
    for x in range(step, width, step):
        _label(draw, (x - round(draw.textlength(str(x), font=font) / 2), 0), str(x), font)
    for y in range(step, height, step):
        _label(draw, (0, y - font.size // 2), str(y), font)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(out_path, "JPEG", quality=_JPEG_QUALITY, subsampling=0)  # keeps thin lines
    return out_path


def write_vetting(clip_id: str, video_path: str | Path) -> tuple[Path, Path]:
    """Write `sheet.jpg` and `grid.jpg` for one clip and return their paths."""
    directory = paths.vetting_dir(clip_id)
    return (
        contact_sheet(video_path, directory / "sheet.jpg"),
        grid_frame(video_path, directory / "grid.jpg"),
    )
