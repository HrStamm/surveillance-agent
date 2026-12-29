from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from doorwatch import paths
from doorwatch.io import vetting, video


@pytest.fixture
def clip(tmp_path: Path, make_frames) -> Path:
    path = tmp_path / "clip.mp4"
    with video.VideoWriter(path, 640, 360, 25) as writer:
        for frame in make_frames(30, 640, 360):
            writer.write(frame)
    return path


def _open_jpeg(path: Path) -> Image.Image:
    with Image.open(path) as image:
        assert image.format == "JPEG"
        image.load()
        return image


def test_contact_sheet_layout(tmp_path: Path, clip: Path):
    sheet = _open_jpeg(vetting.contact_sheet(clip, tmp_path / "sheet.jpg"))
    assert sheet.size == (1600, 3 * 225)  # 4 x 3 tiles of 400x225
    pixels = np.asarray(sheet)
    for row in range(3):
        for col in range(4):
            # The red patch sits in each tile's top left corner, below the label's margin.
            red, green, blue = pixels[row * 225 + 1, col * 400 + 1].astype(int)
            assert red > 180 and green < 80 and blue < 80


def test_grid_frame(tmp_path: Path, clip: Path):
    grid = _open_jpeg(vetting.grid_frame(clip, tmp_path / "grid.jpg"))
    assert grid.size == (640, 360)
    red, green, blue = np.asarray(grid)[250, 600].astype(int)  # on the x=600 line
    assert red > 100 and green > 80 and blue < 80


def test_write_vetting(clip: Path):
    sheet, grid = vetting.write_vetting("some_clip", clip)
    assert (sheet, grid) == (
        paths.vetting_dir("some_clip") / "sheet.jpg",
        paths.vetting_dir("some_clip") / "grid.jpg",
    )
    _open_jpeg(sheet)
    _open_jpeg(grid)
