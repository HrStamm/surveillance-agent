import io

import numpy as np
import pytest
from PIL import Image

from doorwatch import paths
from doorwatch.config import load_config
from doorwatch.reasoning.prompts import fill, load_template, reasoner_schema
from doorwatch.reasoning.sampling import (
    build_contact_sheet,
    build_images,
    crop_box,
    cue_hint_text,
    sample_frame_idxs,
    sample_times,
)
from doorwatch.schemas import CueName, Person


def _person(x0, y0, x1, y1) -> Person:
    return Person(track_id=0, box_xyxy=(x0, y0, x1, y1), det_conf=0.9, kpts=[(0, 0, 0)] * 17)


def _frames(n, w=640, h=360):
    return [np.full((h, w, 3), 100, dtype=np.uint8) for _ in range(n)]


def test_times_and_indices_never_pass_the_window_end():
    assert sample_times(1.0, 3.0, 4)[0] == 1.0
    assert sample_times(1.0, 3.0, 4)[-1] == 3.0
    for k in range(1, 30):
        t_end = k * 0.7
        idxs = sample_frame_idxs(max(0.0, t_end - 2.0), t_end, 4, 30.0, 10_000)
        assert all(i / 30.0 <= t_end + 1e-6 for i in idxs)
        assert idxs == sorted(set(idxs))


def test_partial_first_window_and_clipping():
    assert sample_frame_idxs(0.0, 0.05, 4, 30.0, 100) == [0, 1]
    assert sample_frame_idxs(8.0, 10.0, 4, 30.0, 250)[-1] == 249


def test_crop_small_people():
    persons = [[_person(100, 100, 130, 180)], [_person(200, 120, 240, 200)]]
    x0, y0, x1, y1 = crop_box(persons, 1280, 720, 0.35, 1.6)
    assert 0 <= x0 <= 100 and 240 <= x1 <= 1280
    assert 0 <= y0 <= 100 and 200 <= y1 <= 720
    assert abs((x1 - x0) - (y1 - y0) * 1280 / 720) <= 1


def test_crop_at_the_edge_stays_inside():
    x0, y0, x1, y1 = crop_box([[_person(1250, 640, 1290, 730)]], 1280, 720, 0.35, 1.6)
    assert (x1, y1) == (1280, 720) and x0 >= 0 and y0 >= 0


def test_no_crop_for_tall_people_or_nobody():
    assert crop_box([[_person(0, 0, 100, 400)]], 1280, 720, 0.35, 1.6) is None
    assert crop_box([[], []], 1280, 720, 0.35, 1.6) is None


def test_contact_sheet_size_and_no_upscaling():
    sheet = build_contact_sheet(_frames(4), 320)
    assert sheet.size == (2 * 320 + 4, 2 * 180 + 4)
    assert build_contact_sheet(_frames(5, 100, 50), 768).size == (3 * 100 + 8, 2 * 50 + 4)


def test_build_images_layouts():
    cfg = load_config().reasoner
    persons = [[_person(10, 10, 30, 60)]] * 4
    sheet, cropped = build_images(_frames(4), persons, cfg)
    assert len(sheet) == 1 and cropped
    assert Image.open(io.BytesIO(sheet[0])).format == "JPEG"
    multi = cfg.model_copy(update={"layout": "multi_image"})
    images, cropped = build_images(_frames(4), [[]] * 4, multi)
    assert len(images) == 4 and not cropped


@pytest.mark.parametrize(
    ("cues", "expected"),
    [
        ([], "none"),
        (
            [(CueName.DWELL, 1), (CueName.IN_ENTRY_ZONE, 2), (CueName.DWELL, 2)],
            "someone is at the entrance; someone has stayed at the entrance for a while",
        ),
        ([(CueName.MOTION_NO_PERSON, None)], "motion in the picture but no person was found"),
    ],
)
def test_cue_hints(cues, expected):
    assert cue_hint_text(cues, enabled=True) == expected


def test_movement_hints_claim_no_more_than_movement():
    cues = [(CueName.STRIKE_MOTION, 0), (CueName.REPEATED_STRIKES, 0)]
    assert cue_hint_text(cues, enabled=True) == (
        "a fast arm or leg movement; repeated fast arm or leg movements"
    )


def test_cue_hints_cover_every_cue_and_can_be_off():
    text = cue_hint_text([(cue, 0) for cue in CueName], enabled=True)
    assert len(text.split("; ")) == len(CueName)
    assert cue_hint_text([(CueName.DWELL, 0)], enabled=False) == "(not provided)"


def test_filled_prompt():
    template = load_template(paths.resolve(load_config().reasoner.prompt_file))
    schema = reasoner_schema()
    text = fill(template, n_frames=4, window_s=2, cue_hints="none", schema=schema)
    assert '"walking_past"' in text and "last 2.0 seconds" in text
    for placeholder in ("{n_frames}", "{window_s}", "{cue_hints}", "{schema}"):
        assert placeholder not in text
    assert "$ref" not in str(schema) and "$defs" not in schema
    assert schema["additionalProperties"] is False
    with pytest.raises(ValueError, match="cue_hints"):
        fill(
            template.replace("{cue_hints}", ""),
            n_frames=4,
            window_s=2,
            cue_hints="",
            schema=schema,
        )
