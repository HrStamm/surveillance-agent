"""Renderer smoke tests on synthetic frames: no footage, no models."""

import dataclasses
import time

import numpy as np
import pytest

from doorwatch.i18n import all_strings, cue_text, fmt_seconds, state_text, ui
from doorwatch.io.manifest import ClipSource, Zones
from doorwatch.render import overlays, theme
from doorwatch.render.compositor import (
    ClipRenderInputs,
    Compositor,
    FooterInfo,
    footer_text,
    iter_composited,
    source_index,
)
from doorwatch.render.hud import (
    chip_width,
    cue_chip_width,
    fit_activity,
    fit_footer,
    footer_lines,
)
from doorwatch.render.overlays import AlertInfo, VideoOverlay, count_skeletons, fit_banner
from doorwatch.render.text import MONO, SANS, load_font, measure
from doorwatch.schemas import Activity, CueName, FramePerception, FrameState, State

SRC_W, SRC_H, SRC_FPS, N_SRC = 640, 360, 24.0, 72
NO_ZONES = Zones(entry=None, lock=None)

# first source frame -> (state, analysing, activity, cues)
_SCRIPT = {
    0: (State.IDLE, False, None, []),
    12: (State.NORMAL, True, None, []),
    24: (State.NORMAL, False, Activity.APPROACHING, [CueName.IN_ENTRY_ZONE]),
    36: (State.SUSPICIOUS, False, Activity.LOITERING, [CueName.IN_ENTRY_ZONE, CueName.DWELL]),
    48: (State.ALERT, False, Activity.FORCING_DOOR, [CueName.REPEATED_STRIKES]),
}


def _states() -> list[FrameState]:
    states = []
    for i in range(N_SRC):
        state, analysing, activity, cues = _SCRIPT[max(k for k in _SCRIPT if k <= i)]
        states.append(
            FrameState(
                frame_idx=i,
                t=i / SRC_FPS,
                state=state,
                activity=activity,
                confidence=None if activity is None else 0.8,
                risk_score=0.0 if state is State.IDLE else 0.5,
                active_cues=cues,
                visible_cues=[],
                alert_since_t=2.0 if state is State.ALERT else None,
                analysing=analysing,
                first_person_t=None if state is State.IDLE else 0.5,
            )
        )
    return states


def _clip(baked_overlay: bool = False) -> ClipSource:
    return ClipSource(
        id="synthetic",
        file="synthetic.mp4",
        page=None,
        download=None,
        licence="none",
        licence_checked=None,
        publish_ok=False,
        sha256=None,
        staged=True,
        camera="static",
        baked_overlay=baked_overlay,
        use_range_s=None,
        zones=Zones(entry=[(200, 100), (440, 100), (440, 340), (200, 340)], lock=None),
    )


@pytest.fixture
def inputs(walk_sequence, make_decision, cfg) -> ClipRenderInputs:
    perception = walk_sequence(N_SRC, fps=SRC_FPS, x0=100, x1=500, foot_y=350, height=240)
    decision = make_decision(0, 0.5, Activity.APPROACHING, latency_s=0.5, risk="normal")
    return ClipRenderInputs(
        clip=_clip(),
        src_width=SRC_W,
        src_height=SRC_H,
        src_fps=SRC_FPS,
        n_src_frames=N_SRC,
        perception=perception,
        states=_states(),
        decisions=[decision],
        tag="KLIP 1",
        footer=FooterInfo("pose-model", "reasoner-model", True),
        min_keypoint_conf=cfg.perception.min_keypoint_conf,
        hold_lost_frames=cfg.perception.hold_lost_frames,
    )


@pytest.fixture
def frames(make_frames) -> list[np.ndarray]:
    return make_frames(N_SRC, SRC_W, SRC_H)


def _render(inputs, frames, cfg, n: int) -> list[tuple[np.ndarray, dict]]:
    compositor = Compositor(inputs, cfg.render)
    out = []
    for j in range(n):
        frame = compositor.compose(j, frames[source_index(j, cfg.render.fps, inputs.src_fps)])
        out.append((frame, compositor.debug))
    return out


def test_output_shape_count_and_source_mapping(inputs, cfg):
    assert [source_index(j, 30, 24.0) for j in range(10)] == [0, 0, 1, 2, 3, 4, 4, 5, 6, 7]
    assert source_index(89, 30, 24.0) == 71
    plain = cfg.render.model_copy(update={"cctv_dressing": False})
    flat = [np.full((SRC_H, SRC_W, 3), 30 + 2 * i, np.uint8) for i in range(N_SRC)]
    quiet = dataclasses.replace(inputs, states=[inputs.states[0]] * N_SRC)
    consumed = []

    def lazily():
        for i, frame in enumerate(flat):
            consumed.append(i)
            yield frame

    count = 0
    for j, out in enumerate(iter_composited(quiet, lazily(), plain)):
        assert out.shape == (1350, 1080, 3) and out.dtype == np.uint8
        index = source_index(j, 30, SRC_FPS)
        assert len(consumed) == index + 1
        assert out[theme.VIDEO.y0 + 5, 1074, 0] == 30 + 2 * index
        count += 1
    assert count == 90
    assert len(list(iter_composited(quiet, flat, plain, end_s=1.0))) == 30


@pytest.mark.parametrize("lang", ["da", "en"])
def test_every_string_fits_its_box(lang):
    for text in all_strings(lang):
        assert measure(text, fit_activity(text))[0] <= theme.ACTIVITY.w, text
    chip_max = theme.INNER_W - theme.CONF_BLOCK_W - theme.CONF_GAP
    for state in State:
        for analysing in (False, True):
            assert chip_width(state_text(state, lang, analysing)) <= chip_max
    value_font = load_font(MONO, "Medium", theme.CONF_VALUE_PX)
    label_font = load_font(SANS, "SemiBold", theme.CONF_LABEL_PX)
    assert measure("100 %", value_font)[0] <= theme.CONF_BLOCK_W
    assert measure(ui("confidence", lang), label_font)[0] <= theme.CONF_BLOCK_W
    for cue in CueName:
        assert cue_chip_width(cue_text(cue, lang)) <= theme.CHIPS.w
    banner = ui("alert_banner", lang, seconds=fmt_seconds(12.3, lang))
    assert measure(banner, fit_banner(banner, theme.VIDEO.w))[0] <= theme.VIDEO.w
    long_footer = footer_text(
        FooterInfo("rf-detr-keypoint-preview-large", "qwen2.5vl:32b-instruct-q4_K_M", True),
        12.3,
        lang,
    )
    assert measure(long_footer, fit_footer(long_footer))[0] <= theme.FOOTER.w


def test_footer_is_one_line_with_the_measured_speed():
    footer = FooterInfo("RF-DETR Keypoint", "gemma4:e4b", True, pose_fps=19.6)
    text = footer_text(footer, 3.5, "da")
    assert text.startswith("Pose: RF-DETR Keypoint, 20 fps · ")
    assert footer_lines(text) == [text]
    plain = dataclasses.replace(footer, pose_fps=None)
    assert footer_text(plain, None, "en").startswith("Pose: RF-DETR Keypoint · ")


def test_footer_wraps_only_when_the_smallest_type_is_too_wide():
    footer = FooterInfo("a-very-long-pose-model-name " * 3, "a-long-reasoner-name " * 2, True)
    lines = footer_lines(footer_text(footer, 3.5, "da"))
    assert len(lines) == 2 and lines[1].startswith("svartid 3,5 s")


def test_fonts_have_danish_glyphs():
    for family, weight in [(SANS, "Regular"), (SANS, "Bold"), (MONO, "Regular"), (MONO, "Bold")]:
        font = load_font(family, weight, 40)
        missing = bytes(font.getmask("\U0010fffd"))
        for char in "æøåÆØÅ·":
            mask = font.getmask(char)
            assert mask.getbbox() is not None and bytes(mask) != missing, (family, char)


@pytest.mark.parametrize("j", [8, 22, 40, 55, 85])
def test_state_colour_is_the_same_everywhere(inputs, frames, cfg, j):
    frame, debug = _render(inputs, frames, cfg, j + 1)[-1]
    state = inputs.states[source_index(j, 30, SRC_FPS)]
    color = theme.state_color(state.state, state.analysing)
    assert debug["chip"] == debug["meter"] == debug["skeleton"] == debug["timeline"] == color
    assert tuple(frame[theme.STATUS.y0 + 46, theme.MARGIN + 8]) == color
    bar = theme.TIMELINE_BAR
    assert tuple(frame[bar.cy, debug["playhead_x"] - 1]) == color
    if debug["meter_value"] > 0.05:
        x = theme.MARGIN + 200
        assert tuple(frame[theme.RISK.cy, x]) == color
    # middle of the left shoulder to left elbow edge
    person = inputs.perception[debug["source_index"]].persons[0]
    (ax, ay, _), (bx, by, _) = person.kpts[5], person.kpts[7]
    scale = theme.VIDEO.h / SRC_H
    x0 = (theme.VIDEO.w - round(SRC_W * scale)) // 2
    x, y = round(x0 + (ax + bx) / 2 * scale), theme.VIDEO.y0 + round((ay + by) / 2 * scale)
    patch = frame[y - 2 : y + 3, x - 2 : x + 3].reshape(-1, 3).astype(int)
    assert np.abs(patch - color).sum(axis=1).min() <= 30


def test_timeline_never_shows_the_future(inputs, frames, cfg):
    frame, debug = _render(inputs, frames, cfg, 31)[-1]
    bar = theme.TIMELINE_BAR
    future = frame[bar.y0 : bar.y1, debug["playhead_x"] + theme.PLAYHEAD_W : bar.x1]
    assert future.shape[1] > bar.w // 2
    assert (future == theme.LINE).all()


def test_rendering_is_causal(inputs, frames, cfg, make_decision, make_person, standing_kpts):
    k = 45
    last_src = source_index(k - 1, 30, SRC_FPS)
    other = make_person(3, standing_kpts(400, 340, 200))
    changed = dataclasses.replace(
        inputs,
        states=[
            s
            if i <= last_src
            else s.model_copy(update={"state": State.ALERT, "alert_since_t": s.t})
            for i, s in enumerate(inputs.states)
        ],
        perception=[
            p
            if i <= last_src
            else FramePerception(frame_idx=i, t=p.t, persons=[other], motion_score=1.0)
            for i, p in enumerate(inputs.perception)
        ],
        decisions=[
            *inputs.decisions,
            make_decision(1, 2.0, Activity.LEAVING, latency_s=9.0, risk="normal"),
        ],
    )
    before = _render(inputs, frames, cfg, k)
    after = _render(changed, frames, cfg, k)
    for (a, _), (b, _) in zip(before, after, strict=True):
        assert np.array_equal(a, b)


def test_alert_flash_and_banner(inputs, frames, cfg):
    out = _render(inputs, frames, cfg, 90)
    first = next(j for j in range(90) if source_index(j, 30, SRC_FPS) >= 48)
    border = (theme.VIDEO.cy, 2)
    banner = (theme.VIDEO.y0 + 20, 40)
    before, debug_before = out[first - 1]
    assert debug_before["banner"] is None
    assert tuple(before[border]) != theme.ALERT and tuple(before[banner]) != theme.ALERT
    seconds = fmt_seconds(2.0 - 0.5, cfg.render.lang)
    for frame, debug in out[first:]:
        assert tuple(frame[border]) == theme.ALERT
        assert tuple(frame[banner]) == theme.ALERT
        assert seconds in debug["banner"]
    # the flash is wide on the alert frame and thin once it has eased out
    assert tuple(out[first][0][theme.VIDEO.cy, 10]) == theme.ALERT
    assert tuple(out[-1][0][theme.VIDEO.cy, 10]) != theme.ALERT
    assert AlertInfo(2.0, None, "da").banner_text == state_text(State.ALERT, "da")


def _overlay_on_black(person, *, hold: int = 10) -> np.ndarray:
    overlay = VideoOverlay(trail_s=0.5, min_keypoint_conf=0.3, hold_lost_frames=hold)
    return overlay.draw(
        np.zeros((360, 640, 3), np.uint8),
        [person],
        state=State.NORMAL,
        analysing=False,
        t=0.0,
        scale=1.0,
        zones=NO_ZONES,
        active_cues=[],
        alert=None,
        flash_progress=1.0,
    )


def test_held_pose_is_fainter_and_weak_joints_are_not_drawn(make_person, standing_kpts):
    person = make_person(0, standing_kpts(320, 340, 260))
    detected = _overlay_on_black(person)
    held = _overlay_on_black(person.model_copy(update={"held": 6}))
    assert 0 < held.sum() < 0.7 * detected.sum()

    x, y, _ = person.kpts[9]  # left wrist
    kpts = list(person.kpts)
    kpts[9] = (x, y, 0.1)
    weak = _overlay_on_black(person.model_copy(update={"kpts": kpts}))
    assert tuple(detected[round(y), round(x)]) == theme.WHITE
    assert weak[round(y), round(x)].max() < 100


def test_provisional_person_is_faint_untagged_and_not_doubled(make_person, standing_kpts):
    person = make_person(0, standing_kpts(320, 340, 260))
    overlay = VideoOverlay(trail_s=0.5, min_keypoint_conf=0.3, hold_lost_frames=10)

    def draw(persons, provisional) -> np.ndarray:
        return overlay.draw(
            np.zeros((360, 640, 3), np.uint8),
            persons,
            state=State.NORMAL,
            analysing=False,
            t=0.0,
            scale=1.0,
            zones=NO_ZONES,
            active_cues=[],
            alert=None,
            flash_progress=1.0,
            provisional=provisional,
        )

    confirmed, early = draw([person], []), draw([], [person])
    assert 0 < early.sum() < 0.6 * confirmed.sum()
    x, y, _ = person.kpts[5]  # left shoulder: a dot in the neutral skeleton, at part opacity
    assert 80 < early[round(y), round(x)].max() < 220  # a full one is 255
    corner = (round(person.box_xyxy[1]), round(person.box_xyxy[0]) + 2)  # bracket position
    assert confirmed[corner].max() > 0 and early[corner].max() == 0
    assert np.array_equal(draw([person], [person]), confirmed)  # overlaps: skipped
    other = make_person(0, standing_kpts(100, 340, 260))
    assert draw([person], [other]).sum() > confirmed.sum()
    assert count_skeletons([person], [person, other], 0.3, 10) == (1, 1)


def test_activity_line_holds(inputs, frames, cfg):
    flicker = [
        s.model_copy(
            update={"activity": Activity.WAITING if (i // 3) % 2 else Activity.APPROACHING}
        )
        for i, s in enumerate(inputs.states)
    ]
    out = _render(dataclasses.replace(inputs, states=flicker), frames, cfg, 90)
    shown = [debug["activity"] for _, debug in out]
    changes = [j for j in range(1, 90) if shown[j] != shown[j - 1]]
    assert changes
    min_gap = cfg.render.activity_min_hold_s * cfg.render.fps
    assert all(b - a >= min_gap for a, b in zip(changes, changes[1:], strict=False))


def test_activity_lines_never_overlap(inputs, frames, cfg):
    out = _render(inputs, frames, cfg, 90)
    pairs = [debug["activity_opacity"] for _, debug in out]
    assert all(old == 0 or new == 0 for old, new in pairs)
    assert any(old > 0 for old, _ in pairs) and any(0 < new < 1 for _, new in pairs)


def test_percent_sign_sits_closer_to_the_number(inputs, frames, cfg):
    def ink_columns(lang: str) -> np.ndarray:
        render = cfg.render.model_copy(update={"lang": lang})
        compositor = Compositor(inputs, render)
        for j in range(32):
            frame = compositor.compose(j, frames[source_index(j, 30, SRC_FPS)])
        area = frame[theme.STATUS.y0 + 40 : theme.STATUS.y1, theme.STATUS.x1 - 200 :]
        return np.flatnonzero((area[..., 0] > 128).any(axis=0))

    digit = load_font(MONO, "Medium", theme.CONF_VALUE_PX).getlength("0")
    assert np.diff(ink_columns("da")).max() < 0.8 * digit


def test_only_joints_on_a_drawn_edge_get_a_dot(make_person, standing_kpts):
    person = make_person(0, standing_kpts(320, 340, 260))
    kpts = [(x, y, 0.9 if i in (3, 5, 7) else 0.1) for i, (x, y, _) in enumerate(person.kpts)]
    image = _overlay_on_black(person.model_copy(update={"kpts": kpts}))
    ear_x, ear_y, _ = kpts[3]
    shoulder_x, shoulder_y, _ = kpts[5]
    assert image[round(ear_y), round(ear_x)].max() == 0
    assert tuple(image[round(shoulder_y), round(shoulder_x)]) == theme.WHITE


def test_baked_overlay_has_no_camera_label_or_vignette(inputs, frames, cfg):
    baked = dataclasses.replace(inputs, clip=_clip(baked_overlay=True))
    plain_frame, plain = _render(inputs, frames, cfg, 1)[0]
    baked_frame, debug = _render(baked, frames, cfg, 1)[0]
    assert cfg.render.camera_label in plain["header"]
    assert debug["header"] == ["00:00.0", "KLIP 1"]
    assert plain["vignette"] and not debug["vignette"]
    corner = (theme.VIDEO.y1 - 2, 2)
    assert baked_frame[corner].tolist() == [20, 20, 20]
    assert plain_frame[corner].sum() < 60


def test_narrow_source_is_fitted_and_not_cropped(inputs, cfg):
    narrow = dataclasses.replace(inputs, src_width=480, clip=_clip(baked_overlay=True))
    source = np.full((SRC_H, 480, 3), 200, np.uint8)
    frame = Compositor(narrow, cfg.render).compose(0, source)
    row = frame[theme.VIDEO.y0 + 3]
    assert tuple(row[5]) == theme.PANEL and tuple(row[-5]) == theme.PANEL
    assert int((row[:, 0] == 200).sum()) == pytest.approx(480 * theme.VIDEO.h / SRC_H, abs=2)


def test_rendering_is_not_slow(inputs, frames, cfg):
    start = time.perf_counter()
    _render(inputs, frames, cfg, 30)
    assert time.perf_counter() - start < 6.0


def test_idle_frame_with_a_candidate_reads_as_analysing(inputs, frames, cfg):
    person = inputs.perception[0].persons[0]
    early = inputs.perception[0].model_copy(update={"persons": [], "provisional": [person]})
    changed = dataclasses.replace(inputs, perception=[early, *inputs.perception[1:]])
    frame, debug = _render(changed, frames, cfg, 1)[0]
    assert inputs.states[0].state is State.IDLE and not inputs.states[0].analysing
    assert debug["chip_text"] == state_text(State.IDLE, cfg.render.lang, analysing=True)
    assert debug["chip"] == debug["timeline"] == theme.NEUTRAL
    assert tuple(frame[theme.TIMELINE_BAR.cy, debug["playhead_x"] - 1]) == theme.NEUTRAL
    assert _render(inputs, frames, cfg, 1)[0][1]["chip"] == theme.TEXT_DIM


def test_activity_clears_at_once_but_holds_between_activities(inputs, frames, cfg):
    def activity(i: int) -> Activity | None:
        # source frames at 24 fps: waiting, then leaving, then nothing decided
        return Activity.WAITING if i < 4 else Activity.LEAVING if i < 8 else None

    states = [
        inputs.states[30].model_copy(update={"activity": activity(i), "frame_idx": i})
        for i in range(N_SRC)
    ]
    out = _render(dataclasses.replace(inputs, states=states), frames, cfg, 20)
    shown = [debug["activity"] for _, debug in out]
    cleared = next(j for j in range(20) if source_index(j, 30, SRC_FPS) >= 8)
    assert shown[:cleared] == [Activity.WAITING] * cleared  # LEAVING is held back
    assert shown[cleared:] == [None] * (20 - cleared)


def test_zone_label_only_with_an_entry_zone(monkeypatch):
    labels: list[str] = []
    real = overlays.blit_text

    def spy(canvas, xy, text, *args, **kwargs):
        labels.append(text)
        real(canvas, xy, text, *args, **kwargs)

    monkeypatch.setattr(overlays, "blit_text", spy)
    zone = Zones(entry=[(100, 100), (300, 100), (300, 300)], lock=None)
    for zones, lang in ((NO_ZONES, "da"), (zone, "da"), (zone, "en")):
        overlay = VideoOverlay(trail_s=0, min_keypoint_conf=0.3, hold_lost_frames=3, lang=lang)
        image = overlay.draw(
            np.zeros((360, 640, 3), np.uint8),
            [],
            state=State.IDLE,
            analysing=False,
            t=0.0,
            scale=1.0,
            zones=zones,
            active_cues=[],
            alert=None,
            flash_progress=1.0,
        )
        assert (image[108:125, 108:180].max() > 0) == (zones.entry is not None)
    assert labels == ["INDGANG", "ENTRY"]


def test_candidate_frame_clears_the_no_person_text(inputs, frames, cfg):
    person = inputs.perception[0].persons[0]
    empty = inputs.states[0].model_copy(update={"activity": Activity.NO_PERSON})
    states = [empty.model_copy(update={"frame_idx": i}) for i in range(N_SRC)]
    perception = [
        p.model_copy(update={"persons": [], "provisional": [person] if i >= 4 else []})
        for i, p in enumerate(inputs.perception)
    ]
    changed = dataclasses.replace(inputs, states=states, perception=perception)
    out = _render(changed, frames, cfg, 10)
    first = next(j for j in range(10) if source_index(j, 30, SRC_FPS) >= 4)
    assert out[first - 1][1]["activity"] is Activity.NO_PERSON
    assert all(debug["activity"] is None for _, debug in out[first:])


def _draw_zone(zone: list[tuple[float, float]], value: int = 100) -> np.ndarray:
    overlay = VideoOverlay(trail_s=0, min_keypoint_conf=0.3, hold_lost_frames=3)
    return overlay.draw(
        np.full((360, 640, 3), value, np.uint8),
        [],
        state=State.SUSPICIOUS,
        analysing=False,
        t=0.0,
        scale=1.0,
        zones=Zones(entry=zone, lock=None),
        active_cues=[CueName.IN_ENTRY_ZONE],
        alert=None,
        flash_progress=1.0,
    )


def test_only_a_small_zone_is_filled_and_border_lines_are_left_out():
    small = _draw_zone([(100, 100), (300, 100), (300, 300), (100, 300)])
    assert small[200, 200].tolist() != [100, 100, 100]
    half = _draw_zone([(0, 180), (640, 180), (640, 360), (0, 360)])
    assert half[270, 320].tolist() == [100, 100, 100]
    assert half[180, 320].tolist() != [100, 100, 100]  # the line across the picture stays
    for row, column in ((270, 1), (270, 638), (358, 320)):  # the three sides on the border
        assert half[row, column].tolist() == [100, 100, 100]


def test_zone_label_has_a_dark_plate_over_light_pixels():
    image = _draw_zone([(100, 100), (300, 100), (300, 300), (100, 300)], value=255)
    corner = image[105, 105]  # inside the 4 px padding, left of and above the letters
    assert corner.max() < 110
