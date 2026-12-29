"""The interface around the picture: header, state, activity, risk, cues, timeline, footer.

`Hud` is fed one output frame at a time and remembers only what it was fed.
"""

import math
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from doorwatch.config import RenderConfig
from doorwatch.i18n import activity_text, cue_text, fmt_percent, fmt_timecode, state_text, ui
from doorwatch.render import theme
from doorwatch.render.overlays import blend_mask
from doorwatch.render.text import MONO, SANS, Font, blit_text, fit_font, load_font, measure
from doorwatch.schemas import Activity, CueName, State

NO_VALUE = "–"
_EPS = 1e-9


@dataclass(frozen=True)
class HudState:
    """What is known at one output frame."""

    t: float
    duration_s: float
    state: State
    analysing: bool
    activity: Activity | None
    confidence: float | None
    risk_score: float
    active_cues: tuple[CueName, ...]
    tag: str
    show_camera: bool  # False for clips that carry their own camera graphics
    footer: str
    alert_since_t: float | None


def fit_chip_label(text: str) -> Font:
    max_width = theme.INNER_W - theme.CONF_BLOCK_W - theme.CONF_GAP - 2 * theme.CHIP_PAD_X
    return fit_font(text, SANS, "Bold", theme.CHIP_PX, theme.CHIP_MIN_PX, max_width)


def chip_width(text: str) -> int:
    return measure(text, fit_chip_label(text))[0] + 2 * theme.CHIP_PAD_X


def fit_activity(text: str) -> Font:
    return fit_font(
        text, SANS, "SemiBold", theme.ACTIVITY_PX, theme.ACTIVITY_MIN_PX, theme.ACTIVITY.w
    )


def cue_chip_width(text: str) -> int:
    return measure(text, load_font(SANS, "Medium", theme.CUE_PX))[0] + 2 * theme.CUE_PAD_X


def fit_footer(text: str) -> Font:
    return fit_font(text, SANS, "Regular", theme.FOOTER_PX, theme.FOOTER_MIN_PX, theme.FOOTER.w)


def footer_lines(text: str) -> list[str]:
    """One line, unless even the smallest type is too wide: then the last part goes below."""
    head, separator, tail = text.rpartition(" · ")
    if not separator or measure(text, fit_footer(text))[0] <= theme.FOOTER.w:
        return [text]
    return [head, tail]


def fmt_clock(seconds: float) -> str:
    minutes, rest = divmod(round(seconds), 60)
    return f"{minutes}:{rest:02d}"


@lru_cache(maxsize=512)
def _rounded_alpha(w: int, h: int, radius: int, thickness: int) -> np.ndarray:
    """Anti-aliased coverage (0..255) of a rounded rectangle, from its signed distance."""
    r = max(0.0, min(radius, w / 2, h / 2))
    qx = np.abs(np.arange(w) + 0.5 - w / 2)[None, :] - (w / 2 - r)
    qy = np.abs(np.arange(h) + 0.5 - h / 2)[:, None] - (h / 2 - r)
    outside = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0))
    distance = outside + np.minimum(np.maximum(qx, qy), 0) - r
    alpha = np.clip(0.5 - distance, 0, 1)
    if thickness > 0:
        alpha -= np.clip(0.5 - distance - thickness, 0, 1)
    return np.round(alpha * 255).astype(np.uint8)


def rounded_rect(
    image: np.ndarray, rect: theme.Rect, radius: int, color: theme.RGB, thickness: int = 0
) -> None:
    """Draw inside `rect`: filled, or an outline when `thickness` is positive."""
    target = image[rect.y0 : rect.y1, rect.x0 : rect.x1]
    blend_mask(target, _rounded_alpha(rect.w, rect.h, radius, thickness), color)


def _mix(a: theme.RGB, b: theme.RGB, share: float) -> theme.RGB:
    r, g, bl = (round(x + (y - x) * share) for x, y in zip(a, b, strict=True))
    return r, g, bl


class Hud:
    def __init__(self, cfg: RenderConfig) -> None:
        self.cfg = cfg
        self.lang = cfg.lang
        self.debug: dict[str, object] = {}
        self._frame = -1
        self._last_t: float | None = None
        self._static: np.ndarray | None = None
        # activity line: held value, cross-fade and the confidence that belongs to it
        self._activity: Activity | None = None
        self._previous: Activity | None = None
        self._activity_since = -math.inf
        self._fade_frame = 0
        self._confidence: float | None = None
        self._confidence_since = -math.inf
        # cue chips: activation order (newest first) and the row that is on screen
        self._cue_order: list[CueName] = []
        self._cue_row: list[CueName] = []
        self._cue_since = -math.inf
        self._meter = 0.0
        self._bar = np.empty((theme.TIMELINE_BAR.w, 3), np.uint8)
        self._bar[:] = theme.LINE
        self._bar_filled = 0

    def draw(self, canvas: np.ndarray, hud_state: HudState) -> None:
        s = hud_state
        self._frame += 1
        dt = 1 / self.cfg.fps if self._last_t is None else s.t - self._last_t
        self._last_t = s.t
        if self._static is None:
            self._static = self._build_static(s)
        for y0, y1 in ((0, theme.VIDEO.y0), (theme.VIDEO.y1, theme.CANVAS_H)):
            canvas[y0:y1] = self._static[y0:y1]
        color = theme.state_color(s.state, s.analysing)
        self._header(canvas, s, color)
        self._status(canvas, s, color)
        self._activity_line(canvas, s)
        self._risk(canvas, s, color, dt)
        self._cues(canvas, s)
        self._timeline(canvas, s, color)
        for i, line in enumerate(footer_lines(s.footer)):
            blit_text(
                canvas,
                (theme.CANVAS_W / 2, theme.FOOTER.cy + i * theme.FOOTER_LINE_H),
                line,
                fit_footer(line),
                theme.TEXT_DIM,
                "mm",
            )
        self.debug["footer"] = s.footer

    def _build_static(self, s: HudState) -> np.ndarray:
        image = np.empty((theme.CANVAS_H, theme.CANVAS_W, 3), np.uint8)
        image[:] = theme.BACKGROUND
        right = theme.CANVAS_W - theme.MARGIN
        blit_text(
            image,
            (right, theme.HEADER_CY),
            s.tag,
            load_font(MONO, "Medium", theme.TAG_PX),
            theme.TEXT_DIM,
            "rm",
        )
        blit_text(
            image,
            (right, theme.STATUS.y0 + 18),
            ui("confidence", self.lang),
            load_font(SANS, "SemiBold", theme.CONF_LABEL_PX),
            theme.TEXT_DIM,
            "rm",
        )
        label = load_font(SANS, "SemiBold", theme.LABEL_PX)
        blit_text(
            image, (theme.MARGIN, theme.RISK.cy), ui("risk", self.lang), label, theme.TEXT_DIM
        )
        track = self._risk_track()
        tints = [
            _mix(theme.BACKGROUND, c, theme.RISK_TINT)
            for c in (theme.NORMAL, theme.SUSPICIOUS, theme.ALERT)
        ]
        coverage = _rounded_alpha(track.w, track.h, theme.RISK_BAR_H // 2, 0)
        third = track.w / 3
        for i, tint in enumerate(tints):
            a, b = round(i * third), round((i + 1) * third)
            part = image[track.y0 : track.y1, track.x0 + a : track.x0 + b]
            blend_mask(part, np.ascontiguousarray(coverage[:, a:b]), tint)
        time_font = load_font(MONO, "Regular", theme.TIME_PX)
        y = theme.TIMELINE_LABEL_CY
        blit_text(image, (theme.MARGIN, y), fmt_clock(0), time_font, theme.TEXT_DIM)
        blit_text(image, (right, y), fmt_clock(s.duration_s), time_font, theme.TEXT_DIM, "rm")
        return image

    def _risk_track(self) -> theme.Rect:
        label = load_font(SANS, "SemiBold", theme.LABEL_PX)
        x0 = theme.MARGIN + measure(ui("risk", self.lang), label)[0] + theme.RISK_LABEL_GAP
        y0 = theme.RISK.cy - theme.RISK_BAR_H // 2
        return theme.Rect(x0, y0, theme.RISK.x1, y0 + theme.RISK_BAR_H)

    def _header(self, canvas: np.ndarray, s: HudState, color: theme.RGB) -> None:
        x = float(theme.MARGIN)
        y = theme.HEADER_CY
        shown: list[str] = []
        if s.show_camera:
            font = load_font(SANS, "SemiBold", theme.CAMERA_PX)
            blit_text(canvas, (x, y), self.cfg.camera_label, font, theme.TEXT)
            x += measure(self.cfg.camera_label, font)[0] + 36
            if int(s.t / theme.REC_BLINK_S + _EPS) % 2 == 0:
                center = (round(x) + theme.REC_DOT_R, y)
                cv2.circle(canvas, center, theme.REC_DOT_R, color, -1, cv2.LINE_AA)
            x += 2 * theme.REC_DOT_R + 12
            rec = ui("rec", self.lang)
            blit_text(canvas, (x, y), rec, font, theme.TEXT)
            x += measure(rec, font)[0] + 36
            shown += [self.cfg.camera_label, rec]
        timecode = fmt_timecode(s.t)
        mono = load_font(MONO, "Medium", theme.TIMECODE_PX)
        blit_text(canvas, (x, y), timecode, mono, theme.TEXT)
        self.debug["header"] = [*shown, timecode, s.tag]

    def _status(self, canvas: np.ndarray, s: HudState, color: theme.RGB) -> None:
        label = state_text(s.state, self.lang, s.analysing)
        rect = theme.Rect(
            theme.MARGIN, theme.STATUS.y0, theme.MARGIN + chip_width(label), theme.STATUS.y1
        )
        rounded_rect(canvas, rect, theme.CHIP_RADIUS, color)
        blit_text(
            canvas,
            (rect.x0 + theme.CHIP_PAD_X, rect.cy),
            label,
            fit_chip_label(label),
            theme.BACKGROUND,
        )
        self.debug["chip"] = color
        self.debug["chip_text"] = label

    def _activity_line(self, canvas: np.ndarray, s: HudState) -> None:
        # Nothing decided any more: clear at once. The hold is between two real activities.
        held_long = s.t - self._activity_since >= self.cfg.activity_min_hold_s - _EPS
        if s.activity != self._activity and (s.activity is None or held_long):
            self._previous, self._activity = self._activity, s.activity
            self._activity_since = -math.inf if s.activity is None else s.t
            self._fade_frame = self._frame
            self._confidence, self._confidence_since = s.confidence, s.t
        elif (
            s.activity == self._activity
            and s.confidence != self._confidence
            and s.t - self._confidence_since >= self.cfg.min_change_interval_s - _EPS
        ):
            self._confidence, self._confidence_since = s.confidence, s.t

        # The old line fades out over the first half, then the new one in: they never overlap.
        step = self._frame - self._fade_frame + 1
        half = self.cfg.crossfade_frames / 2
        out = max(0.0, 1 - step / half) if half else 0.0
        lead = half if self._previous is not None else 0.0
        fade_in = min(1.0, max(0.0, (step - lead) / half)) if half else 1.0
        self.debug["activity_opacity"] = (out if self._previous is not None else 0.0, fade_in)
        for activity, opacity in ((self._previous, out), (self._activity, fade_in)):
            if activity is None:
                continue
            text = activity_text(activity, self.lang)
            blit_text(
                canvas,
                (theme.ACTIVITY.x0, theme.ACTIVITY.cy),
                text,
                fit_activity(text),
                theme.TEXT,
                opacity=opacity,
            )

        value = NO_VALUE if self._confidence is None else fmt_percent(self._confidence, self.lang)
        self._confidence_value(canvas, value)
        self.debug["activity"] = self._activity
        self.debug["confidence"] = value

    def _confidence_value(self, canvas: np.ndarray, value: str) -> None:
        """Right-aligned. The mono space before "%" is a digit wide, so a quarter digit is used."""
        font = load_font(MONO, "Medium", theme.CONF_VALUE_PX)
        x = float(theme.STATUS.x1)
        y = theme.STATUS.y1 - 28
        number, space, sign = value.partition(" ")
        if space:
            blit_text(canvas, (x, y), sign, font, theme.TEXT, "rm")
            x -= font.getlength(sign) + font.getlength("0") / 4
        blit_text(canvas, (x, y), number, font, theme.TEXT, "rm")

    def _risk(self, canvas: np.ndarray, s: HudState, color: theme.RGB, dt: float) -> None:
        self._meter += (s.risk_score - self._meter) * (1 - math.exp(-dt / self.cfg.ease_tau_s))
        track = self._risk_track()
        width = round(track.w * min(max(self._meter, 0.0), 1.0))
        if width > 0:
            fill = theme.Rect(track.x0, track.y0, track.x0 + max(width, track.h), track.y1)
            rounded_rect(canvas, fill, track.h // 2, color)
        self.debug["meter"] = color
        self.debug["meter_value"] = self._meter

    def _cues(self, canvas: np.ndarray, s: HudState) -> None:
        kept = [c for c in self._cue_order if c in s.active_cues]
        new = [c for c in s.active_cues if c not in kept]
        self._cue_order = new[::-1] + kept
        wanted = self._cue_order[: self.cfg.max_cue_chips]
        if wanted != self._cue_row and s.t - self._cue_since >= (
            self.cfg.min_change_interval_s - _EPS
        ):
            self._cue_row, self._cue_since = wanted, s.t

        font = load_font(SANS, "Medium", theme.CUE_PX)
        x = theme.CHIPS.x0
        shown: list[CueName] = []
        for cue in self._cue_row:
            text = cue_text(cue, self.lang)
            width = cue_chip_width(text)
            if x + width > theme.CHIPS.x1:
                break
            rect = theme.Rect(x, theme.CHIPS.y0, x + width, theme.CHIPS.y1)
            rounded_rect(canvas, rect, theme.CUE_RADIUS, theme.LINE, thickness=2)
            blit_text(canvas, (x + theme.CUE_PAD_X, rect.cy), text, font, theme.TEXT_DIM)
            x += width + theme.CUE_GAP
            shown.append(cue)
        self.debug["cues"] = shown

    def _timeline(self, canvas: np.ndarray, s: HudState, color: theme.RGB) -> None:
        bar = theme.TIMELINE_BAR
        per_second = bar.w / s.duration_s
        # This output frame covers [t, t + 1 / fps); only that and the past are coloured.
        end = min(bar.w, max(1, round((s.t + 1 / self.cfg.fps) * per_second)))
        start = min(self._bar_filled, end - 1)
        self._bar[start:end] = color
        self._bar_filled = end
        canvas[bar.y0 : bar.y1, bar.x0 : bar.x1] = self._bar

        head = bar.x0 + end
        canvas[bar.y0 - 4 : bar.y1 + 4, head : head + theme.PLAYHEAD_W] = theme.TEXT
        if s.alert_since_t is not None:
            x = bar.x0 + round(min(s.alert_since_t, s.duration_s) * per_second)
            marker = np.array(
                [(x - 7, theme.TIMELINE.y0 - 4), (x + 7, theme.TIMELINE.y0 - 4), (x, bar.y0 - 1)],
                np.int32,
            )
            cv2.fillPoly(canvas, [marker], theme.ALERT, cv2.LINE_AA)
        self.debug["timeline"] = color
        self.debug["playhead_x"] = head
