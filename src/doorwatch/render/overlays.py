"""Everything drawn on the camera picture: skeletons, trails, brackets, zone and alert."""

from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from doorwatch.i18n import Lang, fmt_seconds, state_text, ui
from doorwatch.io.manifest import Zones
from doorwatch.render import theme
from doorwatch.render.text import MONO, SANS, Font, blit_text, fit_font, load_font, measure
from doorwatch.schemas import COCO17, COCO17_EDGES, CueName, Person, State

_NOSE = COCO17.index("nose")
_SHOULDERS = (COCO17.index("left_shoulder"), COCO17.index("right_shoulder"))
_TRAIL_JOINTS = tuple(
    COCO17.index(n) for n in ("left_wrist", "right_wrist", "left_ankle", "right_ankle")
)

Point = tuple[int, int]
Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class AlertInfo:
    alert_since_t: float
    first_person_t: float | None
    lang: Lang

    @property
    def banner_text(self) -> str:
        if self.first_person_t is None:  # no measured start: claim no duration
            return state_text(State.ALERT, self.lang)
        seconds = fmt_seconds(self.alert_since_t - self.first_person_t, self.lang)
        return ui("alert_banner", self.lang, seconds=seconds)


def fit_banner(text: str, width: int) -> Font:
    return fit_font(
        text, SANS, "Bold", theme.BANNER_PX, theme.BANNER_MIN_PX, width - 2 * theme.MARGIN
    )


def held_opacity(held: int, hold_lost_frames: int) -> float:
    return max(0.0, 1.0 - held / (hold_lost_frames + 1))


def visible_joints(
    person: Person, to_display: Callable[[float, float], Point], min_conf: float
) -> dict[int, Point]:
    return {i: to_display(x, y) for i, (x, y, conf) in enumerate(person.kpts) if conf >= min_conf}


def skeleton_segments(points: dict[int, Point]) -> tuple[list[tuple[Point, Point]], set[int]]:
    """The lines to draw between visible joints, and the joints that are on one of them."""
    edges = [(a, b) for a, b in COCO17_EDGES if a in points and b in points]
    segments = [(points[a], points[b]) for a, b in edges]
    linked = {joint for edge in edges for joint in edge}
    if _NOSE in points and all(s in points for s in _SHOULDERS):
        left, right = (points[s] for s in _SHOULDERS)
        neck = (round((left[0] + right[0]) / 2), round((left[1] + right[1]) / 2))
        segments.append((points[_NOSE], neck))
        linked.add(_NOSE)
    return segments, linked


def _iou(a: Box, b: Box) -> float:
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    both = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both
    return both / union


def unreported(provisional: Sequence[Person], persons: Sequence[Person]) -> list[Person]:
    """The provisional detections that are not already shown as a reported person."""
    return [
        p
        for p in provisional
        if all(_iou(p.box_xyxy, q.box_xyxy) <= theme.PROVISIONAL_MAX_IOU for q in persons)
    ]


def count_skeletons(
    persons: Sequence[Person], provisional: Sequence[Person], min_conf: float, hold: int
) -> tuple[int, int]:
    """How many reported and provisional skeletons a frame shows."""

    def drawn(person: Person) -> bool:
        points = visible_joints(person, lambda x, y: (round(x), round(y)), min_conf)
        return held_opacity(person.held, hold) > 0 and bool(skeleton_segments(points)[0])

    return (
        sum(map(drawn, persons)),
        sum(map(drawn, unreported(provisional, persons))),
    )


def blend_mask(image: np.ndarray, mask: np.ndarray, color: theme.RGB) -> None:
    """Paint `color` onto `image` in place, using the single-channel `mask` as alpha."""
    x, y, w, h = cv2.boundingRect(mask)
    if not w:
        return
    alpha = mask[y : y + h, x : x + w, None].astype(np.uint16)
    target = image[y : y + h, x : x + w]
    target[:] = (target * (255 - alpha) + np.array(color, np.uint16) * alpha + 127) // 255


def _add_glow(image: np.ndarray, mask: np.ndarray, color: theme.RGB) -> None:
    x, y, w, h = cv2.boundingRect(mask)
    if not w:
        return
    pad = int(3 * theme.GLOW_SIGMA)
    x0, y0 = max(x - pad, 0), max(y - pad, 0)
    x1, y1 = min(x + w + pad, image.shape[1]), min(y + h + pad, image.shape[0])
    glow = cv2.GaussianBlur(mask[y0:y1, x0:x1], (0, 0), theme.GLOW_SIGMA)
    layer = np.minimum(glow[..., None] * (np.array(color, np.float32) * theme.GLOW_GAIN / 255), 255)
    target = image[y0:y1, x0:x1]
    target[:] = cv2.add(target, layer.astype(np.uint8))


class Vignette:
    """A light darkening toward the corners; the gain map is computed once per size."""

    def __init__(self) -> None:
        self._maps: dict[tuple[int, int], np.ndarray] = {}

    def __call__(self, picture: np.ndarray) -> np.ndarray:
        h, w = picture.shape[:2]
        gain = self._maps.get((h, w))
        if gain is None:
            ys = np.linspace(-1, 1, h, dtype=np.float32)[:, None]
            xs = np.linspace(-1, 1, w, dtype=np.float32)[None, :]
            radius = np.clip((xs**2 + ys**2) / 2, 0, 1)
            values = np.round(255 * (1 - theme.VIGNETTE_STRENGTH * radius**1.5)).astype(np.uint8)
            gain = self._maps[(h, w)] = cv2.merge([values] * 3)
        return cv2.multiply(picture, gain, scale=1 / 255)


class VideoOverlay:
    """Draws on the video region. Holds the motion trail of every visible track."""

    def __init__(
        self,
        *,
        trail_s: float,
        min_keypoint_conf: float,
        hold_lost_frames: int,
        lang: Lang = "da",
        zone_fill_max_area: float = 0.25,
    ) -> None:
        self.lang = lang
        self.zone_fill_max_area = zone_fill_max_area
        self.trail_s = trail_s
        self.min_keypoint_conf = min_keypoint_conf
        self.hold_lost_frames = hold_lost_frames
        self._trails: dict[int, deque[tuple[float, dict[int, Point]]]] = {}

    def draw(
        self,
        frame_rgb_display: np.ndarray,
        persons: Sequence[Person],
        *,
        state: State,
        analysing: bool,
        t: float,
        scale: float,
        zones: Zones,
        active_cues: Sequence[CueName],
        alert: AlertInfo | None,
        flash_progress: float,
        origin: Point = (0, 0),
        provisional: Sequence[Person] = (),
    ) -> np.ndarray:
        """Return a drawn copy. Source pixel p lands on display pixel `origin + scale * p`."""
        image = frame_rgb_display.copy()
        color = theme.state_color(state, analysing)

        def to_display(x: float, y: float) -> Point:
            return round(origin[0] + x * scale), round(origin[1] + y * scale)

        if zones.entry is not None:
            self._zone(
                image,
                np.array([to_display(x, y) for x, y in zones.entry], np.int32),
                color if CueName.IN_ENTRY_ZONE in active_cues else None,
                ui("zone_entry", self.lang),
                theme.BANNER_H if alert is not None else 0,
                (
                    origin[0],
                    origin[1],
                    image.shape[1] - origin[0],
                    image.shape[0] - origin[1],
                ),
                self.zone_fill_max_area,
            )
        early = unreported(provisional, persons)
        self._draw_skeletons(
            image,
            early,
            [visible_joints(p, to_display, self.min_keypoint_conf) for p in early],
            scale,
            theme.NEUTRAL,
            theme.PROVISIONAL_OPACITY,
        )
        joints = [visible_joints(p, to_display, self.min_keypoint_conf) for p in persons]
        self._draw_trails(image, persons, joints, t, color)
        self._draw_skeletons(image, persons, joints, scale, color)
        for person in persons:
            self._bracket(image, person, to_display, color, alert is not None)
        if alert is not None:
            strength = (1 - min(max(flash_progress, 0.0), 1.0)) ** 2
            self._glow_border(image, strength)
            self._banner(image, alert.banner_text)
            self._border(image, strength)
        return image

    @staticmethod
    def _zone(
        image: np.ndarray,
        polygon: np.ndarray,
        fill: theme.RGB | None,
        label: str,
        top: int,
        picture: tuple[int, int, int, int],
        fill_max_area: float,
    ) -> None:
        """`picture` is (x0, y0, x1, y1) of the camera picture inside `image`."""
        x0, y0, x1, y1 = picture
        # A large zone would tint half the picture: it keeps outline and label only.
        if fill is not None and cv2.contourArea(polygon) <= fill_max_area * (x1 - x0) * (y1 - y0):
            mask = np.zeros(image.shape[:2], np.uint8)
            cv2.fillPoly(mask, [polygon], round(255 * theme.ZONE_FILL), cv2.LINE_AA)
            blend_mask(image, mask, fill)
        outline = np.zeros(image.shape[:2], np.uint8)
        alpha = round(255 * theme.ZONE_LINE_ALPHA)
        near = theme.ZONE_BORDER_PX
        for a, b in zip(polygon, np.roll(polygon, -1, axis=0), strict=True):
            along_border = any(
                abs(int(a[axis]) - edge) <= near and abs(int(b[axis]) - edge) <= near
                for axis, edge in ((0, x0), (0, x1), (1, y0), (1, y1))
            )
            if not along_border:
                cv2.line(outline, a.tolist(), b.tolist(), alpha, 2, cv2.LINE_AA)
        blend_mask(image, outline, theme.TEXT_DIM)
        font = load_font(MONO, "Medium", theme.ZONE_LABEL_PX)
        pad = theme.ZONE_LABEL_PAD
        width, height = measure(label, font)
        left, upper = polygon.min(axis=0)
        x = min(max(int(left) + pad, pad), image.shape[1] - width - pad)
        y = min(max(int(upper), top) + pad, image.shape[0] - height - pad)
        edge = theme.ZONE_PLATE_PAD
        plate = image[y - edge : y + height + edge, x - edge : x + width + edge]
        shade = np.full(plate.shape[:2], round(255 * theme.ZONE_PLATE_ALPHA), np.uint8)
        blend_mask(plate, shade, theme.BACKGROUND)
        blit_text(
            image,
            (x, y + height / 2),
            label,
            font,
            theme.TEXT_DIM,
            "lm",
            opacity=theme.ZONE_LINE_ALPHA,
        )

    def _draw_trails(
        self,
        image: np.ndarray,
        persons: Sequence[Person],
        joints: Sequence[dict[int, Point]],
        t: float,
        color: theme.RGB,
    ) -> None:
        present = {p.track_id for p in persons}
        self._trails = {k: v for k, v in self._trails.items() if k in present}
        mask = np.zeros(image.shape[:2], np.uint8)
        for person, points in zip(persons, joints, strict=True):
            trail = self._trails.setdefault(person.track_id, deque())
            if not trail or t > trail[-1][0]:  # a repeated source frame adds nothing
                trail.append((t, {j: points[j] for j in _TRAIL_JOINTS if j in points}))
            while trail and t - trail[0][0] > self.trail_s + 1e-9:
                trail.popleft()
            if self.trail_s <= 0:
                continue
            opacity = held_opacity(person.held, self.hold_lost_frames) * theme.TRAIL_ALPHA
            entries = list(trail)
            for (ta, a), (_, b) in zip(entries, entries[1:], strict=False):
                value = round(255 * opacity * max(0.0, 1 - (t - ta) / self.trail_s))
                for joint in a.keys() & b.keys() & points.keys():
                    if value:
                        cv2.line(mask, a[joint], b[joint], value, 2, cv2.LINE_AA)
        blend_mask(image, mask, color)

    def _draw_skeletons(
        self,
        image: np.ndarray,
        persons: Sequence[Person],
        joints: Sequence[dict[int, Point]],
        scale: float,
        color: theme.RGB,
        opacity: float = 1.0,
    ) -> None:
        edges = np.zeros(image.shape[:2], np.uint8)
        dots = np.zeros(image.shape[:2], np.uint8)
        for person, points in zip(persons, joints, strict=True):
            value = round(255 * opacity * held_opacity(person.held, self.hold_lost_frames))
            if not value:
                continue
            box_h = (person.box_xyxy[3] - person.box_xyxy[1]) * scale
            width = int(
                np.clip(
                    round(box_h / theme.BOX_HEIGHT_PER_PX),
                    theme.LINE_WIDTH_MIN,
                    theme.LINE_WIDTH_MAX,
                )
            )
            segments, linked = skeleton_segments(points)
            for a, b in segments:
                cv2.line(edges, a, b, value, width, cv2.LINE_AA)
            for joint in linked:
                cv2.circle(dots, points[joint], width, value, -1, cv2.LINE_AA)
        _add_glow(image, edges, color)
        blend_mask(image, edges, color)
        blend_mask(image, dots, theme.WHITE)

    def _bracket(
        self,
        image: np.ndarray,
        person: Person,
        to_display,  # noqa: ANN001
        color: theme.RGB,
        alerted: bool,
    ) -> None:
        opacity = held_opacity(person.held, self.hold_lost_frames)
        if not opacity:
            return
        h, w = image.shape[:2]
        x0, y0 = to_display(*person.box_xyxy[:2])
        x1, y1 = to_display(*person.box_xyxy[2:])
        inset = theme.BRACKET_W + 2
        top = theme.BANNER_H + theme.BANNER_CLEARANCE if alerted else inset
        x0, x1 = max(x0, inset), min(x1, w - 1 - inset)
        y0, y1 = max(y0, top), min(y1, h - 1 - inset)
        if x1 <= x0 or y1 <= y0:
            return
        length = max(4, min(theme.BRACKET_LEN, (x1 - x0) // 4, (y1 - y0) // 4))
        mask = np.zeros((h, w), np.uint8)
        value = round(255 * opacity)
        for x, dx in ((x0, length), (x1, -length)):
            for y, dy in ((y0, length), (y1, -length)):
                corner = np.array([(x + dx, y), (x, y), (x, y + dy)], np.int32)
                cv2.polylines(mask, [corner], False, value, theme.BRACKET_W, cv2.LINE_AA)
        blend_mask(image, mask, color)

        label = f"P{person.track_id}"
        font = load_font(MONO, "Bold", theme.TRACK_TAG_PX)
        plate_w, plate_h = measure(label, font)[0] + 16, theme.TRACK_TAG_PX + 10
        plate_y = y0 - plate_h - 4
        plate_x = x0
        if plate_y < top - inset:  # no room above the box: move inside it
            plate_y, plate_x = y0 + 8, x0 + 8
        plate = image[plate_y : plate_y + plate_h, plate_x : plate_x + plate_w]
        plate[:] = (
            plate * (1 - 0.7 * opacity) + np.array(theme.BACKGROUND) * 0.7 * opacity
        ).astype(np.uint8)
        blit_text(
            image, (plate_x + 8, plate_y + plate_h / 2), label, font, color, "lm", opacity=opacity
        )

    @staticmethod
    def _banner(image: np.ndarray, text: str) -> None:
        width = image.shape[1]
        image[: theme.BANNER_H] = theme.ALERT
        blit_text(
            image,
            (width / 2, theme.BANNER_H / 2),
            text,
            fit_banner(text, width),
            theme.WHITE,
            "mm",
        )

    @staticmethod
    def _glow_border(image: np.ndarray, strength: float) -> None:
        h, w = image.shape[:2]
        if strength > 0:
            ys = np.minimum(np.arange(h), np.arange(h)[::-1])[:, None]
            xs = np.minimum(np.arange(w), np.arange(w)[::-1])[None, :]
            falloff = np.clip(1 - np.minimum(xs, ys) / theme.FLASH_GLOW_W, 0, 1) ** 2
            mask = np.round(255 * theme.FLASH_GLOW_ALPHA * strength * falloff).astype(np.uint8)
            blend_mask(image, mask, theme.ALERT)

    @staticmethod
    def _border(image: np.ndarray, strength: float) -> None:
        """A wide border on the alert frame that eases out to a thin one."""
        h, w = image.shape[:2]
        border = round(
            theme.STEADY_BORDER_W + (theme.FLASH_BORDER_W - theme.STEADY_BORDER_W) * strength
        )
        image[:border] = image[h - border :] = theme.ALERT
        image[:, :border] = image[:, w - border :] = theme.ALERT
