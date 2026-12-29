"""Every colour, size and position of the rendered frame, in one place (spec 9.1 and 9.2)."""

from typing import NamedTuple

from doorwatch.schemas import State

RGB = tuple[int, int, int]


class Rect(NamedTuple):
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def w(self) -> int:
        return self.x1 - self.x0

    @property
    def h(self) -> int:
        return self.y1 - self.y0

    @property
    def cy(self) -> int:
        return (self.y0 + self.y1) // 2


BACKGROUND: RGB = (0x0B, 0x0F, 0x14)
PANEL: RGB = (0x11, 0x18, 0x21)
LINE: RGB = (0x22, 0x30, 0x41)
TEXT: RGB = (0xF2, 0xF5, 0xF8)
TEXT_DIM: RGB = (0x8B, 0x9A, 0xAB)
NEUTRAL: RGB = (0x5C, 0xC8, 0xFF)
NORMAL: RGB = (0x2E, 0xE5, 0x9D)
SUSPICIOUS: RGB = (0xFF, 0xB0, 0x20)
ALERT: RGB = (0xFF, 0x3B, 0x4E)
WHITE: RGB = (255, 255, 255)

_STATE_COLORS: dict[State, RGB] = {
    State.IDLE: TEXT_DIM,
    State.NORMAL: NORMAL,
    State.SUSPICIOUS: SUSPICIOUS,
    State.ALERT: ALERT,
}


def state_color(state: State, analysing: bool) -> RGB:
    return NEUTRAL if analysing else _STATE_COLORS[state]


CANVAS_W = 1080
CANVAS_H = 1350
MARGIN = 48
INNER_W = CANVAS_W - 2 * MARGIN

# Regions
HEADER_CY = 84
VIDEO = Rect(0, 140, CANVAS_W, 748)
STATUS = Rect(MARGIN, 776, CANVAS_W - MARGIN, 868)
ACTIVITY = Rect(MARGIN, 884, CANVAS_W - MARGIN, 976)
RISK = Rect(MARGIN, 1004, CANVAS_W - MARGIN, 1036)
CHIPS = Rect(MARGIN, 1064, CANVAS_W - MARGIN, 1116)
TIMELINE = Rect(MARGIN, 1144, CANVAS_W - MARGIN, 1196)
TIMELINE_BAR = Rect(MARGIN, 1154, CANVAS_W - MARGIN, 1168)
TIMELINE_LABEL_CY = 1186
FOOTER = Rect(MARGIN, 1244, CANVAS_W - MARGIN, 1296)

# Header
CAMERA_PX = 30
TIMECODE_PX = 30
TAG_PX = 28
REC_DOT_R = 9
REC_BLINK_S = 0.5

# Status
CHIP_PX = 46
CHIP_MIN_PX = 28
CHIP_PAD_X = 34
CHIP_RADIUS = 18
CONF_BLOCK_W = 200
CONF_GAP = 32
CONF_LABEL_PX = 22
CONF_VALUE_PX = 46

# Activity, risk, cue chips, footer
ACTIVITY_PX = 68
ACTIVITY_MIN_PX = 36
LABEL_PX = 22
RISK_BAR_H = 16
RISK_LABEL_GAP = 24
RISK_TINT = 0.18
CUE_PX = 26
CUE_PAD_X = 20
CUE_GAP = 12
CUE_RADIUS = 12
TIME_PX = 22
PLAYHEAD_W = 3
FOOTER_PX = 24
FOOTER_MIN_PX = 14
FOOTER_LINE_H = 30

# On the video
GLOW_SIGMA = 6.0
GLOW_GAIN = 1.4
LINE_WIDTH_MIN = 2
LINE_WIDTH_MAX = 5
BOX_HEIGHT_PER_PX = 110.0  # display pixels of box height per pixel of line width
TRAIL_ALPHA = 0.85
PROVISIONAL_OPACITY = 0.45
PROVISIONAL_MAX_IOU = 0.3
BRACKET_LEN = 30
BRACKET_W = 3
TRACK_TAG_PX = 22
ZONE_FILL = 0.12
ZONE_LINE_ALPHA = 0.7
ZONE_LABEL_PX = 20
ZONE_LABEL_PAD = 8
ZONE_PLATE_PAD = 4
ZONE_PLATE_ALPHA = 0.7
ZONE_BORDER_PX = 2  # outline segments this close to the picture edge are not drawn
VIGNETTE_STRENGTH = 0.28
BANNER_H = 64
BANNER_PX = 34
BANNER_MIN_PX = 18
BANNER_CLEARANCE = 12  # brackets stay this far below the banner
FLASH_BORDER_W = 14
STEADY_BORDER_W = 3
FLASH_GLOW_W = 56
FLASH_GLOW_ALPHA = 0.6
