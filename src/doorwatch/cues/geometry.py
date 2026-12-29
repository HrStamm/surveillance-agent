"""Pure 2D geometry on image points and COCO17 keypoints (x right, y down)."""

import math
from collections.abc import Sequence

from doorwatch.schemas import COCO17, Person

Point = tuple[float, float]
Keypoints = Sequence[tuple[float, float, float]]

NOSE = COCO17.index("nose")
L_EAR, R_EAR = COCO17.index("left_ear"), COCO17.index("right_ear")
L_SHOULDER, R_SHOULDER = COCO17.index("left_shoulder"), COCO17.index("right_shoulder")
L_WRIST, R_WRIST = COCO17.index("left_wrist"), COCO17.index("right_wrist")
L_HIP, R_HIP = COCO17.index("left_hip"), COCO17.index("right_hip")
L_KNEE, R_KNEE = COCO17.index("left_knee"), COCO17.index("right_knee")
L_ANKLE, R_ANKLE = COCO17.index("left_ankle"), COCO17.index("right_ankle")


def visible(kpts: Keypoints, index: int, min_conf: float) -> Point | None:
    x, y, conf = kpts[index]
    return (x, y) if conf >= min_conf else None


def point_in_polygon(pt: Point, polygon: Sequence[Point]) -> bool:
    """Even-odd ray casting; works for concave polygons."""
    x, y = pt
    inside = False
    for (x1, y1), (x2, y2) in zip(polygon, [*polygon[1:], *polygon[:1]], strict=True):
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside


def midpoint(a: Point, b: Point) -> Point:
    return ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)


def distance(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def angle_deg(a: Point, b: Point, c: Point) -> float | None:
    """Angle at `b` in degrees, 0..180. None when `a` or `c` coincides with `b`."""
    ux, uy = a[0] - b[0], a[1] - b[1]
    vx, vy = c[0] - b[0], c[1] - b[1]
    if (ux, uy) == (0, 0) or (vx, vy) == (0, 0):
        return None
    return math.degrees(math.atan2(abs(ux * vy - uy * vx), ux * vx + uy * vy))


def _mid_visible(kpts: Keypoints, left: int, right: int, min_conf: float) -> Point | None:
    """Midpoint of two joints, or the one that is visible."""
    a, b = visible(kpts, left, min_conf), visible(kpts, right, min_conf)
    if a is not None and b is not None:
        return midpoint(a, b)
    return a if a is not None else b


def torso_length(kpts: Keypoints, min_conf: float) -> float | None:
    """Mid-shoulder to mid-hip, falling back to one side of the body."""
    ls, rs = visible(kpts, L_SHOULDER, min_conf), visible(kpts, R_SHOULDER, min_conf)
    lh, rh = visible(kpts, L_HIP, min_conf), visible(kpts, R_HIP, min_conf)
    if ls and rs and lh and rh:
        length = distance(midpoint(ls, rs), midpoint(lh, rh))
    elif ls and lh:
        length = distance(ls, lh)
    elif rs and rh:
        length = distance(rs, rh)
    else:
        return None
    return length or None


def knee_angles(kpts: Keypoints, min_conf: float) -> tuple[float | None, float | None]:
    """(left, right) hip-knee-ankle angles; None when a joint is not visible."""

    def one(hip: int, knee: int, ankle: int) -> float | None:
        a, b, c = (visible(kpts, i, min_conf) for i in (hip, knee, ankle))
        return None if a is None or b is None or c is None else angle_deg(a, b, c)

    return one(L_HIP, L_KNEE, L_ANKLE), one(R_HIP, R_KNEE, R_ANKLE)


def hip_height_norm(kpts: Keypoints, min_conf: float, torso: float | None) -> float | None:
    """Vertical distance from mid-hip to mid-ankle in torso lengths."""
    hip = _mid_visible(kpts, L_HIP, R_HIP, min_conf)
    ankle = _mid_visible(kpts, L_ANKLE, R_ANKLE, min_conf)
    if hip is None or ankle is None or not torso:
        return None
    return abs(ankle[1] - hip[1]) / torso


def yaw_proxy(kpts: Keypoints, min_conf: float) -> float | None:
    """(nose.x - mid_ear.x) / ear_distance, clamped to [-2, 2]."""
    nose, left, right = (visible(kpts, i, min_conf) for i in (NOSE, L_EAR, R_EAR))
    if nose is None or left is None or right is None:
        return None
    width = distance(left, right)
    if width == 0:
        return None
    return max(-2.0, min(2.0, (nose[0] - midpoint(left, right)[0]) / width))


def foot_point(person: Person, min_conf: float) -> Point:
    """Mid-ankle (or the visible ankle), else the bottom centre of the box."""
    ankle = _mid_visible(person.kpts, L_ANKLE, R_ANKLE, min_conf)
    if ankle is not None:
        return ankle
    x1, _, x2, y2 = person.box_xyxy
    return ((x1 + x2) / 2, y2)
