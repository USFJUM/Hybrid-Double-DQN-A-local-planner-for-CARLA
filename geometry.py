import math
from typing import Sequence, Tuple

import numpy as np


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def distance_xy(a, b) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def angle_difference(a, b) -> float:
    return (a - b + math.pi) % (2.0 * math.pi) - math.pi


def yaw_rad(transform) -> float:
    return math.radians(transform.rotation.yaw)


def local_xy(ego_tf, loc) -> Tuple[float, float]:
    """World -> ego frame. x is forward, y is right (CARLA convention)."""
    dx, dy = loc.x - ego_tf.location.x, loc.y - ego_tf.location.y
    c, s = math.cos(yaw_rad(ego_tf)), math.sin(yaw_rad(ego_tf))
    return c * dx + s * dy, -s * dx + c * dy


def resample_polyline(points: Sequence, count: int = 20) -> np.ndarray:
    xy = np.asarray([[p.x, p.y] for p in points], dtype=np.float64)
    seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    d = np.linspace(0.0, cum[-1], count)
    return np.stack([np.interp(d, cum, xy[:, 0]), np.interp(d, cum, xy[:, 1])], axis=1)


def trajectory_ade_fde(planned, reference):
    if len(planned) < 2 or len(reference) < 2:
        return float("nan"), float("nan")
    err = np.linalg.norm(resample_polyline(planned) - resample_polyline(reference), axis=1)
    return float(err.mean()), float(err[-1])


def path_length(points) -> float:
    return sum(distance_xy(points[i - 1], points[i]) for i in range(1, len(points)))


def path_smoothness(points) -> float:
    if len(points) < 3:
        return 0.0
    h = [math.atan2(b.y - a.y, b.x - a.x) for a, b in zip(points, points[1:])]
    return float(np.mean([abs(angle_difference(b, a)) for a, b in zip(h, h[1:])]))
