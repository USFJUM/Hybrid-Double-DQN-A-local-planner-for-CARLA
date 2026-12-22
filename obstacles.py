import math
from dataclasses import dataclass
from typing import List

import carla
import numpy as np

from .geometry import clamp, distance_xy, local_xy, yaw_rad


@dataclass
class Obstacle:
    x: float    # forward
    y: float    # right
    vx: float
    vy: float
    radius: float
    name: str = ""
    ax: float = 0.0    # half-length axis: long vehicles are three circles in a row
    ay: float = 0.0

    def distance(self, x, y) -> float:
        return min(math.hypot(x - self.x - k * self.ax, y - self.y - k * self.ay)
                   for k in (-1, 0, 1)) - self.radius


class LocalOccupancyGrid:
    def __init__(self, cfg):
        self.cfg = cfg
        self.obstacles: List[Obstacle] = []
        self.occupied = np.zeros(
            (int(math.ceil(cfg.grid_forward / cfg.grid_resolution)),
             int(math.ceil(2 * cfg.grid_side / cfg.grid_resolution))), dtype=np.uint8)

    def update(self, world, ego):
        cfg = self.cfg
        self.obstacles = []
        self.occupied.fill(0)
        ego_tf = ego.get_transform()
        yaw = yaw_rad(ego_tf)
        c, s = math.cos(yaw), math.sin(yaw)
        for actor in world.get_actors():
            if actor.id == ego.id or not actor.is_alive:
                continue
            dynamic = actor.type_id.startswith(("vehicle.", "walker."))
            if not (dynamic or actor.type_id.startswith("static.")):
                continue
            loc = actor.get_location()
            if distance_xy(ego_tf.location, loc) > cfg.grid_forward + cfg.grid_side + 8:
                continue
            x, y = local_xy(ego_tf, loc)
            if x < -5 or x > cfg.grid_forward + 5 or abs(y) > cfg.grid_side + 5:
                continue
            try:
                ext = actor.bounding_box.extent
                radius = clamp(min(ext.x, ext.y), 0.45, 2.0)
                length = clamp(max(ext.x, ext.y) - radius, 0.0, 4.0)
                heading = yaw_rad(actor.get_transform()) - yaw
            except Exception:
                radius, length, heading = 1.0, 0.0, 0.0
            vx = vy = 0.0
            if dynamic:
                v = actor.get_velocity()
                vx, vy = c * v.x + s * v.y, -s * v.x + c * v.y
            self.obstacles.append(Obstacle(x, y, vx, vy, radius + cfg.obstacle_margin,
                                           actor.type_id,
                                           length * math.cos(heading),
                                           length * math.sin(heading)))

        self.obstacles.sort(key=lambda o: math.hypot(o.x, o.y))
        self.obstacles = self.obstacles[:cfg.max_obstacles]

        res = cfg.grid_resolution
        xs = (np.arange(self.occupied.shape[0]) + 0.5) * res
        ys = (np.arange(self.occupied.shape[1]) + 0.5) * res - cfg.grid_side
        for ob in self.obstacles:
            r = ob.radius + cfg.ego_radius
            for k in (-1, 0, 1):
                cx, cy = ob.x + k * ob.ax, ob.y + k * ob.ay
                self.occupied[(xs[:, None] - cx) ** 2 + (ys[None, :] - cy) ** 2 <= r * r] = 1

    def clearance(self, x, y) -> float:
        return min((o.distance(x, y) for o in self.obstacles),
                   default=20.0)

    def point_is_free(self, ego_tf, loc) -> bool:
        cfg = self.cfg
        x, y = local_xy(ego_tf, loc)
        if 0 <= x < cfg.grid_forward:
            if abs(y) > cfg.grid_side:
                return False
            ix = int(x / cfg.grid_resolution)
            iy = int((y + cfg.grid_side) / cfg.grid_resolution)
            if iy < self.occupied.shape[1] and self.occupied[ix, iy]:
                return False
        return self.clearance(x, y) >= cfg.ego_radius

    def segment_is_free(self, ego_tf, a, b) -> bool:
        steps = max(1, int(math.ceil(distance_xy(a, b) / self.cfg.collision_check_step)))
        return all(
            self.point_is_free(ego_tf, carla.Location(
                x=a.x + i / steps * (b.x - a.x),
                y=a.y + i / steps * (b.y - a.y),
                z=a.z + i / steps * (b.z - a.z)))
            for i in range(steps + 1))

    def feature_vector(self) -> np.ndarray:
        sectors = np.zeros(8, dtype=np.float32)
        for o in self.obstacles:
            idx = int((math.atan2(o.y, o.x) % (2 * math.pi)) / (math.pi / 4)) % 8
            sectors[idx] = max(sectors[idx], 1.0 - min(math.hypot(o.x, o.y) / 30.0, 1.0))
        records = np.zeros((8, 4), dtype=np.float32)
        for i, o in enumerate(self.obstacles[:8]):
            records[i] = [clamp(o.x / 30, -1, 1), clamp(o.y / 20, -1, 1),
                          clamp(o.vx / 15, -1, 1), clamp(o.vy / 15, -1, 1)]
        return np.concatenate([sectors, records.ravel()])
