import math

import carla

from .geometry import clamp, distance_xy, local_xy


class PIDPathFollower:
    def __init__(self, cfg):
        self.cfg = cfg
        self.integral = 0.0
        self.prev_error = 0.0
        self.steer = 0.0

    def control(self, ego, path):
        cfg, dt = self.cfg, self.cfg.fixed_delta
        if len(path) < 2:
            return carla.VehicleControl(throttle=0.0, brake=0.65)
        tf, vel = ego.get_transform(), ego.get_velocity()
        target = next((p for p in path[1:]
                       if distance_xy(tf.location, p) >= cfg.waypoint_lookahead), path[-1])
        x, y = local_xy(tf, target)
        steer = clamp(1.8 * math.atan2(y, max(0.01, x)), -cfg.max_steer, cfg.max_steer)
        error = cfg.target_speed_kmh - 3.6 * math.sqrt(vel.x ** 2 + vel.y ** 2 + vel.z ** 2)
        self.integral = clamp(self.integral + error * dt, -20.0, 20.0)
        cmd = 0.025 * error + 0.001 * self.integral + 0.0002 * (error - self.prev_error) / dt
        self.prev_error = error
        self.steer = 0.6 * self.steer + 0.4 * steer   # no sudden wheel jumps
        return carla.VehicleControl(throttle=clamp(cmd, 0.0, cfg.throttle_limit),
                                    brake=clamp(-cmd, 0.0, cfg.brake_limit), steer=self.steer)


def remaining_path(path, tf, grid):
    """The part of the last path still ahead of the car, or [] if now blocked."""
    ahead = [p for p in path if local_xy(tf, p)[0] > 0.5]
    if len(ahead) < 2 or not all(grid.segment_is_free(tf, a, b)
                                 for a, b in zip(ahead, ahead[1:])):
        return []
    return ahead
