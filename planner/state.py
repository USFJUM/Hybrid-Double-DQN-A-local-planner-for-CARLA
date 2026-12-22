import math

import carla
import numpy as np

from .geometry import angle_difference, clamp, local_xy, yaw_rad

BASE_SIZE = 12 + 8 + 32
CANDIDATE_FEATURES = 5


def state_size(cfg):
    return BASE_SIZE + cfg.max_candidates * CANDIDATE_FEATURES


def build_state(ego, carla_map, graph, candidates, grid, cfg):
    tf, vel = ego.get_transform(), ego.get_velocity()
    speed = math.sqrt(vel.x ** 2 + vel.y ** 2 + vel.z ** 2)
    yaw = yaw_rad(tf)
    wp = carla_map.get_waypoint(tf.location, project_to_road=True,
                                lane_type=carla.LaneType.Driving)
    err = angle_difference(yaw, yaw_rad(wp.transform))
    ego_f = [
        clamp(speed / 20, 0, 1.5), math.sin(yaw), math.cos(yaw),
        math.sin(err), math.cos(err), clamp(wp.lane_width / 5, 0, 1.5),
        clamp(wp.lane_id / 5, -1, 1), (wp.road_id % 100) / 100,
        clamp(vel.x / 20, -1, 1), clamp(vel.y / 20, -1, 1),
        clamp(vel.z / 5, -1, 1), clamp(grid.clearance(0, 0) / 10, -1, 1),
    ]
    feats = np.zeros((cfg.max_candidates, CANDIDATE_FEATURES), dtype=np.float32)
    mask = np.zeros(cfg.max_candidates, dtype=np.float32)
    for i, key in enumerate(candidates):
        target = graph.nodes[key]
        x, y = local_xy(tf, target.transform.location)
        clear = grid.clearance(x, y)
        feats[i] = [
            clamp(x / cfg.candidate_max_distance, -1, 1), clamp(y / cfg.grid_side, -1, 1),
            clamp(math.hypot(x, y) / cfg.candidate_max_distance, 0, 1.5),
            math.sin(angle_difference(yaw_rad(target.transform), yaw)),
            clamp(clear / 8, -1, 1),
        ]
        mask[i] = float(clear >= cfg.ego_radius)
    state = np.concatenate([ego_f, grid.feature_vector(), feats.ravel()])
    return state.astype(np.float32), mask
