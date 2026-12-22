from collections import deque

import carla

from .geometry import distance_xy, local_xy


def waypoint_key(wp):
    loc = wp.transform.location
    return int(round(loc.x)), int(round(loc.y)), int(wp.lane_id)


class LocalWaypointGraph:
    """Local directed graph from waypoint.next() and permitted lane changes."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.nodes = {}   # key -> waypoint
        self.edges = {}   # key -> [(key, cost)]

    def build(self, carla_map, ego_tf):
        start = carla_map.get_waypoint(ego_tf.location, project_to_road=True,
                                       lane_type=carla.LaneType.Driving)
        if start is None:
            raise RuntimeError("Ego vehicle is not near a driving lane.")
        start_key = waypoint_key(start)
        self.nodes, self.edges = {start_key: start}, {start_key: []}
        queue = deque([start_key])

        while queue and len(self.nodes) < self.cfg.max_graph_nodes:
            key = queue.popleft()
            wp = self.nodes[key]
            successors = list(wp.next(self.cfg.graph_step))
            if wp.lane_change & carla.LaneChange.Left:
                successors.append(wp.get_left_lane())
            if wp.lane_change & carla.LaneChange.Right:
                successors.append(wp.get_right_lane())

            for nxt in successors:
                if nxt is None or nxt.lane_type != carla.LaneType.Driving:
                    continue
                loc = nxt.transform.location
                if distance_xy(ego_tf.location, loc) > self.cfg.graph_radius:
                    continue
                nk = waypoint_key(nxt)
                if nk == key:
                    continue
                if nk not in self.nodes:
                    self.nodes[nk], self.edges[nk] = nxt, []
                    queue.append(nk)
                if all(k != nk for k, _ in self.edges[key]):
                    self.edges[key].append((nk, max(0.1, distance_xy(wp.transform.location, loc))))

        ranked = []
        for key, wp in self.nodes.items():
            x, y = local_xy(ego_tf, wp.transform.location)
            d = (x * x + y * y) ** 0.5
            if (key != start_key and x > 2.0 and
                    self.cfg.candidate_min_distance <= d <= self.cfg.candidate_max_distance):
                ranked.append((abs(y), d, key))
        ranked.sort()
        return start_key, [k for _, _, k in ranked[:self.cfg.max_candidates]]
