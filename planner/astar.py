import heapq

import carla
import numpy as np

from .geometry import distance_xy, local_xy


def road_point_is_valid(carla_map, location) -> bool:
    wp = carla_map.get_waypoint(location, project_to_road=True,
                                lane_type=carla.LaneType.Driving)
    return wp is not None and distance_xy(location, wp.transform.location) <= max(
        0.5, wp.lane_width * 0.5)


def astar_q_guided(graph, start, goal, ego_tf, carla_map, grid, candidates, q_values, cfg):
    """A* whose priority is g + h - beta * normalized_Q (not guaranteed optimal)."""
    q = np.asarray(q_values[:len(candidates)], dtype=np.float32)
    span = float(q.max() - q.min())
    q = (q - q.min()) / span if span > 1e-6 else np.zeros_like(q)
    prior = {k: float(v) for k, v in zip(candidates, q)}

    def loc(key):
        return graph.nodes[key].transform.location

    def node_prior(key):
        if key in prior:
            return prior[key]
        near = min(prior, key=lambda c: distance_xy(loc(key), loc(c)))
        return prior[near] if distance_xy(loc(key), loc(near)) <= 4.0 else 0.0

    heap = [(distance_xy(loc(start), loc(goal)), 0, start)]
    g, came, closed, counter = {start: 0.0}, {}, set(), 0
    while heap:
        _, _, cur = heapq.heappop(heap)
        if cur in closed:
            continue
        if cur == goal:
            path = [cur]
            while path[-1] in came:
                path.append(came[path[-1]])
            return [graph.nodes[k] for k in reversed(path)], len(closed)
        closed.add(cur)
        a = loc(cur)
        for nxt, cost in graph.edges.get(cur, []):
            if nxt in closed:
                continue
            b = loc(nxt)
            if not road_point_is_valid(carla_map, b) or not grid.segment_is_free(ego_tf, a, b):
                continue
            mid = carla.Location(x=(a.x + b.x) / 2, y=(a.y + b.y) / 2, z=(a.z + b.z) / 2)
            clear = grid.clearance(*local_xy(ego_tf, mid))
            risk = 0.0 if clear > 5.0 else 2.0 / max(0.25, clear)
            new_g = g[cur] + cost + risk
            if new_g < g.get(nxt, float("inf")):
                g[nxt], came[nxt] = new_g, cur
                counter += 1
                priority = new_g + distance_xy(b, loc(goal)) - cfg.beta_q_astar * node_prior(nxt)
                heapq.heappush(heap, (priority, counter, nxt))
    return None, len(closed)
