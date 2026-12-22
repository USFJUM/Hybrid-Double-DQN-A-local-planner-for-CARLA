import csv
import time

import numpy as np

FIELDS = ["episode", "sim_time_s", "planning_time_ms", "astar_expanded_nodes",
          "graph_nodes", "candidate_count", "path_length_m", "ADE_m", "FDE_m",
          "minimum_clearance_m", "smoothness_rad", "collision_event", "offroad_event",
          "offroad_distance_m", "local_plan_success", "epsilon", "dqn_loss", "reward",
          "speed_kmh", "blocker"]


class MetricsLogger:
    def __init__(self, output_dir):
        self.path = output_dir / f"metrics_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        self.file = self.path.open("w", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.file, fieldnames=FIELDS)
        self.writer.writeheader()
        self.rows = []

    def log(self, row):
        self.writer.writerow(row)
        self.file.flush()
        self.rows.append(row)

    def summary(self):
        out = {"planning_cycles": len(self.rows)}
        for key in ("planning_time_ms", "astar_expanded_nodes", "ADE_m", "FDE_m",
                    "path_length_m", "minimum_clearance_m", "smoothness_rad",
                    "collision_event", "offroad_event", "local_plan_success"):
            vals = [r[key] for r in self.rows if np.isfinite(r[key])]
            out["mean_" + key] = float(np.mean(vals)) if vals else float("nan")
        return out

    def close(self):
        self.file.close()
