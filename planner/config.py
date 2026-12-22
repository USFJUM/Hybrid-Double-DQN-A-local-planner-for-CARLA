from dataclasses import dataclass


@dataclass
class Config:
    # >>> EDIT THIS: full path to CarlaUE4.exe on your laptop <<<
    carla_exe: str = r"C:\CARLA\CarlaUE4.exe"

    host: str = "localhost"
    port: int = 2000
    tm_port: int = 8000
    timeout: float = 60.0
    role_name: str = "hero"
    town: str = "Town02_Opt"       # small map = less GPU memory
    num_vehicles: int = 5
    fixed_delta: float = 0.05

    graph_step: float = 2.0
    graph_radius: float = 30.0
    max_graph_nodes: int = 450
    max_candidates: int = 16
    candidate_min_distance: float = 7.0
    candidate_max_distance: float = 24.0
    local_reference_distance: float = 25.0

    grid_resolution: float = 1.0
    grid_forward: float = 32.0
    grid_side: float = 18.0
    ego_radius: float = 1.25
    obstacle_margin: float = 0.45
    collision_check_step: float = 0.5
    max_obstacles: int = 24

    gamma: float = 0.98
    learning_rate: float = 1e-4
    batch_size: int = 64
    replay_capacity: int = 50000
    learning_starts: int = 200     # counted in planning decisions
    train_every: int = 2
    target_update_every: int = 500
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 5000
    beta_q_astar: float = 2.0
    gradient_clip: float = 5.0

    planning_period: float = 0.25  # simulation seconds
    target_speed_kmh: float = 20.0
    max_steer: float = 0.75
    waypoint_lookahead: float = 4.0
    throttle_limit: float = 0.65
    brake_limit: float = 0.8
    episodes: int = 5
    episode_seconds: float = 120.0

    reward_progress: float = 2.0
    reward_collision: float = 100.0
    reward_offroad: float = 35.0
    reward_deviation: float = 0.15
    reward_smoothness: float = 0.10
    reward_compute: float = 0.002

    seed: int = 7
    device: str = "cpu"            # the network is tiny; keeps the GPU for CARLA
    output_dir: str = "local_planner_output"
    print_every: int = 20
    realtime_factor: float = 1.0   # limits CPU load; 0 = run as fast as possible
