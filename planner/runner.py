import argparse
import math
import random
import time
from pathlib import Path

import carla
import numpy as np
import torch

from .astar import astar_q_guided, road_point_is_valid
from .carla_utils import connect, load_town, spawn_ego, spawn_traffic, stop_server
from .config import Config
from .control import PIDPathFollower, remaining_path
from .dqn import DoubleDQN
from .geometry import (angle_difference, distance_xy, local_xy, path_length,
                       path_smoothness, trajectory_ade_fde, yaw_rad)
from .graph import LocalWaypointGraph
from .metrics import MetricsLogger
from .report import print_report
from .visual import ThirdPersonView, draw_scene, follow_car
from .obstacles import LocalOccupancyGrid
from .state import build_state, state_size


def nominal_reference(carla_map, location, cfg):
    wp = carla_map.get_waypoint(location, project_to_road=True,
                                lane_type=carla.LaneType.Driving)
    points = [wp.transform.location]
    for _ in range(int(cfg.local_reference_distance / cfg.graph_step)):
        choices = wp.next(cfg.graph_step)
        if not choices:
            break
        yaw = yaw_rad(wp.transform)
        wp = min(choices, key=lambda n: abs(angle_difference(yaw_rad(n.transform), yaw)))
        points.append(wp.transform.location)
    return points


def run_episode(episode, world, ego, agent, logger, cfg, training, visual=False):
    carla_map = world.get_map()
    grid = LocalOccupancyGrid(cfg)
    controller = PIDPathFollower(cfg)
    collisions = []
    sensor = world.spawn_actor(
        world.get_blueprint_library().find("sensor.other.collision"),
        carla.Transform(), attach_to=ego)
    sensor.listen(collisions.append)
    plan_every = max(1, round(cfg.planning_period / cfg.fixed_delta))
    previous, path = None, []
    drive_path, path_age = [], 0.0
    view = None
    offroad_before, offroad_pending, offroad_distance, total = False, False, 0.0, 0.0
    last_loc = ego.get_location()
    try:
        if visual and cfg.third_person:
            view = ThirdPersonView(world, ego)
        for tick in range(int(cfg.episode_seconds / cfg.fixed_delta)):
            tick_start = time.perf_counter()
            frame = world.tick()
            if visual and not cfg.third_person:
                follow_car(world, ego)
            loc = ego.get_location()
            collided = bool(collisions)
            offroad = not road_point_is_valid(carla_map, loc)
            offroad_pending |= offroad and not offroad_before
            offroad_before = offroad
            if offroad:
                offroad_distance += distance_xy(last_loc, loc)
            last_loc = loc

            # Plan on schedule, and always on a collision so the penalty is learned.
            if tick % plan_every == 0 or collided:
                start_time = time.perf_counter()
                tf = ego.get_transform()
                grid.update(world, ego)
                graph = LocalWaypointGraph(cfg)
                start, candidates = graph.build(carla_map, tf)
                state, mask = build_state(ego, carla_map, graph, candidates, grid, cfg)
                action, q = agent.act(state, mask, training)
                found, expanded = None, 0
                if action is not None:
                    # If the chosen goal is blocked, try the others, best Q first.
                    others = sorted((i for i in range(len(candidates))
                                     if mask[i] and i != action), key=lambda i: -q[i])
                    for goal in [action] + others:
                        found, count = astar_q_guided(
                            graph, start, candidates[goal], tf, carla_map,
                            grid, candidates, q, cfg)
                        expanded += count
                        if found:
                            action = goal
                            break
                ms = (time.perf_counter() - start_time) * 1000.0

                path = [w.transform.location for w in found] if found else []
                ade = fde = float("nan")
                smooth = length = 0.0
                clear = grid.clearance(0, 0) - cfg.ego_radius
                if len(path) >= 2:
                    ade, fde = trajectory_ade_fde(
                        path, nominal_reference(carla_map, tf.location, cfg))
                    smooth, length = path_smoothness(path), path_length(path)
                    clear = min(grid.clearance(*local_xy(tf, p)) for p in path) - cfg.ego_radius

                if visual and view is None:
                    draw_scene(world, ego, graph, candidates, path, grid,
                               cfg.planning_period)
                blocker = ""
                if len(path) < 2:
                    ahead = [o for o in grid.obstacles if o.x > 0]
                    if ahead:
                        o = min(ahead, key=lambda o: math.hypot(o.x, o.y))
                        blocker = f"{o.name} x={o.x:.1f} y={o.y:.1f}"
                # A single failed plan must not stop the car: follow the last path
                # for up to 1.5 s, only while it is still free of obstacles.
                if len(path) >= 2:
                    drive_path, path_age = path, 0.0
                v = ego.get_velocity()

                reward = 0.0
                if previous is not None:
                    p_state, p_action, p_target, p_dist, p_ade, p_smooth = previous
                    if p_target is not None:
                        reward += cfg.reward_progress * (p_dist - distance_xy(loc, p_target))
                    reward -= cfg.reward_compute * ms
                    reward -= cfg.reward_deviation * (p_ade if math.isfinite(p_ade) else 0.0)
                    reward -= cfg.reward_smoothness * p_smooth
                    reward -= cfg.reward_collision * collided
                    reward -= cfg.reward_offroad * offroad_pending
                    if training:
                        agent.remember(p_state, p_action, reward, state, mask,
                                       float(collided or offroad))
                        agent.learn()
                    total += reward

                target = path[-1] if len(path) >= 2 else None
                previous = None if action is None else (
                    state, action, target,
                    distance_xy(loc, target) if target else 0.0, ade, smooth)
                logger.log({
                    "episode": episode, "sim_time_s": tick * cfg.fixed_delta,
                    "planning_time_ms": ms, "astar_expanded_nodes": expanded,
                    "graph_nodes": len(graph.nodes), "candidate_count": len(candidates),
                    "path_length_m": length, "ADE_m": ade, "FDE_m": fde,
                    "minimum_clearance_m": clear, "smoothness_rad": smooth,
                    "collision_event": int(collided), "offroad_event": int(offroad_pending),
                    "offroad_distance_m": offroad_distance,
                    "local_plan_success": int(target is not None),
                    "epsilon": agent.epsilon() if training else 0.0,
                    "dqn_loss": agent.loss_value, "reward": reward,
                    "speed_kmh": 3.6 * math.hypot(v.x, v.y), "blocker": blocker})
                offroad_pending = False
                if view is None and len(logger.rows) % cfg.print_every == 0:
                    print(f"ep={episode} t={tick * cfg.fixed_delta:6.1f}s plan={ms:6.1f}ms "
                          f"path={length:5.1f}m reward={total:8.1f}")

            if collided:
                print("Collision: episode ended.")
                break
            if len(path) < 2:
                path_age += cfg.fixed_delta
                if tick % plan_every == 0:
                    drive_path = (remaining_path(drive_path, ego.get_transform(), grid)
                                  if path_age <= 1.5 else [])
            command = controller.control(ego, drive_path)
            ego.apply_control(command)
            if view is not None:
                tf, v = ego.get_transform(), ego.get_velocity()
                if len(drive_path) < 2:
                    status = "STOPPING / WAITING: no free path"
                else:
                    status = "BRAKING" if command.brake > 0.05 else "DRIVING"
                view.render(frame, [p for p in drive_path if local_xy(tf, p)[0] > 0], [
                    f"model: {cfg.model_name}   map: {cfg.town}   cars: {cfg.num_vehicles}",
                    f"speed: {3.6 * math.hypot(v.x, v.y):.0f} km/h   {status}",
                    f"run {episode}   time {tick * cfg.fixed_delta:.0f} s"])
            if cfg.realtime_factor > 0:   # idle time lowers CPU use
                wait = cfg.fixed_delta / cfg.realtime_factor - (time.perf_counter() - tick_start)
                time.sleep(max(0.0, wait))
    finally:
        if view is not None:
            view.close()
        sensor.stop()
        sensor.destroy()
    if not cfg.third_person:
        print(f"Episode {episode} total reward: {total:.1f}")


def main():
    cfg = Config()
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--window", action="store_true", help="show the CARLA window")
    parser.add_argument("--view", action="store_true", help="third-person view window")
    parser.add_argument("--model", choices=["original", "finetuned"])
    parser.add_argument("--town", default=cfg.town)
    parser.add_argument("--finetune", action="store_true",
                        help="continue the saved model with 10 cars")
    parser.add_argument("--episodes", type=int, default=cfg.episodes)
    parser.add_argument("--seconds", type=float, default=cfg.episode_seconds)
    parser.add_argument("--vehicles", type=int, default=None)
    parser.add_argument("--carla-exe", default=cfg.carla_exe)
    args = parser.parse_args()
    cfg.episodes, cfg.episode_seconds = args.episodes, args.seconds
    cfg.carla_exe = args.carla_exe
    cfg.third_person = args.view
    cfg.town = args.town
    if args.view:
        cfg.planning_period = 0.1   # smoother updates while watching
    if args.vehicles is not None:
        cfg.num_vehicles = args.vehicles
    elif args.finetune or args.view:
        cfg.num_vehicles = 10

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(1)

    out = Path(__file__).resolve().parent.parent / cfg.output_dir
    out.mkdir(exist_ok=True)
    base = out / "double_dqn_local_astar.pt"
    tuned = out / "double_dqn_finetuned.pt"
    checkpoint = base
    if args.finetune:
        checkpoint = tuned
        cfg.learning_rate = 3e-5
        cfg.epsilon_start, cfg.epsilon_decay_steps = 0.2, 2000
    agent = DoubleDQN(state_size(cfg), cfg.max_candidates, cfg)

    source = None
    if args.finetune or args.eval_only:
        source = tuned if tuned.exists() else base
        if args.model:
            source = tuned if args.model == "finetuned" else base
        if not source.exists():
            raise RuntimeError(f"No saved model in {out}. Train first with main.py.")
    elif args.resume and base.exists():
        source = base
    if source is not None:
        agent.load(source)
        cfg.model_name = source.name
        print(f"Loaded model: {source.name}")
        if args.finetune:
            for group in agent.optimizer.param_groups:
                group["lr"] = cfg.learning_rate
            if source == base:
                agent.steps = 0   # restart exploration from 0.2
    elif base.exists():
        backup = out / f"backup_{int(time.time())}.pt"
        base.replace(backup)
        print(f"Old model kept as {backup.name} (use --resume to continue training).")

    client, process = connect(cfg, args.window)
    world, original, logger = None, None, None
    try:
        print(f"CARLA client {client.get_client_version()} / "
              f"server {client.get_server_version()}")
        world = load_town(client, cfg)
        original = world.get_settings()
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = cfg.fixed_delta
        settings.no_rendering_mode = not (args.window or args.view)
        world.apply_settings(settings)
        logger = MetricsLogger(out)

        for episode in range(1, cfg.episodes + 1):
            actors = []
            try:
                ego, point = spawn_ego(world, cfg)
                actors.append(ego)
                spawn_traffic(world, client, cfg, point, actors)
                for _ in range(20):   # let the cars settle on the road
                    world.tick()
                run_episode(episode, world, ego, agent, logger, cfg, not args.eval_only, args.window or args.view)
            finally:
                for actor in reversed(actors):
                    actor.destroy()
                world.tick()
                if not args.eval_only and agent.steps:
                    agent.save(checkpoint)
    except KeyboardInterrupt:
        print("Stopped by user.")
    finally:
        if logger is not None:
            if not args.view:
                print("\n===== SUMMARY =====")
                for key, value in logger.summary().items():
                    print(f"{key}: {value}")
                print(f"metrics: {logger.path}")
            logger.close()
            if not args.view:
                print_report(logger.path)
        try:
            if original is not None:
                world.apply_settings(original)
        finally:
            stop_server(process)
