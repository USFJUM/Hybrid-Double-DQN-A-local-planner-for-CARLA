import os
import random
import subprocess
import time

import carla

from .geometry import distance_xy


def _ping(cfg, timeout):
    client = carla.Client(cfg.host, cfg.port)
    client.set_timeout(timeout)
    client.get_server_version()
    client.set_timeout(cfg.timeout)
    return client


def connect(cfg, window):
    """Use a running server, or start CarlaUE4.exe. Returns (client, process)."""
    try:
        return _ping(cfg, 3.0), None
    except RuntimeError:
        pass
    if not os.path.isfile(cfg.carla_exe):
        raise RuntimeError(f"CarlaUE4.exe not found at {cfg.carla_exe}. "
                           "Edit carla_exe in planner/config.py.")
    args = [cfg.carla_exe, "-quality-level=Low", f"-carla-rpc-port={cfg.port}", "-nosound"]
    args += ["-windowed", "-ResX=960", "-ResY=540"] if window else ["-RenderOffScreen"]
    print("Starting CARLA server (first start can take a minute)...")
    process = subprocess.Popen(args)
    deadline = time.time() + 180
    while time.time() < deadline:
        try:
            return _ping(cfg, 5.0), process
        except RuntimeError:
            time.sleep(3)
    stop_server(process)
    raise RuntimeError("CARLA server did not answer within 180 s.")


def stop_server(process):
    if process is None:
        return
    if os.name == "nt":   # also closes the CarlaUE4-Win64-Shipping child
        subprocess.call(["taskkill", "/F", "/T", "/PID", str(process.pid)],
                        stdout=subprocess.DEVNULL)
    else:
        process.terminate()


def load_town(client, cfg):
    world = client.get_world()
    if world.get_map().name.split("/")[-1] != cfg.town:
        world = client.load_world(cfg.town)
    return world


def spawn_ego(world, cfg):
    blueprints = world.get_blueprint_library()
    bp = (blueprints.filter("vehicle.*model3*") or blueprints.filter("vehicle.*"))[0]
    bp.set_attribute("role_name", cfg.role_name)
    points = world.get_map().get_spawn_points()
    random.shuffle(points)
    for point in points:
        ego = world.try_spawn_actor(bp, point)
        if ego is not None:
            return ego, point
    raise RuntimeError("No free spawn point for the ego vehicle.")


def spawn_traffic(world, client, cfg, ego_point, actors):
    """Spawn autopilot cars at the spawn points nearest to the ego car."""
    tm = client.get_trafficmanager(cfg.tm_port)
    tm.set_synchronous_mode(True)
    bps = [b for b in world.get_blueprint_library().filter("vehicle.*")
           if int(b.get_attribute("number_of_wheels")) == 4]
    points = sorted(world.get_map().get_spawn_points(),
                    key=lambda p: distance_xy(p.location, ego_point.location))
    count = 0
    for point in points:
        if count >= cfg.num_vehicles:
            break
        if distance_xy(point.location, ego_point.location) < 10.0:
            continue
        car = world.try_spawn_actor(random.choice(bps), point)
        if car is not None:
            actors.append(car)
            car.set_autopilot(True, cfg.tm_port)
            count += 1
    print(f"Traffic vehicles: {count}")
