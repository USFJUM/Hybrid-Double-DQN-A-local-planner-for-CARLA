# Hybrid Double DQN + A* Local Planner for CARLA

A personal test project: a local planner that combines reinforcement learning with
graph search in the CARLA simulator. **The network decides where to go, and A\* decides
how to get there.**

## How it works

```
CARLA waypoints ──> local graph ──> candidate goals ─┐
                                                     ├─> Double DQN ──> goal + Q-values
simulator objects ──> occupancy grid ────────────────┘                        │
                                                                              v
                            vehicle control <── PID path follower <── Q-guided A*
```

1. **Local graph:** road waypoints and permitted lane changes around the vehicle.
2. **Occupancy grid:** nearby objects, taken from simulator ground truth.
3. **Double DQN:** chooses one of up to 16 candidate goals.
4. **Q-guided A\*:** searches with priority `g + h - beta * Q_normalized` and rejects
   blocked or off-road segments. If a goal is unreachable, other candidates are tried.
   The path is not guaranteed to be optimal.
5. **Control:** steering follows the path, and PID controls the speed.

## Requirements

- CARLA simulator and the matching `carla` Python package
- Python 3.10
- `pip install -r requirements.txt`

## Run

1. Set `carla_exe` in `planner/config.py` to your `CarlaUE4.exe`.
2. Run one of these:

```
python main.py                # train: 5 episodes of 120 s, 5 traffic cars
python main.py --resume       # continue training
python finetune.py            # 10 more episodes with 10 traffic cars
python main.py --eval-only    # test the saved model
python visual_test.py         # third-person view (C: change view, ESC: quit)
python print_results.py       # table of the newest results
```

CARLA starts by itself without a window. If it is already open, it is used as it is.
The trained model is not included, so train first before testing.

In the visual test, green is the path, blue shows candidate goals and red marks obstacles.

## Files

| File | Content |
|---|---|
| `planner/config.py` | all settings |
| `planner/runner.py` | episodes, training loop, reward |
| `planner/carla_utils.py` | start server, spawn cars |
| `planner/obstacles.py` | occupancy grid |
| `planner/graph.py` | waypoint graph |
| `planner/state.py` | DQN state |
| `planner/dqn.py` | Double DQN |
| `planner/astar.py` | Q-guided A* |
| `planner/control.py` | path follower |
| `planner/visual.py` | drawing and third-person view |
| `planner/metrics.py`, `report.py` | CSV logs and tables |

## Limitations

- Early test in simulation only, not a research study.
- No perception: obstacle positions come directly from the simulator.
- No comparison with baseline planners yet.
- Planning can fail for long periods in blocked traffic.
