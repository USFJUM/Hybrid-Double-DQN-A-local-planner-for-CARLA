"""Test a saved model. No training; the model is not changed.
Run this file in VS Code and answer the questions in the terminal."""
import sys
from pathlib import Path

from planner.runner import main

MODELS = [("finetuned", "double_dqn_finetuned.pt", "Fine-tuned (10 cars)"),
          ("original", "double_dqn_local_astar.pt", "Original")]


def choose_model():
    folder = Path(__file__).resolve().parent / "local_planner_output"
    found = [(key, label) for key, file, label in MODELS if (folder / file).exists()]
    if not found:
        sys.exit("No saved model found. Run main.py first.")
    for number, (_, label) in enumerate(found, 1):
        print(f"{number}) {label}")
    while True:
        answer = input("Choose a model number: ").strip()
        if answer in [str(n) for n in range(1, len(found) + 1)]:
            return found[int(answer) - 1][0]

TOWNS = ["Town01_Opt", "Town02_Opt", "Town03_Opt", "Town04_Opt", "Town05_Opt", "Town10HD_Opt"]


def choose_town():
    for number, town in enumerate(TOWNS, 1):
        print(f"{number}) {town}")
    while True:
        answer = input("Choose a town number [2]: ").strip() or "2"
        if answer in [str(n) for n in range(1, len(TOWNS) + 1)]:
            return TOWNS[int(answer) - 1]


def choose_vehicles():
    while True:
        answer = input("How many other vehicles, 0-60 [20]: ").strip() or "20"
        if answer.isdigit() and int(answer) <= 60:
            return answer


if __name__ == "__main__":
    sys.argv[1:1] = ["--eval-only", "--view", "--model", choose_model(),
                     "--town", choose_town(), "--vehicles", choose_vehicles(),
                     "--episodes", "100", "--seconds", "600"]
    main()
