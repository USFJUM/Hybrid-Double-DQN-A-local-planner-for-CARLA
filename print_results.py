"""Print the newest results CSV, or the one given as an argument."""
import sys
from pathlib import Path

from planner.report import print_report

if __name__ == "__main__":
    folder = Path(__file__).resolve().parent / "local_planner_output"
    files = sys.argv[1:] or sorted(folder.glob("metrics_*.csv"))
    if files:
        print_report(files[-1])
    else:
        print("No results yet. Run main.py first.")
