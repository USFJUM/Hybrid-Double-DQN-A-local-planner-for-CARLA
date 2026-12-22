"""Drive with the saved model and watch it. No training, model is not changed."""
import sys

from planner.runner import main

if __name__ == "__main__":
    sys.argv[1:1] = ["--eval-only", "--view", "--episodes", "1", "--seconds", "120"]
    main()
