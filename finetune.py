"""Continue training the saved model with 10 traffic cars."""
import sys

from planner.runner import main

if __name__ == "__main__":
    sys.argv[1:1] = ["--finetune", "--episodes", "10"]
    main()
