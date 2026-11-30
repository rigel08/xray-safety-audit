"""Train the five lung-masked models with exactly the original recipe.

    python -m src.masked_train       # skips seeds already trained
"""
from src import config
from src.lungs_train import train_arm
from src.masked import RESULTS, load_masked

CHECKPOINTS = config.CHECKPOINT_DIR / "masked"


def checkpoint_path(seed: int):
    return CHECKPOINTS / f"member_{seed}.pt"


def main():
    train_arm(load_masked, checkpoint_path, RESULTS, "masked")


if __name__ == "__main__":
    main()
