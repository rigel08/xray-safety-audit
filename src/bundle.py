"""Pack everything the API needs into one file: checkpoints/deploy_bundle.pt

    python -m src.bundle        # after evaluate, uncertainty_eval and shift_eval

Every number in the bundle (temperature, threshold, referral cutoff, shift cutoff, feature
statistics) was fitted on internal data only.
"""
import json

import numpy as np
import torch

from src import config
from src.predict import SHIFT_STATS
from src.train import checkpoint_path

BUNDLE = config.CHECKPOINT_DIR / "deploy_bundle.pt"


def read(name: str) -> dict:
    return json.loads((config.RESULTS_DIR / name).read_text())


def main():
    validation, calibration = read("external_validation.json"), read("calibration.json")
    uncertainty, shift = read("uncertainty.json"), read("shift.json")
    stats = np.load(SHIFT_STATS)
    members = [torch.load(checkpoint_path(s), map_location="cpu", weights_only=True)["model_state"]
               for s in config.ENSEMBLE_SEEDS]
    torch.save({
        "members": members,
        "baseline_index": config.ENSEMBLE_SEEDS.index(config.BASELINE_SEED),
        "image_size": config.IMAGE_SIZE,
        "threshold_log_odds": validation["systems"]["ensemble"]["threshold_log_odds"],
        "temperature": calibration["ensemble"]["temperature"],
        "referral_entropy_cutoff":
            uncertainty["scores"][config.PRIMARY_UNCERTAINTY]["deployable_cutoff"],
        "shift_cutoff": shift["detectors"][config.PRIMARY_SHIFT_SCORE]["warning_cutoff"],
        "shift_means": torch.from_numpy(stats["means"]),
        "shift_precision": torch.from_numpy(stats["precision"]),
    }, BUNDLE)
    print(f"Saved {BUNDLE.relative_to(config.ROOT)} ({BUNDLE.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
