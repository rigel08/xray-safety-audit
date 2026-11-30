"""Fill space/ with everything the Hugging Face Space needs. Nothing is uploaded.

    python -m src.build_space        # after src.bundle

Weights are stored in half precision to shrink the upload; they are converted back to single
precision when loaded. The script checks that this changes no decision on either test set.
"""
import json
import shutil

import numpy as np
import torch

from src import config
from src.auditor import BUNDLE, Auditor
from src.data import load_external, load_internal

SPACE = config.ROOT / "space"
SOURCES = ("__init__.py", "auditor.py", "config.py", "engine.py", "metrics.py", "model.py",
           "ood.py", "uncertainty.py")


def main():
    bundle = torch.load(BUNDLE, map_location="cpu", weights_only=True)
    bundle["members"] = [{k: v.half() if v.is_floating_point() else v for k, v in state.items()}
                         for state in bundle["members"]]
    torch.save(bundle, SPACE / "model.pt")
    (SPACE / "src").mkdir(exist_ok=True)
    for name in SOURCES:
        shutil.copy(config.ROOT / "src" / name, SPACE / "src" / name)

    full, half = Auditor(BUNDLE), Auditor(SPACE / "model.pt")
    images = np.concatenate([load_internal("test").images, load_external("test").images])
    keys = ("flag_pneumonia", "shift_warning", "refer_to_radiologist")
    changed, largest = {k: 0 for k in keys}, 0.0
    for image in images:
        a, b = full.assess(image), half.assess(image)
        for k in keys:
            changed[k] += a[k] != b[k]
        largest = max(largest, abs(a["probability_pneumonia"] - b["probability_pneumonia"]))
    report = {"images": len(images), "decisions_changed": changed,
              "largest_probability_difference": largest,
              "model_megabytes": (SPACE / "model.pt").stat().st_size / 1e6}
    (config.RESULTS_DIR / "space_check.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
