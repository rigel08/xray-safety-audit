"""The decision logic shared by the API and the Hugging Face Space: one image in, a prediction and
the reasons not to trust it out. All cut-offs come from a bundle fitted on internal data."""
import io

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError

from src import config
from src.engine import predict
from src.metrics import log_odds, sigmoid
from src.model import XrayNet
from src.ood import Mahalanobis
from src.uncertainty import binary_entropy, pooled_log_odds

BUNDLE = config.CHECKPOINT_DIR / "deploy_bundle.pt"
DISCLAIMER = ("Research demo trained on paediatric X-rays from one hospital. "
              "Not for diagnosis or any clinical decision.")


def preprocess(raw: bytes, size: int) -> np.ndarray:
    """Greyscale, centre square crop, resize: the same shape of input the model was trained on."""
    try:
        image = Image.open(io.BytesIO(raw))
        image.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise ValueError(f"not a readable image: {error}") from error
    if image.mode.startswith("I"):  # 16-bit greyscale: rescale instead of clipping at 255
        values = np.asarray(image, dtype=np.float64)
        image = Image.fromarray((255 * values / max(values.max(), 1)).astype(np.uint8))
    image = image.convert("L")
    side = min(image.size)
    left, top = (image.width - side) // 2, (image.height - side) // 2
    image = image.crop((left, top, left + side, top + side))
    return np.asarray(image.resize((size, size), Image.Resampling.BILINEAR), dtype=np.uint8)


class Auditor:
    """The ensemble plus the decision rules fitted on internal data."""

    def __init__(self, path=BUNDLE, device=torch.device("cpu")):
        bundle = torch.load(path, map_location="cpu", weights_only=True)
        self.device, self.bundle = device, bundle
        self.models = []
        for state in bundle["members"]:
            model = XrayNet(pretrained=False)
            model.load_state_dict(state)
            self.models.append(model.to(device).eval())
        self.detector = Mahalanobis()
        self.detector.means = bundle["shift_means"].numpy()
        self.detector.precision = bundle["shift_precision"].numpy()

    def assess(self, image: np.ndarray) -> dict:
        outputs = [predict(m, image[None], self.device) for m in self.models]
        member_z = np.stack([log_odds(logits) for logits, _ in outputs])  # (M, 1)
        z = float(pooled_log_odds(member_z)[0])
        entropy = float(binary_entropy(sigmoid(member_z).mean()))
        shift = float(self.detector.score(outputs[self.bundle["baseline_index"]][1])[0])

        flagged = z >= self.bundle["threshold_log_odds"]
        calibrated = float(sigmoid(z / self.bundle["temperature"]))
        shift_warning = shift > self.bundle["shift_cutoff"]
        reasons = []
        if entropy > self.bundle["referral_entropy_cutoff"]:
            reasons.append("the ensemble is uncertain about this image")
        if shift_warning:
            reasons.append("the image looks unlike the training hospital")
        return {
            "flag_pneumonia": bool(flagged),
            "probability_pneumonia": float(sigmoid(z)),
            "calibrated_probability": calibrated,
            "calibrated_confidence_in_flag": calibrated if flagged else 1 - calibrated,
            "calibration_applies": not shift_warning,
            "uncertainty_entropy": entropy,
            "shift_score": shift,
            "shift_warning": bool(shift_warning),
            "refer_to_radiologist": bool(reasons),
            "refer_reasons": reasons,
            "disclaimer": DISCLAIMER,
        }
