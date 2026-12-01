"""Interactive audit: pick a chest X-ray, see the prediction, Grad-CAM and the audit flags.

    bash demo.sh                 # then open http://127.0.0.1:7860

Runs on this computer only. Research demo; not a medical device.
"""
import json
from pathlib import Path

import gradio as gr
import matplotlib
import numpy as np
import torch
from PIL import Image

from src import config
from src.auditor import BUNDLE, DISCLAIMER, Auditor, preprocess
from src.gradcam import attention_audit, grad_cam, outside_share
from src.lungs import dilate, mask_ok
from src.predict import load_eval_sets

EXAMPLES_PER_GROUP = 3
MAX_BYTES = 20 * 1024 * 1024
SHOWN = 384
SOURCES = {"internal_test": "Training hospital", "external_test": "Other source (NIH)"}

if not BUNDLE.exists():
    raise SystemExit(f"{BUNDLE} is missing. Run: python -m src.bundle")
auditor = Auditor()
CPU = torch.device("cpu")
attention = json.loads((config.RESULTS_DIR / "attention.json").read_text())


def load_examples() -> dict:
    """A seeded random draw from each test set and class: not hand-picked."""
    out = {}
    if not (config.DATA_DIR / "lungs" / "external_test.npz").exists():
        return out  # no data or masks on this machine: uploads still work
    sets = load_eval_sets()
    rng = np.random.default_rng(config.DATA_SEED)
    for name, site in SOURCES.items():
        with np.load(config.DATA_DIR / "lungs" / f"{name}.npz") as npz:
            masks, ok = npz["masks"].any(axis=1), npz["ok"]
        data = sets[name]
        for label, title in ((1, "pneumonia"), (0, "no pneumonia")):
            picks = rng.choice(np.flatnonzero(data.labels == label), EXAMPLES_PER_GROUP,
                               replace=False)
            for i in sorted(picks):
                out[f"{site} | labelled {title} | #{i}"] = (
                    data.images[i], masks[i], bool(ok[i]), title)
    return out


EXAMPLES = load_examples()
_segmenter = None


def segment_upload(image: np.ndarray):
    """(mask, passed) from the lung segmenter, or None if it is not installed or downloaded."""
    global _segmenter
    try:
        from src.masks import load_segmenter, segment, weights_path
        if not weights_path().is_file():
            return None
    except ImportError:
        return None
    if _segmenter is None:
        _segmenter = load_segmenter(CPU, allow_download=False)
    model, left, right = _segmenter
    masks = segment(model, (left, right), image[None], CPU)[0]
    return masks.any(axis=0), mask_ok(masks[0], masks[1])


def overlay(image: np.ndarray, cam: np.ndarray, mask) -> Image.Image:
    grey = np.repeat(image[..., None], 3, axis=2) / 255.0
    strength = cam / cam.max() if cam.max() > 0 else cam
    colour = matplotlib.colormaps["inferno"](strength)[..., :3]
    alpha = 0.6 * strength[..., None]
    out = grey * (1 - alpha) + colour * alpha
    big = np.asarray(Image.fromarray((255 * out).astype(np.uint8)).resize(
        (SHOWN, SHOWN), Image.Resampling.BILINEAR)).copy()
    if mask is not None:  # outline of the widened lung mask
        wide = np.asarray(Image.fromarray(mask.astype(np.uint8)).resize(
            (SHOWN, SHOWN), Image.Resampling.NEAREST)).astype(bool)
        inner = ~dilate(~wide[None], radius=1)[0]
        big[wide & ~inner] = (60, 220, 160)
    return Image.fromarray(big)


def audit(image: np.ndarray, mask, passed: bool, truth: str | None):
    r = auditor.assess(image)
    cam = grad_cam(auditor.models, image[None], CPU)[0]
    wide = dilate(mask[None])[0] if mask is not None and passed else None
    share = float(outside_share(cam[None], wide[None])[0]) if wide is not None else float("nan")
    status, sentence = attention_audit(share, attention["flag_cutoff"], mask is not None, passed)

    flags = [f"⚠️ {reason}" for reason in r["refer_reasons"]]
    if status == "flag":
        flags.append(f"⚠️ {sentence}")
    flag_text = "\n".join(f"- {f}" for f in flags) or "- No audit flag raised"
    if status != "flag":
        flag_text += f"\n- Attention check: {status}; {sentence}"
    call = "pneumonia suspected" if r["flag_pneumonia"] else "not flagged"
    threshold = 1 / (1 + np.exp(-auditor.bundle["threshold_log_odds"]))
    truth_row = ""
    if truth is not None:
        right = r["flag_pneumonia"] == (truth == "pneumonia")
        truth_row = f"| Dataset label | {truth} ({'agrees' if right else '**disagrees**'}) |\n"
    calibrated = (f"{r['calibrated_probability']:.3f}" if r["calibration_applies"]
                  else "not meaningful: unfamiliar image")
    report = f"""### Model says: {call}

| | |
|---|---|
| Probability of pneumonia | {r["probability_pneumonia"]:.3f} (flag at {threshold:.3f} or above) |
| Calibrated probability | {calibrated} |
| Uncertainty (entropy, 0 to 0.693) | {r["uncertainty_entropy"]:.3f} |
{truth_row}
### Audit flags
{flag_text}

**A clear result is not reassurance.** In testing, images with the attention flag were not wrong
noticeably more often than images without it, and 37% of the other source's images raised no
new-source warning.
"""
    shown = Image.fromarray(image).resize((SHOWN, SHOWN), Image.Resampling.BILINEAR)
    return shown, overlay(image, cam, wide), report


def from_example(name):
    image, mask, passed, truth = EXAMPLES[name]
    return audit(image, mask, passed, truth)


def from_upload(path):
    if path is None:
        raise gr.Error("Choose a PNG or JPEG chest X-ray first.")
    if Path(path).stat().st_size > MAX_BYTES:
        raise gr.Error("The file is larger than 20 MB.")
    try:
        image = preprocess(Path(path).read_bytes(), auditor.bundle["image_size"])
    except ValueError as error:
        raise gr.Error(str(error)) from error
    found = segment_upload(image)
    mask, passed = found if found else (None, False)
    return audit(image, mask, passed, None)


# The first screen shows an example from the other source, the case this project is about.
DEFAULT = next((n for n in EXAMPLES if n.startswith(SOURCES["external_test"])), None)

with gr.Blocks(title="SecondSite X-ray audit", analytics_enabled=False) as demo:
    gr.Markdown(f"""# SecondSite: can this X-ray model be trusted here?
**{DISCLAIMER}** ROC-AUC 0.992 at its own hospital (5-model ensemble), **0.704** on X-rays from
another source.""")
    with gr.Row():
        choice = gr.Dropdown(list(EXAMPLES), value=DEFAULT, scale=3,
                             label="Example (random draw from the test sets)")
        upload = gr.File(label="or upload a PNG / JPEG", file_types=[".png", ".jpg", ".jpeg"],
                         type="filepath", scale=2, height=150)
    with gr.Row():
        seen = gr.Image(label="What the model sees (128 px)", interactive=False)
        heat = gr.Image(label="Grad-CAM (coarse); green: lung mask", interactive=False)
        report = gr.Markdown()
    outputs = [seen, heat, report]
    choice.input(from_example, choice, outputs)
    upload.upload(from_upload, upload, outputs)
    if DEFAULT:
        demo.load(lambda: from_example(DEFAULT), None, outputs)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1")
