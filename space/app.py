"""Hugging Face Space: the audit demo on CPU. Build the folder with `python -m src.build_space`."""
from pathlib import Path

import gradio as gr
from PIL import Image

from src.auditor import DISCLAIMER, Auditor, preprocess

MODEL = Path(__file__).parent / "model.pt"
MAX_BYTES = 20 * 1024 * 1024

if not MODEL.exists():
    raise SystemExit("model.pt is missing. In the main project run: python -m src.build_space")
auditor = Auditor(MODEL)


def assess(path):
    if path is None:
        raise gr.Error("Choose a PNG or JPEG chest X-ray first.")
    if Path(path).stat().st_size > MAX_BYTES:
        raise gr.Error("The file is larger than 20 MB.")
    try:
        image = preprocess(Path(path).read_bytes(), auditor.bundle["image_size"])
    except ValueError as error:
        raise gr.Error(str(error)) from error
    r = auditor.assess(image)
    verdict = ("Refer to a radiologist" if r["refer_to_radiologist"]
               else "No referral rule triggered (this does not mean the result is correct)")
    reasons = "".join(f"\n- {reason}" for reason in r["refer_reasons"])
    calibrated = (f"{r['calibrated_probability']:.3f}" if r["calibration_applies"]
                  else "not meaningful: the image looks unfamiliar")
    report = f"""### {verdict}{reasons}

| | |
|---|---|
| Model flag | {"pneumonia suspected" if r["flag_pneumonia"] else "not flagged"} |
| Raw probability | {r["probability_pneumonia"]:.3f} |
| Calibrated probability | {calibrated} |
| Uncertainty (entropy, 0 to 0.693) | {r["uncertainty_entropy"]:.3f} |
| New-source warning | {"yes" if r["shift_warning"] else "no"} |

*{DISCLAIMER}*
"""
    return Image.fromarray(image).resize((384, 384), Image.Resampling.NEAREST), report


with gr.Blocks(title="X-ray safety audit") as demo:
    gr.Markdown(f"""# X-ray model safety audit
**{DISCLAIMER}** Do not upload images that identify a person.

The model scored ROC-AUC 0.992 on test images from its own source and **0.704 on X-rays from
another source**. This demo shows the checks around a prediction, and how little they guarantee.
A missing warning is not reassurance: in testing, 37% of the other source's images raised no
new-source warning.""")
    with gr.Row():
        with gr.Column():
            upload = gr.File(label="Chest X-ray (PNG or JPEG)", file_types=[".png", ".jpg", ".jpeg"],
                             type="filepath")
            button = gr.Button("Assess", variant="primary")
            seen = gr.Image(label="What the model sees (128 x 128)", interactive=False)
        report = gr.Markdown()
    button.click(assess, inputs=upload, outputs=[seen, report])

if __name__ == "__main__":
    demo.launch()
