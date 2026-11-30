"""Writes notebooks/audit.ipynb. Keeping the cells here keeps the notebook's source reviewable.

    python notebooks/build_notebook.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/audit.ipynb
"""
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

cells = []
md = lambda text: cells.append(new_markdown_cell(text.strip()))
code = lambda text: cells.append(new_code_cell(text.strip()))

md("""
# X-ray model safety audit

**Question.** A pneumonia classifier trained on one hospital's X-rays (children, Guangzhou) is
moved to another (mostly adults, NIH, USA). Does it still work, and can it tell when it should not be
trusted?

This notebook redraws the main figures from cached model outputs, so it runs in about a minute
without training anything. Create those outputs first with `bash run_all.sh`.
""")
code("""
import json, sys
from pathlib import Path

root = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
sys.path.insert(0, str(root))
%matplotlib inline

import pandas as pd
from IPython.display import display

from src import adapt, config, evaluate, shift_eval, uncertainty_eval
from src.predict import load_predictions, system_log_odds

preds = load_predictions()
systems = system_log_odds(preds)
thresholds = evaluate.thresholds_from_validation(preds, systems)
read = lambda name: json.loads((config.RESULTS_DIR / name).read_text())
""")
md("## 1. Two hospitals")
code("""
summary = read("data_summary.json")
display(pd.DataFrame(summary["internal"]).T)
display(pd.DataFrame(summary["external"]).T.drop(columns="co_findings_among_pneumonia"))
print("Exact duplicate images across splits:", summary["exact_duplicate_images"])
evaluate.figure_two_hospitals();
""")
md("""
## 2. External validation
The threshold is chosen on **internal validation** for sensitivity of at least 0.95, then frozen.
""")
code("""
validation = evaluate.external_validation(preds, systems, thresholds)

rows = []
for system, entry in validation["systems"].items():
    for site in ("internal_test", "external_test"):
        r = entry[site]
        rows.append({"model": system, "site": site, **{
            m: f"{r[m]:.3f} ({r['ci95'][m][0]:.3f} to {r['ci95'][m][1]:.3f})"
            for m in ("auc", "sensitivity", "specificity")}})
display(pd.DataFrame(rows).set_index(["model", "site"]))
evaluate.figure_site_comparison(validation);
evaluate.figure_roc(preds, systems, thresholds);
evaluate.figure_score_distributions(preds, systems, thresholds);
""")
md("### Same recipe, five seeds\nHow much of each number is luck?")
code("""display(pd.DataFrame(validation["per_seed"]).set_index("seed").round(3))""")
md("## 3. Calibration")
code("""
calibration = evaluate.calibration_results(preds, systems)
rows = [{"model": m, "site": s, "T": c["temperature"], "scaling": k,
         "ECE": c[s][k]["ece"], "Brier": c[s][k]["brier"], "log loss": c[s][k]["nll"]}
        for m, c in calibration.items() for s in ("internal_test", "external_test")
        for k in ("before", "after")]
display(pd.DataFrame(rows).round(3))
evaluate.figure_reliability(preds, systems, calibration);
""")
md("## 4 and 5. Uncertainty and referral to a radiologist")
code("""
scores = uncertainty_eval.uncertainty_scores(preds, systems, thresholds)
uncertainty_eval.figure_uncertainty_groups(preds, systems, thresholds, scores);
uncertainty_eval.figure_selective(preds, systems, thresholds, scores);
""")
code("""
saved = read("uncertainty.json")["scores"]
rows = []
for key, entry in saved.items():
    for site in ("internal_test", "external_test"):
        r = entry[site]
        rows.append({"score": entry["label"], "site": site,
                     "error AUROC": r["error_detection_auroc"],
                     "referred by 10% rule": r["deployable_rule"]["referred_fraction"],
                     "sensitivity on kept": r["deployable_rule"]["sensitivity_on_kept"],
                     "referrals for system sens 0.95":
                         r["descriptive_referrals_for_target"]["system"]["referred"]})
display(pd.DataFrame(rows).set_index(["score", "site"]).round(3))
""")
md("## 6. Shift detection")
code("""
shift_scores = shift_eval.shift_scores(preds)
shift = read("shift.json")
shift_eval.figure_distributions(shift_scores, shift);
shift_eval.figure_detection(shift_scores, shift);
display(pd.DataFrame(shift["detectors"]).T[
    ["label", "auroc", "internal_test_warned", "external_test_warned"]])
""")
md("""
## 7. Adaptation with a few external labels
Training the adapted models takes a while, so this cell reads the saved runs
(`python -m src.adapt`).
""")
code("""
adaptation = read("adaptation.json")
adapt.figure_adaptation(adaptation);
rows = [{"method": r["method"], "labels": r["n_labels"], "draws": r["draws"],
         **{k: r[k]["mean"] for k in ("external_auc", "external_sensitivity",
                                      "external_specificity", "external_ece", "internal_auc")}}
        for r in adaptation["rows"]]
display(pd.DataFrame(rows).round(3))
""")
md("## Failure cases")
code("""evaluate.figure_failures(preds, systems, thresholds);""")
md("## Check: recomputed numbers match the saved results")
code("""
saved = read("external_validation.json")
for system in saved["systems"]:
    for site in ("internal_test", "external_test"):
        for metric in ("auc", "sensitivity", "specificity"):
            a = saved["systems"][system][site][metric]
            b = validation["systems"][system][site][metric]
            assert abs(a - b) < 1e-9, (system, site, metric, a, b)
print("All headline numbers reproduced.")
""")

notebook = new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
nbformat.write(notebook, Path(__file__).parent / "audit.ipynb")
print("wrote notebooks/audit.ipynb")
