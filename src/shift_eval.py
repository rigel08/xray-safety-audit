"""Step 6: can the system notice that an image comes from somewhere new?

    python -m src.shift_eval

Each detector gives every image a score (higher = less familiar). The warning threshold is the
95th percentile of that score on internal validation, so by construction about 1 in 20 familiar
images should trigger it. External images are used only to measure the detectors.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve

from src import config, plots
from src.evaluate import thresholds_from_validation
from src.metrics import auc, bootstrap, log_odds, sigmoid
from src.ood import energy_score, max_softmax_score
from src.predict import EVAL_SETS, load_predictions, system_log_odds
from src.uncertainty import binary_entropy, decompose

DETECTORS = {
    "max_softmax": "Max softmax probability",
    "energy": "Energy",
    "mahalanobis": "Mahalanobis (features)",
    "ensemble_mutual_information": "Ensemble disagreement",
    "intensity": "Control: brightness only",
}
BATCH_SIZES = (1, 5, 10, 20, 50)


def shift_scores(preds) -> dict:
    out = {key: {} for key in DETECTORS}
    for site in EVAL_SETS:
        baseline = preds[site]["member_logits"][config.BASELINE_SEED]
        out["max_softmax"][site] = max_softmax_score(baseline)
        out["energy"][site] = energy_score(baseline)
        out["mahalanobis"][site] = preds[site]["mahalanobis"]
        out["ensemble_mutual_information"][site] = decompose(
            log_odds(preds[site]["member_logits"]))["mutual_information"]
        out["intensity"][site] = preds[site]["intensity"]
    return out


def batch_auroc(internal, external, size, draws=2000, seed=0) -> float:
    """Treat the mean score of `size` images as one score for "this batch is from elsewhere"."""
    rng = np.random.default_rng(seed)
    a = rng.choice(internal, size=(draws, size)).mean(axis=1)
    b = rng.choice(external, size=(draws, size)).mean(axis=1)
    return auc(np.r_[np.zeros(draws), np.ones(draws)], np.r_[a, b])


def analyse(preds, scores) -> dict:
    systems = system_log_odds(preds)
    threshold = thresholds_from_validation(preds, systems)["ensemble"]
    external_labels = preds["external_test"]["labels"]
    correct = (systems["ensemble"]["external_test"] >= threshold) == external_labels.astype(bool)
    results = {"primary_detector": config.PRIMARY_SHIFT_SCORE,
               "warning_percentile_of_internal_val": config.SHIFT_WARNING_PERCENTILE,
               "detectors": {}}
    for key, name in DETECTORS.items():
        internal, external = scores[key]["internal_test"], scores[key]["external_test"]
        is_external = np.r_[np.zeros(len(internal)), np.ones(len(external))].astype(int)
        both = np.r_[internal, external]
        cutoff = float(np.percentile(scores[key]["internal_val"], config.SHIFT_WARNING_PERCENTILE))
        warned = external > cutoff
        results["detectors"][key] = {
            "label": name,
            "auroc": auc(is_external, both),
            "auroc_ci95": bootstrap(is_external, lambda i, y=is_external, s=both: auc(y[i], s[i]),
                                    n_boot=1000),
            "warning_cutoff": cutoff,
            "internal_test_warned": float((internal > cutoff).mean()),
            "external_test_warned": float(warned.mean()),
            "ensemble_accuracy_external_warned":
                float(correct[warned].mean()) if warned.any() else None,
            "ensemble_accuracy_external_not_warned":
                float(correct[~warned].mean()) if (~warned).any() else None,
            "batch_auroc": {str(n): batch_auroc(internal, external, n) for n in BATCH_SIZES}}
    return results


def api_rule(preds, scores, results) -> dict:
    """What the demo API does: refer if the ensemble is uncertain OR the image looks unfamiliar.
    Both cutoffs come from internal validation. This only measures the combination."""
    systems = system_log_odds(preds)
    threshold = thresholds_from_validation(preds, systems)["ensemble"]
    saved = json.loads((config.RESULTS_DIR / "uncertainty.json").read_text())
    entropy_cutoff = saved["scores"][config.PRIMARY_UNCERTAINTY]["deployable_cutoff"]
    shift_cutoff = results["detectors"][config.PRIMARY_SHIFT_SCORE]["warning_cutoff"]
    out = {}
    for site in ("internal_test", "external_test"):
        z, y = systems["ensemble"][site], preds[site]["labels"].astype(bool)
        flagged = z >= threshold
        referred = ((binary_entropy(sigmoid(z)) > entropy_cutoff)
                    | (scores[config.PRIMARY_SHIFT_SCORE][site] > shift_cutoff))
        kept = ~referred
        out[site] = {
            "n": int(len(y)), "referred": int(referred.sum()),
            "referred_fraction": float(referred.mean()),
            "kept": int(kept.sum()), "pneumonia_kept": int((kept & y).sum()),
            "missed_pneumonia_not_referred": int((kept & y & ~flagged).sum()),
            "false_alarms_not_referred": int((kept & ~y & flagged).sum()),
            "specificity_on_kept":
                float((kept & ~y & ~flagged).sum() / max((kept & ~y).sum(), 1))}
    return out


def figure_distributions(scores, results):
    fig, axes = plt.subplots(1, len(DETECTORS), figsize=(14, 3.1))
    for ax, (key, name) in zip(axes, DETECTORS.items()):
        internal, external = scores[key]["internal_test"], scores[key]["external_test"]
        if key in ("energy",):
            transform, label = (lambda v: v), "score"
        else:  # very skewed, non-negative scores read better on a log scale
            transform, label = (lambda v: np.log10(np.maximum(v, 1e-8))), "log10 score"
        a, b = transform(internal), transform(external)
        bins = np.linspace(min(a.min(), b.min()), max(a.max(), b.max()), 35)
        ax.hist(a, bins=bins, density=True, alpha=0.65, color=plots.INTERNAL, label="internal")
        ax.hist(b, bins=bins, density=True, alpha=0.65, color=plots.EXTERNAL, label="external")
        ax.axvline(transform(np.array(results["detectors"][key]["warning_cutoff"])),
                   color=plots.INK, linewidth=1.4, label="warning cutoff")
        ax.set_title(f"{name}\nAUROC {results['detectors'][key]['auroc']:.3f}", fontsize=9.5)
        ax.set(xlabel=label, yticks=[])
    axes[0].legend()
    fig.tight_layout()
    return plots.save(fig, "shift_scores")


def figure_detection(scores, results):
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for (key, name), colour in zip(DETECTORS.items(), plots.SERIES):
        internal, external = scores[key]["internal_test"], scores[key]["external_test"]
        y = np.r_[np.zeros(len(internal)), np.ones(len(external))]
        fpr, tpr, _ = roc_curve(y, np.r_[internal, external])
        left.plot(fpr, tpr, color=colour, label=name, linewidth=1.7)
        batch = results["detectors"][key]["batch_auroc"]
        right.plot([int(n) for n in batch], list(batch.values()), "o-", color=colour, label=name,
                   linewidth=1.7, markersize=6)
    left.plot([0, 1], [0, 1], color=plots.MUTED, linestyle=":", linewidth=1)
    left.set(title="One image at a time", xlabel="internal images wrongly flagged",
             ylabel="external images flagged")
    right.set(title="Monitoring a batch of images", xlabel="images per batch",
              ylabel="AUROC, new site vs familiar")
    right.set_xscale("log")
    right.set_xticks(BATCH_SIZES, [str(n) for n in BATCH_SIZES])
    right.minorticks_off()
    left.legend(loc="lower right")
    fig.tight_layout()
    return plots.save(fig, "shift_detection")


def main():
    preds = load_predictions()
    scores = shift_scores(preds)
    results = analyse(preds, scores)
    results["api_rule"] = api_rule(preds, scores, results)
    (config.RESULTS_DIR / "shift.json").write_text(json.dumps(results, indent=2))
    figure_distributions(scores, results)
    figure_detection(scores, results)
    for key, r in results["detectors"].items():
        print(f"{r['label']:28s} AUROC {r['auroc']:.3f} [{r['auroc_ci95'][0]:.3f}, "
              f"{r['auroc_ci95'][1]:.3f}] | warned: internal {r['internal_test_warned']:.1%}, "
              f"external {r['external_test_warned']:.1%} | batch 20: {r['batch_auroc']['20']:.3f}")


if __name__ == "__main__":
    main()
