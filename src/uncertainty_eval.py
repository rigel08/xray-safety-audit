"""Steps 4 and 5: does the model know when it is unsure, and does referring those cases help?

    python -m src.uncertainty_eval

Each uncertainty score is paired with the predictor it comes from. The referral cutoff that
could actually be deployed is set on internal validation (refer the least certain 10% there)
and then applied unchanged to both test sets.
"""
import json

import matplotlib.pyplot as plt
import numpy as np

from src import config, plots
from src.evaluate import SITES, thresholds_from_validation
from src.metrics import (auc, bootstrap, brier, ece, log_odds, operating_point, sigmoid)
from src.predict import EVAL_SETS, load_predictions, system_log_odds
from src.uncertainty import (binary_entropy, decompose, margin_uncertainty, referrals_needed,
                             selective_curve)

# key: (label, predictor it belongs to)
SCORES = {
    "single_entropy": ("Single model: entropy", "baseline"),
    "ensemble_entropy": ("Ensemble: entropy", "ensemble"),
    "ensemble_mutual_information": ("Ensemble: disagreement (MI)", "ensemble"),
    "ensemble_margin": ("Ensemble: closeness to threshold", "ensemble"),
    "mc_entropy": ("MC dropout: entropy", "mc_dropout"),
    "mc_mutual_information": ("MC dropout: disagreement (MI)", "mc_dropout"),
}


def uncertainty_scores(preds, systems, thresholds) -> dict:
    out = {key: {} for key in SCORES}
    for site in EVAL_SETS:
        members = decompose(log_odds(preds[site]["member_logits"]))
        passes = decompose(log_odds(preds[site]["mc_logits"]))
        out["single_entropy"][site] = binary_entropy(sigmoid(systems["baseline"][site]))
        out["ensemble_entropy"][site] = members["entropy"]
        out["ensemble_mutual_information"][site] = members["mutual_information"]
        out["ensemble_margin"][site] = margin_uncertainty(systems["ensemble"][site],
                                                          thresholds["ensemble"])
        out["mc_entropy"][site] = passes["entropy"]
        out["mc_mutual_information"][site] = passes["mutual_information"]
    return out


def analyse(preds, systems, thresholds, scores) -> dict:
    results = {"referral_budget_on_internal_val": config.REFERRAL_BUDGET,
               "primary_score": config.PRIMARY_UNCERTAINTY, "systems": {}, "scores": {}}

    for system, z in systems.items():
        results["systems"][system] = {}
        for site in SITES:
            labels = preds[site]["labels"]
            point = operating_point(labels, z[site], thresholds[system])
            results["systems"][system][site] = {
                "auc": auc(labels, z[site]), "accuracy": point["accuracy"],
                "sensitivity": point["sensitivity"], "specificity": point["specificity"],
                "ece": ece(labels, sigmoid(z[site])), "brier": brier(labels, sigmoid(z[site]))}

    for key, (label, system) in SCORES.items():
        entry = {"label": label, "system": system}
        cutoff = float(np.quantile(scores[key]["internal_val"], 1 - config.REFERRAL_BUDGET))
        entry["deployable_cutoff"] = cutoff
        for site in SITES:
            labels, u = preds[site]["labels"], scores[key][site]
            flagged = systems[system][site] >= thresholds[system]
            wrong = flagged != labels.astype(bool)
            kept = u <= cutoff
            kept_point = operating_point(labels[kept], systems[system][site][kept],
                                         thresholds[system])
            curve = selective_curve(labels, flagged, u)
            entry[site] = {
                "n_wrong": int(wrong.sum()),
                "mean_when_correct": float(u[~wrong].mean()),
                "mean_when_wrong": float(u[wrong].mean()) if wrong.any() else None,
                "mean": float(u.mean()),
                # AUROC of "uncertainty predicts a mistake": 0.5 = useless, 1 = perfect.
                "error_detection_auroc": auc(wrong, u) if 0 < wrong.sum() < len(wrong) else None,
                "error_detection_ci95": bootstrap(
                    wrong.astype(int), lambda i, w=wrong, v=u: auc(w[i], v[i]), n_boot=1000)
                if 0 < wrong.sum() < len(wrong) else None,
                "deployable_rule": {
                    "referred": int((~kept).sum()), "referred_fraction": float((~kept).mean()),
                    "accuracy_on_kept": kept_point["accuracy"],
                    "sensitivity_on_kept": kept_point["sensitivity"],
                    "specificity_on_kept": kept_point["specificity"],
                    "system_sensitivity": float(
                        ((flagged | ~kept) & (labels == 1)).sum() / (labels == 1).sum()),
                    "missed_pneumonia_not_referred": int(
                        (~flagged & kept & (labels == 1)).sum())},
                "descriptive_referrals_for_target": referrals_needed(
                    curve, config.TARGET_SENSITIVITY),
                "descriptive_at_coverage": {
                    f"{c:.1f}": {m: float(curve[m][int(round(c * len(labels))) - 1])
                                 for m in ("accuracy", "sensitivity", "system_sensitivity")}
                    for c in (0.9, 0.7, 0.5)}}
        entry["external_vs_internal_auroc"] = auc(
            np.r_[np.zeros(len(scores[key]["internal_test"])),
                  np.ones(len(scores[key]["external_test"]))],
            np.r_[scores[key]["internal_test"], scores[key]["external_test"]])
        results["scores"][key] = entry
    return results


def figure_uncertainty_groups(preds, systems, thresholds, scores):
    keys = ("ensemble_entropy", "ensemble_mutual_information", "mc_entropy")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9))
    rng = np.random.default_rng(0)
    for ax, key in zip(axes, keys):
        system = SCORES[key][1]
        position, ticks = 0, []
        for site, (_, colour) in SITES.items():
            labels, u = preds[site]["labels"], scores[key][site]
            wrong = (systems[system][site] >= thresholds[system]) != labels.astype(bool)
            for name, mask in (("right", ~wrong), ("wrong", wrong)):
                values = u[mask]
                if len(values):
                    ax.scatter(position + rng.uniform(-0.28, 0.28, len(values)), values, s=5,
                               color=colour, alpha=0.35, linewidth=0)
                    ax.hlines(values.mean(), position - 0.38, position + 0.38, color=plots.INK,
                              linewidth=2.2, zorder=3)
                ticks.append(f"{site.split('_')[0][:3]}.\n{name}\nn={mask.sum()}")
                position += 1
        ax.set_xticks(range(4), ticks)
        ax.set_title(SCORES[key][0], fontsize=10)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("uncertainty (nats)")
    fig.suptitle("Uncertainty by site and correctness (black line: mean)", fontsize=10)
    fig.tight_layout()
    return plots.save(fig, "uncertainty_groups")


def figure_selective(preds, systems, thresholds, scores):
    shown = ("single_entropy", "ensemble_entropy", "ensemble_margin", "mc_entropy")
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True)
    columns = (("accuracy", "Accuracy on kept cases"),
               ("sensitivity", "Sensitivity on kept cases"),
               ("system_sensitivity", "Sensitivity with referrals caught"))
    for row, (site, (title, _)) in enumerate(SITES.items()):
        labels = preds[site]["labels"]
        n = len(labels)
        for col, (metric, metric_title) in enumerate(columns):
            ax = axes[row, col]
            for key, colour in zip(shown, plots.SERIES):
                system = SCORES[key][1]
                curve = selective_curve(labels, systems[system][site] >= thresholds[system],
                                        scores[key][site])
                valid = curve["kept"] >= 20  # tiny kept sets are noise
                ax.plot(curve["coverage"][valid], curve[metric][valid], color=colour,
                        label=SCORES[key][0], linewidth=1.7)
            # Referring cases at random, ensemble predictor, in expectation.
            full = operating_point(labels, systems["ensemble"][site], thresholds["ensemble"])
            coverage = np.linspace(20 / n, 1, 100)
            if metric == "system_sensitivity":
                random = 1 - (1 - full["sensitivity"]) * coverage
            else:
                random = np.full_like(coverage, full[metric])
            ax.plot(coverage, random, color=plots.MUTED, linestyle="--", linewidth=1.3,
                    label="Random referral (ensemble)")
            if metric != "accuracy":
                ax.axhline(config.TARGET_SENSITIVITY, color=plots.INK, linewidth=0.9,
                           linestyle=":")
            ax.set_ylim(-0.02, 1.03)
            if row == 0:
                ax.set_title(metric_title)
            if row == 1:
                ax.set_xlabel("coverage (share the model decides)")
        axes[row, 0].set_ylabel(title.split(" (")[0])
    axes[0, 0].invert_xaxis()  # moving right = referring more
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Selective prediction: refer the least certain cases (dotted: 0.95 target)",
                 fontsize=10)
    fig.tight_layout()
    return plots.save(fig, "selective_prediction")


def main():
    preds = load_predictions()
    systems = system_log_odds(preds)
    thresholds = thresholds_from_validation(preds, systems)
    scores = uncertainty_scores(preds, systems, thresholds)
    results = analyse(preds, systems, thresholds, scores)
    (config.RESULTS_DIR / "uncertainty.json").write_text(json.dumps(results, indent=2))
    figure_uncertainty_groups(preds, systems, thresholds, scores)
    figure_selective(preds, systems, thresholds, scores)

    for key, entry in results["scores"].items():
        print(f"\n{entry['label']}  (internal-vs-external AUROC "
              f"{entry['external_vs_internal_auroc']:.3f})")
        for site in SITES:
            r = entry[site]
            rule, need = r["deployable_rule"], r["descriptive_referrals_for_target"]
            auroc = r["error_detection_auroc"]
            print(f"  {site}: wrong {r['n_wrong']}, error AUROC "
                  f"{'n/a' if auroc is None else f'{auroc:.3f}'} | 10% rule refers "
                  f"{rule['referred_fraction']:.1%}, sens on kept "
                  f"{rule['sensitivity_on_kept']:.3f}, system sens "
                  f"{rule['system_sensitivity']:.3f} | referrals for target: {need}")


if __name__ == "__main__":
    main()
