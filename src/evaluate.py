"""Steps 1 to 3: internal results, external validation and calibration.

    python -m src.evaluate

Order of operations, which is what keeps the numbers honest:
  1. threshold and temperature are fitted on INTERNAL VALIDATION only
  2. both are frozen
  3. internal test and external test are scored with them
Anything computed with test labels for insight only is stored under a key starting
"descriptive_" and never feeds a decision.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve

from src import config, plots
from src.calibration import fit_temperature
from src.data import load_external, load_internal
from src.metrics import (auc, calibration_report, discrimination_report, log_odds,
                         operating_point, percentile_interval, pick_threshold,
                         ppv_npv_at_prevalence, reliability_bins, sigmoid, stratified_resamples)
from src.predict import load_predictions, system_log_odds

SITES = {"internal_test": ("Internal test (Guangzhou, children)", plots.INTERNAL),
         "external_test": ("External test (NIH, mostly adults)", plots.EXTERNAL)}
SYSTEM_NAMES = {"baseline": "Single model", "ensemble": "5-model ensemble",
                "mc_dropout": "MC dropout"}


def thresholds_from_validation(preds, systems) -> dict:
    labels = preds["internal_val"]["labels"]
    return {name: pick_threshold(labels, scores["internal_val"], config.TARGET_SENSITIVITY)
            for name, scores in systems.items()}


def drop_intervals(preds, scores, threshold) -> dict:
    """External minus internal, resampling the two (independent) test sets separately."""
    a, b = preds["internal_test"]["labels"], preds["external_test"]["labels"]
    keys = ("auc", "sensitivity", "specificity")

    def values(labels, z, i):
        point = operating_point(labels[i], z[i], threshold)
        return np.array([auc(labels[i], z[i]), point["sensitivity"], point["specificity"]])

    differences = np.array([
        values(b, scores["external_test"], j) - values(a, scores["internal_test"], i)
        for i, j in zip(stratified_resamples(a, seed=1), stratified_resamples(b, seed=2))])
    observed = (values(b, scores["external_test"], np.arange(len(b)))
                - values(a, scores["internal_test"], np.arange(len(a))))
    return {k: {"difference": float(observed[n]), "ci95": percentile_interval(differences[:, n])}
            for n, k in enumerate(keys)}


def external_validation(preds, systems, thresholds) -> dict:
    results = {"target_sensitivity": config.TARGET_SENSITIVITY, "systems": {}}
    external_labels = preds["external_test"]["labels"]
    for name, scores in systems.items():
        t = thresholds[name]
        entry = {"threshold_log_odds": t, "threshold_probability": float(sigmoid(t))}
        for site in ("internal_val", "internal_test", "external_test"):
            entry[site] = discrimination_report(preds[site]["labels"], scores[site], t)
        entry["external_minus_internal"] = drop_intervals(preds, scores, t)
        entry["at_probability_0.5"] = {
            site: operating_point(preds[site]["labels"], scores[site], 0.0) for site in SITES}
        # Is the problem the threshold or the ranking? Find the threshold the external site
        # would have needed. This peeks at test labels, so it explains but never decides.
        needed = pick_threshold(external_labels, scores["external_test"],
                                config.TARGET_SENSITIVITY)
        point = operating_point(external_labels, scores["external_test"], needed)
        entry["descriptive_external_threshold_for_target"] = {
            "probability": float(sigmoid(needed)), "sensitivity": point["sensitivity"],
            "specificity": point["specificity"]}
        results["systems"][name] = entry

    # Same training recipe, five seeds: how much does each number depend on luck?
    members = []
    for seed in config.ENSEMBLE_SEEDS:
        z = {s: log_odds(preds[s]["member_logits"][seed]) for s in preds}
        t = pick_threshold(preds["internal_val"]["labels"], z["internal_val"],
                           config.TARGET_SENSITIVITY)
        row = {"seed": seed, "threshold_probability": float(sigmoid(t)),
               "val_auc": auc(preds["internal_val"]["labels"], z["internal_val"])}
        for site, short in (("internal_test", "internal"), ("external_test", "external")):
            point = operating_point(preds[site]["labels"], z[site], t)
            row.update({f"{short}_auc": auc(preds[site]["labels"], z[site]),
                        f"{short}_sensitivity": point["sensitivity"],
                        f"{short}_specificity": point["specificity"]})
        members.append(row)
    results["per_seed"] = members

    # Sensitivity by what else the radiology report mentioned (external pneumonia only).
    findings = load_external("test").findings
    other = findings.sum(axis=1) - findings[:, config.CHEST_PNEUMONIA_INDEX]
    negatives = external_labels == 0
    groups = {"pneumonia label only": (external_labels == 1) & (other == 0),
              "pneumonia plus other findings": (external_labels == 1) & (other > 0)}
    results["external_subgroups"] = {}
    for name in ("baseline", "ensemble"):
        z = systems[name]["external_test"]
        results["external_subgroups"][name] = {
            group: {"n": int(mask.sum()),
                    "sensitivity": float((z[mask] >= thresholds[name]).mean()),
                    "auc_vs_no_finding": auc(external_labels[mask | negatives], z[mask | negatives])}
            for group, mask in groups.items()}

    # What a flag would mean where pneumonia is rarer than in our 50/50 external test set.
    summary = json.loads((config.RESULTS_DIR / "data_summary.json").read_text())
    nih = summary["chestmnist_all_splits"]["prevalence"]
    rows = []
    for label, prevalence in (("as tested", float(external_labels.mean())), ("1 in 5", 0.20),
                              ("1 in 20", 0.05), ("all of NIH ChestX-ray14", nih)):
        point = results["systems"]["ensemble"]["external_test"]
        ppv, npv = ppv_npv_at_prevalence(point["sensitivity"], point["specificity"], prevalence)
        rows.append({"setting": label, "prevalence": prevalence, "ppv": ppv, "npv": npv})
    results["ensemble_external_by_prevalence"] = rows
    return results


def calibration_results(preds, systems) -> dict:
    results = {}
    for name, scores in systems.items():
        t = fit_temperature(preds["internal_val"]["labels"], scores["internal_val"])
        entry = {"temperature": t}
        for site in ("internal_val", "internal_test", "external_test"):
            labels = preds[site]["labels"]
            entry[site] = {"before": calibration_report(labels, scores[site]),
                           "after": calibration_report(labels, scores[site], t)}
        results[name] = entry
    return results


# --- Figures --------------------------------------------------------------------------------

def figure_two_hospitals():
    internal, external = load_internal("test"), load_external("test")
    rng = np.random.default_rng(config.DATA_SEED)
    rows = [("Internal\nnormal", internal, 0), ("Internal\npneumonia", internal, 1),
            ("External\nno finding", external, 0), ("External\npneumonia", external, 1)]
    fig, axes = plt.subplots(4, 7, figsize=(11, 6.4), width_ratios=[1] * 6 + [2.2])
    for row, (title, data, label) in enumerate(rows):
        picks = rng.choice(np.flatnonzero(data.labels == label), 6, replace=False)
        for ax, index in zip(axes[row, :6], picks):
            ax.imshow(data.images[index], cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
        axes[row, 0].set_ylabel(title, rotation=0, ha="right", va="center")
    for ax in axes[:, 6]:
        ax.remove()
    histogram = fig.add_subplot(axes[0, 6].get_gridspec()[1:3, 6])
    for data, label, colour in ((internal, "internal test", plots.INTERNAL),
                                (external, "external test", plots.EXTERNAL)):
        histogram.hist(data.images.reshape(len(data), -1).mean(axis=1), bins=30, density=True,
                       alpha=0.6, color=colour, label=label)
    histogram.set(title="Image brightness", xlabel="mean pixel value", yticks=[])
    histogram.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3))
    fig.suptitle("Two hospitals: randomly chosen test images", fontweight="bold")
    return plots.save(fig, "two_hospitals")


def figure_roc(preds, systems, thresholds):
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.4))
    for ax, name in zip(axes, ("baseline", "ensemble")):
        for site, (title, colour) in SITES.items():
            labels, z = preds[site]["labels"], systems[name][site]
            fpr, tpr, _ = roc_curve(labels, z)
            ax.plot(fpr, tpr, color=colour, label=f"{title.split(' (')[0]}: AUC {auc(labels, z):.3f}")
            point = operating_point(labels, z, thresholds[name])
            ax.plot(1 - point["specificity"], point["sensitivity"], "o", markersize=9,
                    color=colour, markeredgecolor=plots.SURFACE, markeredgewidth=2)
        ax.plot([0, 1], [0, 1], color=plots.MUTED, linewidth=1, linestyle=":")
        ax.set(title=SYSTEM_NAMES[name], xlabel="false positive rate", ylabel="sensitivity")
        ax.legend(loc="lower right")
    fig.suptitle("ROC curves; dots mark the threshold chosen on internal validation",
                 fontsize=10)
    fig.tight_layout()
    return plots.save(fig, "roc_internal_vs_external")


def figure_site_comparison(results):
    metrics = ("auc", "sensitivity", "specificity")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, name in zip(axes, ("baseline", "ensemble")):
        entry = results["systems"][name]
        for offset, (site, (title, colour)) in zip((-0.19, 0.19), SITES.items()):
            values = [entry[site][m] for m in metrics]
            intervals = np.array([entry[site]["ci95"][m] for m in metrics])
            x = np.arange(len(metrics)) + offset
            ax.bar(x, values, width=0.34, color=colour, label=title.split(" (")[0])
            ax.errorbar(x, values, yerr=[values - intervals[:, 0], intervals[:, 1] - values],
                        fmt="none", ecolor=plots.INK, elinewidth=1, capsize=3)
            for xi, value, top in zip(x, values, intervals[:, 1]):
                ax.text(xi, top + 0.02, f"{value:.2f}", ha="center", fontsize=8.5)
        ax.set_xticks(range(len(metrics)), ["ROC-AUC", "Sensitivity", "Specificity"])
        ax.set(title=SYSTEM_NAMES[name], ylim=(0, 1.12))
        ax.grid(axis="x", visible=False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncols=2)
    fig.suptitle("Same model, same threshold, new hospital (bars: 95% bootstrap CI)",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return plots.save(fig, "site_comparison")


def figure_score_distributions(preds, systems, thresholds):
    fig, axes = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
    z_all = np.concatenate([systems["baseline"][s] for s in SITES])
    bins = np.linspace(z_all.min(), z_all.max(), 50)
    for ax, (site, (title, colour)) in zip(axes, SITES.items()):
        labels, z = preds[site]["labels"], systems["baseline"][site]
        ax.hist(z[labels == 0], bins=bins, color=plots.MUTED, alpha=0.7, label="no pneumonia")
        ax.hist(z[labels == 1], bins=bins, color=colour, alpha=0.7, label="pneumonia")
        ax.axvline(thresholds["baseline"], color=plots.INK, linewidth=1.5,
                   label="threshold (internal val)")
        ax.set(title=title, ylabel="images")
        ax.legend()
    axes[1].set_xlabel("model score: log-odds of pneumonia (0 = probability 0.5)")
    fig.tight_layout()
    return plots.save(fig, "score_distributions")


def figure_reliability(preds, systems, calibration):
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 8.2), sharex=True, sharey=True)
    styles = {"before": (plots.INK_2, "o", "before"), "after": (plots.SERIES[2], "s", "after T")}
    for row, name in enumerate(("baseline", "ensemble")):
        t = calibration[name]["temperature"]
        for col, (site, (title, _)) in enumerate(SITES.items()):
            ax, labels = axes[row, col], preds[site]["labels"]
            ax.plot([0, 1], [0, 1], color=plots.MUTED, linewidth=1, linestyle=":")
            for key, (colour, marker, text) in styles.items():
                temperature = 1.0 if key == "before" else t
                bins = reliability_bins(labels, sigmoid(systems[name][site] / temperature))
                used = bins["count"] > 0
                x, y = bins["mean_predicted"][used], bins["observed_rate"][used]
                ax.plot(x, y, color=colour, linewidth=1.2, alpha=0.8)
                ax.scatter(x, y, s=15 + 250 * np.sqrt(bins["count"][used] / len(labels)),
                           marker=marker, color=colour, edgecolor=plots.SURFACE, linewidth=1,
                           label=f"{text}: ECE {calibration[name][site][key]['ece']:.3f}", zorder=3)
            ax.set_title(f"{SYSTEM_NAMES[name]}, {title.split(' (')[0].lower()}")
            legend = ax.legend(loc="upper left", title=f"T = {t:.2f}")
            for handle in legend.legend_handles:
                handle.set_sizes([40])
    for ax in axes[1]:
        ax.set_xlabel("predicted probability of pneumonia")
    for ax in axes[:, 0]:
        ax.set_ylabel("fraction that really are pneumonia")
    fig.suptitle("Reliability diagrams (marker area grows with the number of images)",
                 fontsize=10)
    fig.tight_layout()
    return plots.save(fig, "reliability")


def figure_failures(preds, systems, thresholds):
    """The external mistakes the ensemble is most sure about."""
    data = load_external("test")
    z, labels = systems["ensemble"]["external_test"], preds["external_test"]["labels"]
    missed = np.flatnonzero((labels == 1) & (z < thresholds["ensemble"]))
    alarms = np.flatnonzero((labels == 0) & (z >= thresholds["ensemble"]))
    rows = [("Missed\npneumonia", missed[np.argsort(z[missed])][:6]),
            ("False\nalarm", alarms[np.argsort(-z[alarms])][:6])]
    fig, axes = plt.subplots(2, 6, figsize=(10.5, 4.2))
    for row, (title, picks) in enumerate(rows):
        for col in range(6):
            ax = axes[row, col]
            ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
            if col < len(picks):
                ax.imshow(data.images[picks[col]], cmap="gray", vmin=0, vmax=255)
                ax.set_title(f"p = {sigmoid(z[picks[col]]):.2g}", fontsize=9, fontweight="normal")
            else:
                ax.axis("off")
        axes[row, 0].set_ylabel(title, rotation=0, ha="right", va="center")
    fig.suptitle("Most confident external mistakes (ensemble)", fontweight="bold")
    fig.tight_layout()
    return plots.save(fig, "external_failures")


def main():
    preds = load_predictions()
    systems = system_log_odds(preds)
    thresholds = thresholds_from_validation(preds, systems)
    results = external_validation(preds, systems, thresholds)
    calibration = calibration_results(preds, systems)
    (config.RESULTS_DIR / "external_validation.json").write_text(json.dumps(results, indent=2))
    (config.RESULTS_DIR / "calibration.json").write_text(json.dumps(calibration, indent=2))

    figure_two_hospitals()
    figure_roc(preds, systems, thresholds)
    figure_site_comparison(results)
    figure_score_distributions(preds, systems, thresholds)
    figure_reliability(preds, systems, calibration)
    figure_failures(preds, systems, thresholds)

    for name, entry in results["systems"].items():
        print(f"\n{SYSTEM_NAMES[name]} (threshold p >= {entry['threshold_probability']:.4f})")
        for site in ("internal_val", "internal_test", "external_test"):
            r = entry[site]
            print(f"  {site:14s} " + "  ".join(
                f"{k} {r[k]:.3f} [{r['ci95'][k][0]:.3f}, {r['ci95'][k][1]:.3f}]"
                for k in ("auc", "sensitivity", "specificity")))
        c = calibration[name]
        print(f"  temperature {c['temperature']:.3f}")
        for site in ("internal_test", "external_test"):
            print(f"  {site:14s} " + "  ".join(
                f"{k} {c[site]['before'][k]:.3f} -> {c[site]['after'][k]:.3f}"
                for k in ("ece", "brier", "nll")))


if __name__ == "__main__":
    main()
