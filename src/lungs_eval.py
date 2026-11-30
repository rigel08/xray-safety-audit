"""Compare the lungs-only models with the originals, as pre-registered.

    python -m src.lungs_eval     # -> results/lungs/comparison.json, tables.md, a figure

Each arm gets its own threshold, temperature and warning cutoff from its own internal validation.
Differences are lungs-only minus original, bootstrapped by scoring both arms on the same
resampled images.
"""
import json

import matplotlib.pyplot as plt
import numpy as np

from src import config, greying, plots
from src.calibration import fit_temperature
from src.engine import predict
from src.lungs_train import checkpoint_path, load_lungs
from src.masks import RESULTS
from src.metrics import (auc, calibration_report, discrimination_report, ece, log_odds,
                         operating_point, percentile_interval, pick_threshold, sigmoid,
                         stratified_resamples)
from src.model import get_device, load_model
from src.ood import Mahalanobis, intensity_statistics
from src.predict import EVAL_SETS, load_predictions
from src.uncertainty import pooled_log_odds

PREDICTIONS = RESULTS / "predictions.npz"
SITES = ("internal_test", "external_test")
SYSTEMS = ("ensemble", "baseline")
ARMS = {"original": ("Original", "#52514e"), "lungs": ("Lungs only", "#1baf7a")}
DETECTORS = {"mahalanobis": "Mahalanobis (features)", "intensity": "Control: brightness only"}


def predict_arm(device, load=load_lungs, checkpoint_path=checkpoint_path,
                output=PREDICTIONS) -> dict:
    """Cache one arm's model outputs, in the same layout as the original cache."""
    data = {name: load(name) for name in ("internal_train", *EVAL_SETS)}
    logits = {name: [] for name in EVAL_SETS}
    features = {}
    for seed in config.ENSEMBLE_SEEDS:
        model = load_model(checkpoint_path(seed), device)
        for name in EVAL_SETS:
            out, f = predict(model, data[name][0], device)
            logits[name].append(out)
            if seed == config.BASELINE_SEED:
                features[name] = f
        if seed == config.BASELINE_SEED:
            features["internal_train"] = predict(model, data["internal_train"][0], device)[1]
    labels = data["internal_train"][1]
    by_features = Mahalanobis().fit(features["internal_train"], labels)
    by_brightness = Mahalanobis().fit(intensity_statistics(data["internal_train"][0]), labels)
    preds = {name: {"labels": data[name][1], "member_logits": np.stack(logits[name]),
                    "mahalanobis": by_features.score(features[name]),
                    "intensity": by_brightness.score(intensity_statistics(data[name][0])),
                    "ok": data[name][2]} for name in EVAL_SETS}
    np.savez_compressed(output, **{f"{s}/{k}": v for s, d in preds.items()
                                        for k, v in d.items()})
    return preds


def arm_scores(preds) -> dict:
    return {"baseline": {s: log_odds(preds[s]["member_logits"][config.BASELINE_SEED])
                         for s in EVAL_SETS},
            "ensemble": {s: pooled_log_odds(log_odds(preds[s]["member_logits"]))
                         for s in EVAL_SETS}}


def evaluate_arm(preds) -> dict:
    scores, y_val = arm_scores(preds), preds["internal_val"]["labels"]
    out = {"systems": {}, "per_seed": [], "shift": {}}
    for system in SYSTEMS:
        z_val = scores[system]["internal_val"]
        threshold = pick_threshold(y_val, z_val, config.TARGET_SENSITIVITY)
        temperature = fit_temperature(y_val, z_val)
        entry = {"threshold_log_odds": threshold, "temperature": temperature}
        for site in SITES:
            y, z = preds[site]["labels"], scores[system][site]
            entry[site] = discrimination_report(y, z, threshold)
            entry[site]["calibration"] = {"before": calibration_report(y, z),
                                          "after": calibration_report(y, z, temperature)}
        out["systems"][system] = entry
    for seed in config.ENSEMBLE_SEEDS:
        z = {s: log_odds(preds[s]["member_logits"][seed]) for s in EVAL_SETS}
        t = pick_threshold(y_val, z["internal_val"], config.TARGET_SENSITIVITY)
        row = {"seed": seed}
        for site in SITES:
            y = preds[site]["labels"]
            point = operating_point(y, z[site], t)
            row[site] = {"auc": auc(y, z[site]), "sensitivity": point["sensitivity"],
                         "specificity": point["specificity"]}
        out["per_seed"].append(row)
    for key in DETECTORS:
        inside, outside = preds["internal_test"][key], preds["external_test"][key]
        cutoff = float(np.percentile(preds["internal_val"][key], config.SHIFT_WARNING_PERCENTILE))
        out["shift"][key] = {
            "auroc": auc(np.r_[np.zeros(len(inside)), np.ones(len(outside))],
                         np.r_[inside, outside]),
            "internal_test_warned": float((inside > cutoff).mean()),
            "external_test_warned": float((outside > cutoff).mean())}
    return out


def paired(labels, statistic_a, statistic_b, names=("original", "lungs")) -> dict:
    """Difference b - a with a 95% interval; both are functions of the same index array."""
    everything = np.arange(len(labels))
    samples = [statistic_b(i) - statistic_a(i) for i in stratified_resamples(labels)]
    return {names[0]: float(statistic_a(everything)), names[1]: float(statistic_b(everything)),
            "difference": float(statistic_b(everything) - statistic_a(everything)),
            "ci95": percentile_interval(samples)}


def paired_differences(preds, arms, greyed, base="original", new="lungs") -> dict:
    """Every comparison as `new` minus `base`."""
    names = (base, new)
    scores = {arm: arm_scores(preds[arm]) for arm in names}
    out = {"systems": {}, "greyed": {}, "shift": {}}
    for system in SYSTEMS:
        out["systems"][system] = {}
        for site in SITES:
            y = preds[base][site]["labels"]
            assert np.array_equal(y, preds[new][site]["labels"]), "arms must be paired"

            def statistic(arm, metric, site=site, y=y, system=system):
                z = scores[arm][system][site]
                entry = arms[arm]["systems"][system]
                if metric == "auc":
                    return lambda i: auc(y[i], z[i])
                if metric == "ece":
                    return lambda i: ece(y[i], sigmoid(z[i]))
                if metric == "ece_scaled":
                    return lambda i: ece(y[i], sigmoid(z[i] / entry["temperature"]))
                return lambda i: operating_point(y[i], z[i], entry["threshold_log_odds"])[metric]

            out["systems"][system][site] = {
                m: paired(y, statistic(base, m), statistic(new, m), names)
                for m in ("auc", "sensitivity", "specificity", "ece", "ece_scaled")}
    # Specificity with a region greyed, ensemble.
    for site in SITES:
        y = preds[base][site]["labels"]
        out["greyed"][site] = {}
        for condition in ("border", "centre"):
            def spec(arm, site=site, y=y, condition=condition):
                z = pooled_log_odds(greyed[arm]["raw"][site][condition])
                t = arms[arm]["systems"]["ensemble"]["threshold_log_odds"]
                return lambda i: operating_point(y[i], z[i], t)["specificity"]

            def ranking(arm, site=site, y=y, condition=condition):
                z = pooled_log_odds(greyed[arm]["raw"][site][condition])
                return lambda i: auc(y[i], z[i])

            out["greyed"][site][condition] = {
                "specificity": paired(y, spec(base), spec(new), names),
                "auc": paired(y, ranking(base), ranking(new), names)}
    for key in DETECTORS:
        n_in = len(preds[base]["internal_test"]["labels"])
        n_out = len(preds[base]["external_test"]["labels"])
        site = np.r_[np.zeros(n_in), np.ones(n_out)].astype(int)

        def detector(arm, key=key, site=site):
            s = np.r_[preds[arm]["internal_test"][key], preds[arm]["external_test"][key]]
            return lambda i: auc(site[i], s[i])

        out["shift"][key] = paired(site, detector(base), detector(new), names)
    return out


def verdict(interval) -> str:
    low, high = interval
    if low > 0:
        return "lung cropping improved external ranking"
    if high < 0:
        return "lung cropping made external ranking worse"
    return "inconclusive"


def figure(results):
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))
    width, offsets = 0.36, {"original": -0.2, "lungs": 0.2}
    # 1: AUC, ensemble with CI, single seeds as dots
    for arm, (title, colour) in ARMS.items():
        entry = results["arms"][arm]["systems"]["ensemble"]
        for x, site in enumerate(SITES):
            value, (low, high) = entry[site]["auc"], entry[site]["ci95"]["auc"]
            axes[0].bar(x + offsets[arm], value, width, color=colour,
                        label=title if x == 0 else None)
            axes[0].errorbar(x + offsets[arm], value, [[value - low], [high - value]],
                             color=plots.INK, capsize=3, linewidth=1)
            seeds = [r[site]["auc"] for r in results["arms"][arm]["per_seed"]]
            axes[0].plot(np.full(len(seeds), x + offsets[arm] + 0.09), seeds, "o", markersize=4,
                         color=plots.SURFACE, markeredgecolor=plots.INK)
            axes[0].text(x + offsets[arm], high + 0.015, f"{value:.3f}", ha="center", fontsize=8)
    axes[0].set_xticks([0, 1], ["Internal test", "External test"])
    axes[0].set(title="ROC-AUC (ensemble; dots: seeds)", ylim=(0, 1.1))
    # 2: specificity when greyed
    conditions = ("none", "border", "centre")
    for ax, site, title in ((axes[1], "internal_test", "internal"),
                            (axes[2], "external_test", "external")):
        for arm, (name, colour) in ARMS.items():
            values = [results["greyed"][arm]["ensemble"][site][c]["specificity"]
                      for c in conditions]
            ax.bar(np.arange(3) + offsets[arm], values, width, color=colour, label=name)
            for x, value in enumerate(values):
                ax.text(x + offsets[arm], value + 0.015, f"{value:.2f}", ha="center", fontsize=8)
        ax.set_xticks(range(3), ["nothing", "border", "centre"])
        ax.set(title=f"Specificity, {title} test", xlabel="region greyed", ylim=(0, 1.1))
    for ax in axes:
        ax.grid(axis="x", visible=False)
    fig.legend(*axes[1].get_legend_handles_labels(), loc="lower center", ncols=2)
    fig.suptitle("Lungs-only inputs against the original models", fontsize=10)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return plots.save(fig, "lung_comparison")


def tables(results) -> str:
    def ci(r):
        return f"{r['difference']:+.3f} ({r['ci95'][0]:+.3f} to {r['ci95'][1]:+.3f})"

    def table(header, rows):
        return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
                         + ["| " + " | ".join(r) + " |" for r in rows])

    names = {"ensemble": "Ensemble", "baseline": "Single (seed 0)"}
    sites = {"internal_test": "Internal", "external_test": "External"}
    diff = results["paired"]
    parts = ["# Lungs-only experiment",
             f"Primary outcome: {config.LUNG_PRIMARY_OUTCOME}: "
             f"{ci(diff['systems']['ensemble']['external_test']['auc'])}. "
             f"Pre-registered reading: **{results['verdict']}**."]
    masks = json.loads((RESULTS / "masks.json").read_text())
    parts += ["## Masks", table(["Set", "Images", "Failed", "Failed, negatives",
                                  "Failed, pneumonia"], [
        [n, str(v["images"]), f"{v['failed']} ({v['failed_fraction']:.1%})",
         *(f"{c['failed']} ({c['failed_fraction']:.1%})" for c in v["by_class"].values())]
        for n, v in masks["sets"].items()])]
    parts += ["## Paired comparison", table(
        ["Model", "Site", "Metric", "Original", "Lungs only", "Difference (95% CI)"],
        [[names[s], sites[t], m, f"{r['original']:.3f}", f"{r['lungs']:.3f}", ci(r)]
         for s, by_site in diff["systems"].items() for t, metrics in by_site.items()
         for m, r in metrics.items()])]
    parts += ["## Each arm with its own intervals", table(
        ["Arm", "Model", "Site", "AUC", "Sensitivity", "Specificity", "T", "ECE", "ECE scaled"],
        [[ARMS[a][0], names[s], sites[t],
          *(f"{e[t][m]:.3f} ({e[t]['ci95'][m][0]:.3f} to {e[t]['ci95'][m][1]:.3f})"
            for m in ("auc", "sensitivity", "specificity")), f"{e['temperature']:.2f}",
          f"{e[t]['calibration']['before']['ece']:.3f}",
          f"{e[t]['calibration']['after']['ece']:.3f}"]
         for a, arm in results["arms"].items() for s, e in arm["systems"].items() for t in sites])]
    parts += ["## Per seed", table(
        ["Seed", "Int AUC orig", "Int AUC lungs", "Ext AUC orig", "Ext AUC lungs",
         "Ext sens orig", "Ext sens lungs", "Ext spec orig", "Ext spec lungs"],
        [[str(a["seed"]), f"{a['internal_test']['auc']:.3f}", f"{b['internal_test']['auc']:.3f}",
          *(f"{r['external_test'][m]:.3f}" for m in ("auc", "sensitivity", "specificity")
            for r in (a, b))]
         for a, b in zip(results["arms"]["original"]["per_seed"],
                         results["arms"]["lungs"]["per_seed"])])]
    parts += ["## Greying test", table(
        ["Arm", "Model", "Site", "Greyed", "AUC", "Sensitivity", "Specificity"],
        [[ARMS[a][0], s, sites[t], c, f"{r['auc']:.3f}", f"{r['sensitivity']:.3f}",
          f"{r['specificity']:.3f}"]
         for a, by in results["greyed"].items() for s, st in by.items()
         for t, cs in st.items() for c, r in cs.items()])]
    parts += ["## Greying, paired difference (ensemble)", table(
        ["Site", "Greyed", "Metric", "Original", "Lungs only", "Difference (95% CI)"],
        [[sites[t], c, m, f"{r['original']:.3f}", f"{r['lungs']:.3f}", ci(r)]
         for t, cs in diff["greyed"].items() for c, ms in cs.items() for m, r in ms.items()])]
    parts += ["## Shift detection", table(
        ["Detector", "AUROC original", "AUROC lungs", "Difference (95% CI)",
         "Warned int orig / lungs", "Warned ext orig / lungs"],
        [[DETECTORS[k], f"{r['original']:.3f}", f"{r['lungs']:.3f}", ci(r),
          *(" / ".join(f"{results['arms'][a]['shift'][k][w]:.1%}" for a in ARMS)
            for w in ("internal_test_warned", "external_test_warned"))]
         for k, r in diff["shift"].items()])]
    d = results["descriptive_external_by_mask"]
    parts += ["## External AUC by mask status (descriptive)", table(
        ["Images", "n", "Original", "Lungs only"],
        [[k, str(v["n"]), *("n/a" if v[a] is None else f"{v[a]:.3f}" for a in ARMS)]
         for k, v in d.items()])]
    return "\n\n".join(parts) + "\n"


def main():
    device = get_device()
    preds = {"original": load_predictions(), "lungs": predict_arm(device)}
    arms = {arm: evaluate_arm(p) for arm, p in preds.items()}

    lung_sets = {name: load_lungs(name)[:2] for name in EVAL_SETS}
    sets = {"original": greying.original_sets(), "lungs": lung_sets}
    paths = {"original": [config.CHECKPOINT_DIR / f"member_{s}.pt" for s in config.ENSEMBLE_SEEDS],
             "lungs": [checkpoint_path(s) for s in config.ENSEMBLE_SEEDS]}
    greyed = {}
    for arm in ARMS:
        raw = greying.run(sets[arm], paths[arm], device)
        greyed[arm] = {"raw": raw, "summary": greying.summarise(sets[arm], raw)}

    differences = paired_differences(preds, arms, greyed)
    ok = preds["lungs"]["external_test"]["ok"]
    y = preds["lungs"]["external_test"]["labels"]
    z = {a: arm_scores(preds[a])["ensemble"]["external_test"] for a in ARMS}
    by_mask = {title: {"n": int(m.sum()),
                       **{a: auc(y[m], z[a][m]) if len(np.unique(y[m])) == 2 else None
                          for a in ARMS}}
               for title, m in (("mask passed", ok), ("mask failed", ~ok))}
    results = {
        "verdict": verdict(differences["systems"][config.LUNG_PRIMARY_SYSTEM]
                           ["external_test"]["auc"]["ci95"]),
        "arms": arms, "paired": differences,
        "greyed": {a: g["summary"] for a, g in greyed.items()},
        "descriptive_external_by_mask": by_mask}
    (RESULTS / "comparison.json").write_text(json.dumps(results, indent=2))
    (RESULTS / "tables.md").write_text(tables(results))
    figure(results)
    primary = differences["systems"]["ensemble"]["external_test"]["auc"]
    print(f"Primary: external AUC {primary['original']:.3f} -> {primary['lungs']:.3f}, difference "
          f"{primary['difference']:+.3f} {primary['ci95']} -> {results['verdict']}")


if __name__ == "__main__":
    main()
