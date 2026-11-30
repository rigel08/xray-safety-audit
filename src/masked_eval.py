"""Score the lung-masked models as pre-registered, next to the original and lung-crop models.

    python -m src.masked_eval     # -> results/masked/comparison.json, tables.md, a figure
"""
import json

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression

from src import config, greying, plots
from src.lungs_eval import (DETECTORS, SITES, arm_scores, evaluate_arm, paired,
                            paired_differences, predict_arm)
from src.lungs_eval import PREDICTIONS as LUNG_PREDICTIONS
from src.lungs_train import checkpoint_path as lungs_checkpoint
from src.lungs_train import load_lungs
from src.masked import RESULTS, load_masked, load_masks
from src.masked_train import checkpoint_path as masked_checkpoint
from src.metrics import auc, operating_point, percentile_interval, stratified_resamples
from src.model import get_device
from src.predict import EVAL_SETS, load_predictions
from src.train import checkpoint_path as original_checkpoint
from src.uncertainty import pooled_log_odds

ARMS = {"original": ("Original", "#52514e"), "lungs": ("Lung crop", "#1baf7a"),
        "masked": ("Lung masked", "#eda100")}
SITE_NAMES = {"internal_test": "Internal", "external_test": "External"}


def load_lung_predictions() -> dict:
    out = {name: {} for name in EVAL_SETS}
    with np.load(LUNG_PREDICTIONS) as npz:
        for key in npz.files:
            name, array = key.split("/")
            out[name][array] = npz[key]
    return out


def verdict(interval) -> str:
    low, high = interval
    if low > 0:
        return "lung masking improved external ranking"
    if high < 0:
        return "lung masking made external ranking worse"
    return "inconclusive"


def collapse_reading(drop: float) -> str:
    if drop >= config.MASKED_COLLAPSE:
        return "still collapses"
    if drop <= config.MASKED_NO_COLLAPSE:
        return "no longer collapses"
    return "partly reduced"


def greying_drops(preds, arms, greyed) -> dict:
    """Within each arm: ensemble specificity ungreyed minus greyed, paired over images."""
    out = {}
    for arm in ARMS:
        threshold = arms[arm]["systems"]["ensemble"]["threshold_log_odds"]
        out[arm] = {}
        for site in SITES:
            y = preds[arm][site]["labels"]
            out[arm][site] = {}
            for condition in ("border", "centre"):
                def spec(c, arm=arm, site=site, y=y, t=threshold):
                    z = pooled_log_odds(greyed[arm]["raw"][site][c])
                    return lambda i: operating_point(y[i], z[i], t)["specificity"]

                # difference = ungreyed - greyed
                r = paired(y, spec(condition), spec("none"), ("greyed", "ungreyed"))
                out[arm][site][condition] = {
                    "ungreyed": r["ungreyed"], "greyed": r["greyed"], "drop": r["difference"],
                    "ci95": r["ci95"]}
    return out


def outline_control() -> dict:
    """How well does the mask shape alone predict the label? No pixel intensities are used."""
    def features(name):
        mask = load_masks(name).astype(np.float64)
        n, size = len(mask), config.MASKED_OUTLINE_SIZE
        k = mask.shape[1] // size
        small = mask.reshape(n, size, k, size, k).mean(axis=(2, 4))
        return small.reshape(n, -1), load_masked(name)[1]

    x, y = features("internal_train")
    model = LogisticRegression(max_iter=5000).fit(x, y)
    out = {}
    for site in SITES:
        x, y = features(site)
        z = model.decision_function(x)
        samples = [auc(y[i], z[i]) for i in stratified_resamples(y)]
        out[site] = {"auc": auc(y, z), "ci95": percentile_interval(samples)}
    return out


def figure(results):
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))
    width, offsets = 0.27, {"original": -0.29, "lungs": 0.0, "masked": 0.29}
    for arm, (title, colour) in ARMS.items():
        entry = results["arms"][arm]["systems"]["ensemble"]
        for x, site in enumerate(SITES):
            value, (low, high) = entry[site]["auc"], entry[site]["ci95"]["auc"]
            axes[0].bar(x + offsets[arm], value, width, color=colour,
                        label=title if x == 0 else None)
            axes[0].errorbar(x + offsets[arm], value, [[value - low], [high - value]],
                             color=plots.INK, capsize=3, linewidth=1)
            seeds = [r[site]["auc"] for r in results["arms"][arm]["per_seed"]]
            axes[0].plot(np.full(len(seeds), x + offsets[arm] + 0.07), seeds, "o", markersize=3.5,
                         color=plots.SURFACE, markeredgecolor=plots.INK)
            axes[0].text(x + offsets[arm], high + 0.015, f"{value:.3f}", ha="center", fontsize=7.5)
    axes[0].set_xticks([0, 1], ["Internal test", "External test"])
    axes[0].set(title="ROC-AUC (ensemble; dots: seeds)", ylim=(0, 1.1))
    conditions = ("none", "border", "centre")
    for ax, site in zip(axes[1:], SITES):
        for arm, (title, colour) in ARMS.items():
            values = [results["greyed"][arm]["ensemble"][site][c]["specificity"]
                      for c in conditions]
            ax.bar(np.arange(3) + offsets[arm], values, width, color=colour, label=title)
            for x, value in enumerate(values):
                ax.text(x + offsets[arm], value + 0.015, f"{value:.2f}", ha="center", fontsize=7.5)
        ax.set_xticks(range(3), ["nothing", "border", "centre"])
        ax.set(title=f"Specificity, {SITE_NAMES[site].lower()} test", xlabel="region greyed",
               ylim=(0, 1.1))
    for ax in axes:
        ax.grid(axis="x", visible=False)
    fig.legend(*axes[1].get_legend_handles_labels(), loc="lower center", ncols=3)
    fig.suptitle("Original, lung-cropped and lung-masked models", fontsize=10)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return plots.save(fig, "masked_comparison")


def tables(results) -> str:
    def ci(value, interval):
        return f"{value:+.3f} ({interval[0]:+.3f} to {interval[1]:+.3f})"

    def table(header, rows):
        return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
                         + ["| " + " | ".join(r) + " |" for r in rows])

    names = {"ensemble": "Ensemble", "baseline": "Single (seed 0)"}
    primary = results["paired"]["original"]["systems"]["ensemble"]["external_test"]["auc"]
    parts = ["# Lung-masked experiment",
             f"Primary outcome (external ensemble AUC, lung-masked minus original): "
             f"{ci(primary['difference'], primary['ci95'])}. "
             f"Pre-registered reading: **{results['verdict']}**.",
             f"Greying, internal border specificity drop of the masked ensemble: "
             f"{results['drops']['masked']['internal_test']['border']['drop']:.3f}. "
             f"Pre-registered reading: **{results['collapse_reading']}**."]
    masks = results["masks"]["sets"]
    parts += ["## Masked inputs", table(
        ["Set", "Template masks", "Visible, no pneumonia", "Visible, pneumonia",
         "Border region visible", "Centre region visible"],
        [[n, f"{v['failed']} of {v['images']}",
          *(f"{c['median_visible']:.1%}" for c in v["by_class"].values()),
          *(f"{v['region_visible'][c]:.1%}" for c in ("border", "centre"))]
         for n, v in masks.items()])]
    parts += ["## Outline-only control", table(["Site", "AUC from mask shape alone (95% CI)"], [
        [SITE_NAMES[s], f"{r['auc']:.3f} ({r['ci95'][0]:.3f} to {r['ci95'][1]:.3f})"]
        for s, r in results["outline_control"].items()])]
    parts += ["## Each arm", table(
        ["Arm", "Model", "Site", "AUC", "Sensitivity", "Specificity", "T", "ECE", "ECE scaled"],
        [[ARMS[a][0], names[s], SITE_NAMES[t],
          *(f"{e[t][m]:.3f} ({e[t]['ci95'][m][0]:.3f} to {e[t]['ci95'][m][1]:.3f})"
            for m in ("auc", "sensitivity", "specificity")), f"{e['temperature']:.2f}",
          f"{e[t]['calibration']['before']['ece']:.3f}",
          f"{e[t]['calibration']['after']['ece']:.3f}"]
         for a, arm in results["arms"].items() for s, e in arm["systems"].items() for t in SITES])]
    for base, diff in results["paired"].items():
        parts += [f"## Lung masked minus {ARMS[base][0].lower()} (paired)", table(
            ["Model", "Site", "Metric", ARMS[base][0], "Lung masked", "Difference (95% CI)"],
            [[names[s], SITE_NAMES[t], m, f"{r[base]:.3f}", f"{r['masked']:.3f}",
              ci(r["difference"], r["ci95"])]
             for s, by_site in diff["systems"].items() for t, ms in by_site.items()
             for m, r in ms.items()]
            + [["Ensemble", SITE_NAMES[t], f"{m}, {c} greyed", f"{r[base]:.3f}",
                f"{r['masked']:.3f}", ci(r["difference"], r["ci95"])]
               for t, cs in diff["greyed"].items() for c, ms in cs.items() for m, r in ms.items()]
            + [["Detector", "Both", f"{DETECTORS[k]} AUROC", f"{r[base]:.3f}",
                f"{r['masked']:.3f}", ci(r["difference"], r["ci95"])]
               for k, r in diff["shift"].items()])]
    parts += ["## Specificity drop when greyed (ensemble, within each arm)", table(
        ["Arm", "Site", "Greyed", "Ungreyed", "Greyed spec", "Drop (95% CI)"],
        [[ARMS[a][0], SITE_NAMES[s], c, f"{r['ungreyed']:.3f}", f"{r['greyed']:.3f}",
          f"{r['drop']:.3f} ({r['ci95'][0]:.3f} to {r['ci95'][1]:.3f})"]
         for a, by in results["drops"].items() for s, cs in by.items() for c, r in cs.items()])]
    parts += ["## Per seed", table(
        ["Arm", "Seed", "Int AUC", "Ext AUC", "Ext sens", "Ext spec", "Int spec",
         "Int spec border", "Int spec centre"],
        [[ARMS[a][0], str(r["seed"]), f"{r['internal_test']['auc']:.3f}",
          *(f"{r['external_test'][m]:.3f}" for m in ("auc", "sensitivity", "specificity")),
          *(f"{results['greyed'][a]['seed_' + str(r['seed'])]['internal_test'][c]['specificity']:.3f}"
            for c in ("none", "border", "centre"))]
         for a, arm in results["arms"].items() for r in arm["per_seed"]])]
    parts += ["## Warned images", table(
        ["Arm", "Detector", "Internal warned", "External warned"],
        [[ARMS[a][0], DETECTORS[k], f"{r['internal_test_warned']:.1%}",
          f"{r['external_test_warned']:.1%}"]
         for a, arm in results["arms"].items() for k, r in arm["shift"].items()])]
    d = results["descriptive_external_by_mask"]
    parts += ["## External AUC by mask status (descriptive)", table(
        ["Images", "n", *(t for t, _ in ARMS.values())],
        [[k, str(v["n"]), *("n/a" if v[a] is None else f"{v[a]:.3f}" for a in ARMS)]
         for k, v in d.items()])]
    return "\n\n".join(parts) + "\n"


def main():
    device = get_device()
    preds = {"original": load_predictions(), "lungs": load_lung_predictions(),
             "masked": predict_arm(device, load_masked, masked_checkpoint,
                                   RESULTS / "predictions.npz")}
    arms = {arm: evaluate_arm(p) for arm, p in preds.items()}
    sets = {"original": greying.original_sets(),
            "lungs": {n: load_lungs(n)[:2] for n in EVAL_SETS},
            "masked": {n: load_masked(n)[:2] for n in EVAL_SETS}}
    checkpoints = {"original": original_checkpoint, "lungs": lungs_checkpoint,
                   "masked": masked_checkpoint}
    greyed = {}
    for arm in ARMS:
        for name in EVAL_SETS:
            assert np.array_equal(sets[arm][name][1], preds["original"][name]["labels"])
        raw = greying.run(sets[arm], [checkpoints[arm](s) for s in config.ENSEMBLE_SEEDS], device)
        greyed[arm] = {"raw": raw, "summary": greying.summarise(sets[arm], raw)}
    differences = {base: paired_differences(preds, arms, greyed, base=base, new="masked")
                   for base in ("original", "lungs")}
    drops = greying_drops(preds, arms, greyed)
    ok = preds["masked"]["external_test"]["ok"]
    y = preds["masked"]["external_test"]["labels"]
    z = {a: arm_scores(preds[a])["ensemble"]["external_test"] for a in ARMS}
    by_mask = {title: {"n": int(m.sum()),
                       **{a: auc(y[m], z[a][m]) if len(np.unique(y[m])) == 2 else None
                          for a in ARMS}}
               for title, m in (("mask passed", ok), ("mask failed", ~ok))}
    primary = differences["original"]["systems"]["ensemble"]["external_test"]["auc"]
    results = {
        "verdict": verdict(primary["ci95"]),
        "collapse_reading": collapse_reading(drops["masked"]["internal_test"]["border"]["drop"]),
        "arms": arms, "paired": differences, "drops": drops,
        "greyed": {a: g["summary"] for a, g in greyed.items()},
        "outline_control": outline_control(),
        "masks": json.loads((RESULTS / "masks.json").read_text()),
        "descriptive_external_by_mask": by_mask}
    (RESULTS / "comparison.json").write_text(json.dumps(results, indent=2))
    (RESULTS / "tables.md").write_text(tables(results))
    figure(results)
    print(f"Primary: external AUC {primary['original']:.3f} -> {primary['masked']:.3f}, difference "
          f"{primary['difference']:+.3f} {primary['ci95']} -> {results['verdict']}")
    print(f"Greying: {results['collapse_reading']}")


if __name__ == "__main__":
    main()
