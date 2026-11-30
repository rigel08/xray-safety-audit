"""Step 7: how many labelled images does the new hospital have to provide?

    python -m src.adapt            # resumes: finished runs are kept
    python -m src.adapt --force

Methods, all starting from the baseline model:
  source        nothing changes (0 external labels, 0 external images)
  adabn         BatchNorm statistics recomputed on UNLABELLED pool images (0 labels)
  recalibrate   weights frozen; threshold and Platt scaling refitted on N labelled images
  finetune      all weights updated on the N labelled images

Rules: the N labelled images (half pneumonia) come from the external pool and are the only
external labels a method sees. Training settings are fixed in config.py, not tuned. Because a
fine-tuned model is over-confident on its own training images, its threshold and calibration
come from 5-fold cross-fitting: each image is scored by a model that did not train on it.
The external test set is only ever scored.
"""
import argparse
import json
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from src import config, plots
from src.calibration import fit_platt, fit_temperature
from src.data import load_external, load_internal
from src.engine import fit, predict, to_input
from src.metrics import (brier, discrimination_report, ece, log_odds, operating_point,
                         pick_threshold, sigmoid, auc)
from src.model import get_device, load_model
from src.train import checkpoint_path

RUNS = config.RESULTS_DIR / "adaptation_runs.json"
SUMMARY = config.RESULTS_DIR / "adaptation.json"
METHOD_NAMES = {"source": "No adaptation", "adabn": "BatchNorm update (unlabelled)",
                "recalibrate": "Recalibrate only", "finetune": "Fine-tune"}


def labelled_subset(labels: np.ndarray, n: int, draw: int) -> np.ndarray:
    """n pool indices, half pneumonia. Within a draw the 50 are inside the 200 inside the 1000,
    so the learning curve compares more labels, not different luck."""
    rng = np.random.default_rng([config.DATA_SEED, 100 + draw])
    positives = rng.permutation(np.flatnonzero(labels == 1))
    negatives = rng.permutation(np.flatnonzero(labels == 0))
    if n // 2 > min(len(positives), len(negatives)):
        raise ValueError(f"the pool is too small for {n} balanced labels")
    return np.sort(np.concatenate([positives[:n // 2], negatives[:n // 2]]))


def stratified_folds(labels: np.ndarray, k: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    folds = np.empty(len(labels), dtype=int)
    for c in np.unique(labels):
        members = rng.permutation(np.flatnonzero(labels == c))
        folds[members] = np.arange(len(members)) % k
    return folds


class Context:
    """Data and the source model, loaded once."""

    def __init__(self):
        self.device = get_device()
        self.pool = load_external("pool")
        self.test = load_external("test")
        self.internal_val = load_internal("val")
        self.internal_test = load_internal("test")
        self.source = load_model(checkpoint_path(config.BASELINE_SEED), self.device)
        self.source_threshold = pick_threshold(
            self.internal_val.labels, self.score(self.source, self.internal_val.images),
            config.TARGET_SENSITIVITY)
        self.source_temperature = fit_temperature(
            self.internal_val.labels, self.score(self.source, self.internal_val.images))

    def score(self, model, images) -> np.ndarray:
        return log_odds(predict(model, images, self.device)[0])

    def fine_tune(self, indices: np.ndarray, seed: int):
        model = load_model(checkpoint_path(config.BASELINE_SEED), self.device)
        fit(model, self.pool.images[indices], self.pool.labels[indices], device=self.device,
            epochs=config.ADAPT_EPOCHS, lr=config.ADAPT_LEARNING_RATE,
            batch_size=config.BATCH_SIZE, weight_decay=config.WEIGHT_DECAY, seed=seed,
            freeze_batchnorm=True)  # 50 images cannot estimate BatchNorm statistics
        return model

    def evaluate(self, model, threshold: float, platt=(1.0, 0.0)) -> dict:
        z = self.score(model, self.test.images)
        probs = sigmoid(platt[0] * z + platt[1])
        external = discrimination_report(self.test.labels, z, threshold)
        external.update(ece=ece(self.test.labels, probs), brier=brier(self.test.labels, probs))
        z_internal = self.score(model, self.internal_test.images)
        point = operating_point(self.internal_test.labels, z_internal, threshold)
        internal = {"auc": auc(self.internal_test.labels, z_internal),
                    "sensitivity": point["sensitivity"], "specificity": point["specificity"]}
        return {"threshold_log_odds": threshold, "platt": list(platt),
                "external_test": external, "internal_test": internal}


@torch.no_grad()
def update_batchnorm(model, images: np.ndarray, device, batch_size: int = 64):
    """AdaBN: replace each BatchNorm layer's stored mean and variance with the new site's."""
    model.eval()
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.reset_running_stats()
            module.momentum = None  # cumulative average over every batch
            module.train()
    order = np.random.default_rng(config.DATA_SEED).permutation(len(images))
    for start in range(0, len(images), batch_size):
        batch = torch.from_numpy(images[order[start:start + batch_size]]).to(device)
        model.features(to_input(batch))
    return model.eval()


def run_source(ctx: Context) -> dict:
    return ctx.evaluate(ctx.source, ctx.source_threshold, (1 / ctx.source_temperature, 0.0))


def run_adabn(ctx: Context) -> dict:
    model = load_model(checkpoint_path(config.BASELINE_SEED), ctx.device)
    update_batchnorm(model, ctx.pool.images, ctx.device)  # labels are never read
    result = ctx.evaluate(model, ctx.source_threshold, (1 / ctx.source_temperature, 0.0))
    result["unlabelled_images"] = len(ctx.pool)
    return result


def run_recalibrate(ctx: Context, n: int, draw: int) -> dict:
    index = labelled_subset(ctx.pool.labels, n, draw)
    labels, z = ctx.pool.labels[index], ctx.score(ctx.source, ctx.pool.images[index])
    threshold = pick_threshold(labels, z, config.TARGET_SENSITIVITY)
    return ctx.evaluate(ctx.source, threshold, fit_platt(labels, z))


def run_finetune(ctx: Context, n: int, draw: int) -> dict:
    index = labelled_subset(ctx.pool.labels, n, draw)
    labels = ctx.pool.labels[index]
    folds = stratified_folds(labels, config.ADAPT_FOLDS, seed=draw)
    out_of_fold = np.empty(len(index))
    for k in range(config.ADAPT_FOLDS):
        model = ctx.fine_tune(index[folds != k], seed=draw)
        out_of_fold[folds == k] = ctx.score(model, ctx.pool.images[index[folds == k]])
    threshold = pick_threshold(labels, out_of_fold, config.TARGET_SENSITIVITY)
    platt = fit_platt(labels, out_of_fold)
    return ctx.evaluate(ctx.fine_tune(index, seed=draw), threshold, platt)


def planned_runs(pool_labels: np.ndarray):
    all_balanced = int(2 * min((pool_labels == 1).sum(), (pool_labels == 0).sum()))
    yield "source", 0, 0
    yield "adabn", 0, 0
    for n in config.LABEL_BUDGETS:
        for draw in config.ADAPT_DRAWS:
            yield "recalibrate", n, draw
            yield "finetune", n, draw
    # Reference: every balanced label in the pool (the draws differ only in training seed).
    for draw in config.REFERENCE_DRAWS:
        yield "recalibrate", all_balanced, draw
        yield "finetune", all_balanced, draw


def summarise(runs: list[dict]) -> dict:
    groups = {}
    for run in runs:
        groups.setdefault((run["method"], run["n_labels"]), []).append(run)
    rows = []
    for (method, n), members in sorted(groups.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        row = {"method": method, "n_labels": n, "draws": len(members)}
        for site, metrics in (("external_test", ("auc", "sensitivity", "specificity",
                                                 "accuracy", "ece", "brier")),
                              ("internal_test", ("auc", "sensitivity", "specificity"))):
            for metric in metrics:
                values = [m[site][metric] for m in members]
                row[f"{site.split('_')[0]}_{metric}"] = {
                    "mean": float(np.mean(values)), "min": float(np.min(values)),
                    "max": float(np.max(values))}
        row["draws_meeting_sensitivity_target"] = int(sum(
            m["external_test"]["sensitivity"] >= config.TARGET_SENSITIVITY for m in members))
        rows.append(row)
    return {"label_budgets": list(config.LABEL_BUDGETS), "rows": rows}


def figure_adaptation(summary: dict):
    rows = summary["rows"]
    budgets = sorted({r["n_labels"] for r in rows})
    position = {n: i for i, n in enumerate(budgets)}
    ticks = [str(n) for n in budgets]
    ticks[-1] = f"all\n({budgets[-1]})"
    panels = (("external_auc", "External ROC-AUC"), ("external_sensitivity", "External sensitivity"),
              ("external_specificity", "External specificity"),
              ("external_ece", "External calibration error (ECE)"),
              ("internal_auc", "Internal ROC-AUC (forgetting)"))
    styles = {"recalibrate": (plots.SERIES[4], "s", -0.06), "finetune": (plots.SERIES[2], "o", 0.06),
              "adabn": ("#6250d6", "D", 0.14)}
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.2))
    source = next(r for r in rows if r["method"] == "source")
    for ax, (key, title) in zip(axes.ravel(), panels):
        ax.axhline(source[key]["mean"], color=plots.MUTED, linestyle="--", linewidth=1.2,
                   label="No adaptation")
        for method, (colour, marker, nudge) in styles.items():
            chosen = [r for r in rows if r["method"] == method]
            x = [position[r["n_labels"]] + nudge for r in chosen]
            mean = np.array([r[key]["mean"] for r in chosen])
            low = np.array([r[key]["min"] for r in chosen])
            high = np.array([r[key]["max"] for r in chosen])
            spread = np.clip([mean - low, high - mean], 0, None)  # rounding can give -1e-17
            ax.errorbar(x, mean, yerr=spread, color=colour, marker=marker,
                        markersize=6, capsize=3, linewidth=1.8, label=METHOD_NAMES[method])
        if key.endswith("sensitivity"):
            ax.axhline(config.TARGET_SENSITIVITY, color=plots.INK, linestyle=":", linewidth=1)
        ax.set_xticks(range(len(budgets)), ticks)
        ax.set(title=title, xlabel="labelled external images")
    legend_axis = axes.ravel()[-1]
    legend_axis.axis("off")
    legend_axis.legend(*axes[0, 0].get_legend_handles_labels(), loc="center left", fontsize=10)
    legend_axis.text(0, 0.18, "Points: mean over random labelled subsets.\nBars: min to max.\n"
                     "Dotted: 0.95 sensitivity target.", transform=legend_axis.transAxes,
                     color=plots.INK_2, fontsize=9)
    fig.tight_layout()
    return plots.save(fig, "adaptation")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--force", action="store_true", help="discard finished runs")
    args = parser.parse_args()
    runs = [] if args.force or not RUNS.exists() else json.loads(RUNS.read_text())
    done = {(r["method"], r["n_labels"], r["draw"]) for r in runs}
    ctx = Context()
    runners = {"source": run_source, "adabn": run_adabn}
    for method, n, draw in planned_runs(ctx.pool.labels):
        if (method, n, draw) in done:
            continue
        start = time.time()
        if method in runners:
            result = runners[method](ctx)
        else:
            result = {"recalibrate": run_recalibrate, "finetune": run_finetune}[method](ctx, n, draw)
        runs.append({"method": method, "n_labels": n, "draw": draw,
                     "seconds": time.time() - start, **result})
        RUNS.write_text(json.dumps(runs, indent=2))  # save after every run
        e = result["external_test"]
        print(f"{method:11s} n={n:5d} draw={draw} | ext AUC {e['auc']:.3f} sens "
              f"{e['sensitivity']:.3f} spec {e['specificity']:.3f} ECE {e['ece']:.3f} | int AUC "
              f"{result['internal_test']['auc']:.3f} | {time.time() - start:.0f}s", flush=True)
    summary = summarise(runs)
    SUMMARY.write_text(json.dumps(summary, indent=2))
    figure_adaptation(summary)
    print(f"Saved {SUMMARY.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
