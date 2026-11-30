"""Metrics, the decision threshold, calibration measures and bootstrap intervals.

Convention used everywhere: `score` is the pneumonia log-odds  z = logit_pneumonia - logit_normal,
`p = sigmoid(z)` is the predicted probability, and a case is flagged when  z >= threshold.
Thresholds are chosen and applied on z, because probabilities pile up so close to 0 and 1 that
they are awkward to compare.
"""
import numpy as np
from sklearn.metrics import roc_auc_score

from src.config import BOOTSTRAP_SEED, ECE_BINS, N_BOOTSTRAP


def sigmoid(z):
    z = np.asarray(z, dtype=np.float64)
    return np.exp(-np.logaddexp(0.0, -z))  # 1 / (1 + e^-z) without overflow


def log_odds(logits: np.ndarray) -> np.ndarray:
    """(..., 2) logits -> pneumonia log-odds."""
    logits = np.asarray(logits, dtype=np.float64)
    return logits[..., 1] - logits[..., 0]


def pick_threshold(labels, scores, target_sensitivity: float) -> float:
    """The highest threshold that still catches at least `target_sensitivity` of the positives.

    Higher thresholds mean fewer false alarms, so among all thresholds meeting the sensitivity
    requirement this one has the best specificity.
    """
    positives = np.sort(np.asarray(scores)[np.asarray(labels) == 1])[::-1]
    needed = int(np.ceil(target_sensitivity * len(positives) - 1e-9))
    return float(positives[needed - 1])


def confusion(labels, flagged):
    labels, flagged = np.asarray(labels).astype(bool), np.asarray(flagged).astype(bool)
    return (int((flagged & labels).sum()), int((~flagged & ~labels).sum()),
            int((flagged & ~labels).sum()), int((~flagged & labels).sum()))  # tp tn fp fn


def operating_point(labels, scores, threshold) -> dict:
    tp, tn, fp, fn = confusion(labels, np.asarray(scores) >= threshold)

    def ratio(a, b):
        return a / b if b else float("nan")

    return {"sensitivity": ratio(tp, tp + fn), "specificity": ratio(tn, tn + fp),
            "ppv": ratio(tp, tp + fp), "npv": ratio(tn, tn + fn),
            "accuracy": ratio(tp + tn, tp + tn + fp + fn),
            "tp": tp, "tn": tn, "fp": fp, "fn": fn}


def auc(labels, scores) -> float:
    return float(roc_auc_score(labels, scores))


def ppv_npv_at_prevalence(sensitivity, specificity, prevalence):
    """Bayes' rule: what a flag (or a clear) means where `prevalence` of patients are sick."""
    tp, fn = sensitivity * prevalence, (1 - sensitivity) * prevalence
    tn, fp = specificity * (1 - prevalence), (1 - specificity) * (1 - prevalence)
    return (tp / (tp + fp) if tp + fp else float("nan"),
            tn / (tn + fn) if tn + fn else float("nan"))


# --- Calibration ----------------------------------------------------------------------------

def reliability_bins(labels, probs, n_bins: int = ECE_BINS) -> dict:
    """Group predictions into equal-width probability bins; compare claimed and observed rates."""
    labels, probs = np.asarray(labels, dtype=float), np.asarray(probs, dtype=float)
    which = np.minimum((probs * n_bins).astype(int), n_bins - 1)  # p = 1.0 goes in the last bin
    count = np.bincount(which, minlength=n_bins)
    safe = np.maximum(count, 1)
    return {"count": count,
            "mean_predicted": np.bincount(which, probs, n_bins) / safe,
            "observed_rate": np.bincount(which, labels, n_bins) / safe}


def ece(labels, probs, n_bins: int = ECE_BINS) -> float:
    """Expected calibration error: the average |claimed - observed| gap, weighted by bin size."""
    bins = reliability_bins(labels, probs, n_bins)
    gaps = np.abs(bins["mean_predicted"] - bins["observed_rate"])
    return float(np.sum(bins["count"] * gaps) / np.sum(bins["count"]))


def brier(labels, probs) -> float:
    return float(np.mean((np.asarray(probs, dtype=float) - np.asarray(labels)) ** 2))


def nll(labels, scores) -> float:
    """Mean negative log-likelihood (log loss), computed from log-odds so it cannot overflow."""
    labels, scores = np.asarray(labels, dtype=float), np.asarray(scores, dtype=float)
    return float(np.mean(np.logaddexp(0.0, scores) - labels * scores))


# --- Uncertainty about the numbers themselves -------------------------------------------------

def stratified_resamples(labels, n_boot: int = N_BOOTSTRAP, seed: int = BOOTSTRAP_SEED):
    """Index arrays that resample each class with replacement, keeping class counts fixed."""
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(labels == c) for c in np.unique(labels)]
    for _ in range(n_boot):
        yield np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])


def percentile_interval(values) -> list[float]:
    return [float(np.nanpercentile(values, 2.5)), float(np.nanpercentile(values, 97.5))]


def bootstrap(labels, statistic, n_boot: int = N_BOOTSTRAP, seed: int = BOOTSTRAP_SEED):
    """95% interval for statistic(index_array), which may return a number or a dict of numbers."""
    samples = [statistic(i) for i in stratified_resamples(labels, n_boot, seed)]
    if isinstance(samples[0], dict):
        return {key: percentile_interval([s[key] for s in samples]) for key in samples[0]}
    return percentile_interval(samples)


def discrimination_report(labels, scores, threshold) -> dict:
    """AUC and the operating point at a fixed threshold, each with a 95% bootstrap interval."""
    labels, scores = np.asarray(labels), np.asarray(scores)

    def statistic(i):
        point = operating_point(labels[i], scores[i], threshold)
        keys = ("sensitivity", "specificity", "ppv", "npv", "accuracy")
        return {"auc": auc(labels[i], scores[i]), **{k: point[k] for k in keys}}

    return {"n": int(len(labels)), "n_pneumonia": int(labels.sum()),
            "auc": auc(labels, scores), **operating_point(labels, scores, threshold),
            "ci95": bootstrap(labels, statistic)}


def calibration_report(labels, scores, temperature: float = 1.0) -> dict:
    labels = np.asarray(labels)
    scaled = np.asarray(scores) / temperature
    probs = sigmoid(scaled)

    def statistic(i):
        return {"ece": ece(labels[i], probs[i]), "brier": brier(labels[i], probs[i]),
                "nll": nll(labels[i], scaled[i])}

    return {"ece": ece(labels, probs), "brier": brier(labels, probs), "nll": nll(labels, scaled),
            "mean_predicted": float(probs.mean()), "observed_rate": float(labels.mean()),
            "ci95": bootstrap(labels, statistic, n_boot=1000)}
