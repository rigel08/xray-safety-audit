"""Uncertainty scores from several predictions, and selective prediction ("refer to a human")."""
import numpy as np

from src.metrics import sigmoid


def pooled_log_odds(member_scores: np.ndarray) -> np.ndarray:
    """(M, N) log-odds from M members or MC passes -> log-odds of their average probability.

    Equivalent to log(mean(p) / (1 - mean(p))), computed with log-sum-exp so that very confident
    members do not round to probability exactly 0 or 1.
    """
    z = np.asarray(member_scores, dtype=np.float64)
    log_p = -np.logaddexp(0.0, -z)  # log p
    log_q = -np.logaddexp(0.0, z)  # log (1 - p)
    return np.logaddexp.reduce(log_p, axis=0) - np.logaddexp.reduce(log_q, axis=0)


def binary_entropy(p) -> np.ndarray:
    """Entropy in nats: 0 when certain, ln 2 = 0.693 at p = 0.5."""
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1 - 1e-12)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def decompose(member_scores: np.ndarray) -> dict:
    """Split the uncertainty of a set of predictions.

    entropy             total: entropy of the average prediction
    expected_entropy    average entropy of each member (they agree it is ambiguous)
    mutual_information  the difference: how much the members disagree with each other
    """
    probs = sigmoid(member_scores)
    entropy = binary_entropy(probs.mean(axis=0))
    expected = binary_entropy(probs).mean(axis=0)
    return {"entropy": entropy, "expected_entropy": expected,
            "mutual_information": np.maximum(entropy - expected, 0.0),
            "std": probs.std(axis=0)}


def margin_uncertainty(scores, threshold) -> np.ndarray:
    """Closeness to the decision threshold (larger = closer = less certain)."""
    return -np.abs(np.asarray(scores) - threshold)


# --- Selective prediction -------------------------------------------------------------------

def confidence_order(uncertainty, seed: int = 0) -> np.ndarray:
    """Indices from most to least confident. Ties are broken at random, never by file order."""
    tiebreak = np.random.default_rng(seed).random(len(uncertainty))
    return np.lexsort((tiebreak, np.asarray(uncertainty)))


def selective_curve(labels, flagged, uncertainty, seed: int = 0) -> dict:
    """Keep the k most confident cases for the model and refer the other N - k, for every k.

    accuracy, sensitivity, specificity   measured on the cases the model kept
    system_sensitivity                   share of ALL pneumonia cases caught, if the
                                         radiologist catches every referred one (best case)
    """
    order = confidence_order(uncertainty, seed)
    y = np.asarray(labels).astype(bool)[order]
    hit = np.asarray(flagged).astype(bool)[order]
    kept = np.arange(1, len(y) + 1)
    positives, negatives = np.cumsum(y), np.cumsum(~y)
    tp, tn = np.cumsum(y & hit), np.cumsum(~y & ~hit)
    with np.errstate(invalid="ignore", divide="ignore"):
        return {"kept": kept, "referred": len(y) - kept, "coverage": kept / len(y),
                "accuracy": (tp + tn) / kept,
                "sensitivity": tp / positives, "specificity": tn / negatives,
                "positives_kept": positives,
                "system_sensitivity": (tp + (positives[-1] - positives)) / positives[-1]}


def referrals_needed(curve: dict, target: float, min_positives: int = 20) -> dict:
    """How many cases must be referred to reach a sensitivity target.

    kept_only: the largest set of model-decided cases whose own sensitivity meets the target.
               Sets with fewer than `min_positives` pneumonia cases are ignored: "100% of the
               2 cases it kept" is not evidence of anything.
    system:    the fewest referrals for which model plus radiologist together meet the target.
    These are read off a curve that uses the true labels, so they describe the model; they are
    not a rule that could be set in advance.
    """
    n = len(curve["kept"])
    meets = (curve["sensitivity"] >= target) & (curve["positives_kept"] >= min_positives)
    kept_only = None
    if meets.any():
        i = np.flatnonzero(meets)[-1]
        kept_only = {"referred": int(curve["referred"][i]),
                     "referred_fraction": float(curve["referred"][i] / n),
                     "positives_kept": int(curve["positives_kept"][i]),
                     "sensitivity_on_kept": float(curve["sensitivity"][i])}
    # Referring 0 .. n cases; index n - 1 of the curve is "refer nothing".
    reached = np.flatnonzero(curve["system_sensitivity"] >= target - 1e-12)
    if len(reached):
        j = reached[-1]
        system = {"referred": int(curve["referred"][j])}
    else:
        system = {"referred": n}  # only referring everything gets there
    system["referred_fraction"] = system["referred"] / n
    return {"kept_only": kept_only, "system": system}
