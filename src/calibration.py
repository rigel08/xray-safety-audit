"""Post-hoc recalibration: change the probabilities without retraining the network."""
import numpy as np
from scipy.optimize import minimize, minimize_scalar

from src.metrics import nll


def fit_temperature(labels, scores) -> float:
    """One number T > 0 minimising the log loss of sigmoid(z / T).

    T > 1 softens over-confident probabilities, T < 1 sharpens under-confident ones. Dividing by
    a positive number never changes the order of the scores, so AUC is untouched.
    Searched over log T so that T stays positive.
    """
    result = minimize_scalar(lambda log_t: nll(labels, np.asarray(scores) / np.exp(log_t)),
                             bounds=(np.log(0.05), np.log(100.0)), method="bounded")
    return float(np.exp(result.x))


def fit_platt(labels, scores) -> tuple[float, float]:
    """Slope a and intercept b minimising the log loss of sigmoid(a * z + b).

    The intercept is what temperature scaling lacks: it can move every probability up or down,
    which is what a change in how common the disease is calls for.
    """
    scores = np.asarray(scores, dtype=float)
    result = minimize(lambda w: nll(labels, np.exp(w[0]) * scores + w[1]), x0=np.zeros(2),
                      method="BFGS")
    return float(np.exp(result.x[0])), float(result.x[1])  # slope kept positive
