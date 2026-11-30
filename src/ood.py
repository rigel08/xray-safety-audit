"""Out-of-distribution scores: "does this image look like what the model was trained on?"

Every score is oriented so that HIGHER means MORE unfamiliar. None uses any external image.
"""
import numpy as np
from scipy.special import logsumexp
from sklearn.covariance import LedoitWolf

from src.metrics import log_odds, sigmoid


def max_softmax_score(logits: np.ndarray) -> np.ndarray:
    """1 - probability of the predicted class (Hendrycks & Gimpel, 2017)."""
    p = sigmoid(log_odds(logits))
    return np.minimum(p, 1 - p)


def energy_score(logits: np.ndarray) -> np.ndarray:
    """-log(e^l0 + e^l1) (Liu et al., 2020): low when some class has a large logit."""
    return -logsumexp(np.asarray(logits, dtype=np.float64), axis=-1)


class Mahalanobis:
    """Distance from the training data in feature space (Lee et al., 2018).

    Fit one mean per class and one shared covariance; score an image by its squared distance to
    the nearest class mean. The covariance uses Ledoit-Wolf shrinkage because 512 dimensions
    estimated from a few thousand images give an unstable, hard-to-invert matrix.
    """

    def fit(self, features: np.ndarray, labels: np.ndarray):
        features = np.asarray(features, dtype=np.float64)
        classes = np.unique(labels)
        self.means = np.stack([features[labels == c].mean(axis=0) for c in classes])
        centred = features - self.means[np.searchsorted(classes, labels)]
        self.precision = LedoitWolf(assume_centered=True).fit(centred).precision_
        return self

    def score(self, features: np.ndarray) -> np.ndarray:
        features = np.asarray(features, dtype=np.float64)
        distances = [np.einsum("ij,jk,ik->i", features - mean, self.precision, features - mean)
                     for mean in self.means]
        return np.min(distances, axis=0)


def intensity_statistics(images: np.ndarray) -> np.ndarray:
    """Seven numbers per image about brightness alone, with no anatomy in them.

    The control experiment: if this can tell the hospitals apart, so can any detector that picks
    up exposure or preprocessing, and a high AUROC says little about "understanding" patients.
    """
    flat = images.reshape(len(images), -1).astype(np.float64) / 255.0
    quantiles = np.quantile(flat, [0.05, 0.25, 0.5, 0.75, 0.95], axis=1).T
    return np.column_stack([flat.mean(axis=1), flat.std(axis=1), quantiles])
