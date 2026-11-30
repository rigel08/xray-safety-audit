"""Run every trained model over every evaluation set once and cache the outputs.

    python -m src.predict

All later analysis reads results/predictions/predictions.npz, so metrics and figures can be
recomputed in seconds without touching a network, and every table comes from the same outputs.

Arrays saved, for each set S in internal_val, internal_test, external_test:
    S/labels            (N,)
    S/member_logits     (5, N, 2)    each ensemble member, dropout off
    S/mc_logits         (30, N, 2)   baseline model, dropout on
    S/mahalanobis       (N,)         distance from internal TRAINING features (baseline model)
    S/intensity         (N,)         the same distance using brightness statistics only
"""
import numpy as np

from src import config
from src.data import load_external, load_internal
from src.engine import predict, predict_mc_dropout
from src.metrics import log_odds
from src.model import get_device, load_model
from src.ood import Mahalanobis, intensity_statistics
from src.train import checkpoint_path
from src.uncertainty import pooled_log_odds

EVAL_SETS = ("internal_val", "internal_test", "external_test")
PREDICTIONS = config.PREDICTION_DIR / "predictions.npz"
SHIFT_STATS = config.CHECKPOINT_DIR / "shift_stats.npz"


def load_eval_sets() -> dict:
    return {"internal_val": load_internal("val"), "internal_test": load_internal("test"),
            "external_test": load_external("test")}


def load_predictions() -> dict:
    """{set name: {array name: array}}"""
    out = {name: {} for name in EVAL_SETS}
    with np.load(PREDICTIONS) as npz:
        for key in npz.files:
            name, array = key.split("/")
            out[name][array] = npz[key]
    return out


def system_log_odds(preds: dict) -> dict:
    """The three predictors compared in this project: {system: {set name: log-odds (N,)}}."""
    return {
        "baseline": {s: log_odds(preds[s]["member_logits"][config.BASELINE_SEED])
                     for s in EVAL_SETS},
        "ensemble": {s: pooled_log_odds(log_odds(preds[s]["member_logits"])) for s in EVAL_SETS},
        "mc_dropout": {s: pooled_log_odds(log_odds(preds[s]["mc_logits"])) for s in EVAL_SETS},
    }


def main():
    device = get_device()
    sets = load_eval_sets()
    arrays = {f"{name}/labels": data.labels for name, data in sets.items()}

    member_logits = {name: [] for name in EVAL_SETS}
    baseline_features = {}
    for seed in config.ENSEMBLE_SEEDS:
        model = load_model(checkpoint_path(seed), device)
        for name, data in sets.items():
            logits, features = predict(model, data.images, device)
            member_logits[name].append(logits)
            if seed == config.BASELINE_SEED:
                baseline_features[name] = features
        print(f"member {seed}: done", flush=True)
    for name in EVAL_SETS:
        arrays[f"{name}/member_logits"] = np.stack(member_logits[name])

    baseline = load_model(checkpoint_path(config.BASELINE_SEED), device)
    for name, data in sets.items():
        arrays[f"{name}/mc_logits"] = predict_mc_dropout(
            baseline, data.images, device, config.MC_DROPOUT_PASSES, config.MC_DROPOUT_SEED)
        print(f"MC dropout on {name}: done", flush=True)

    # Shift detectors are fitted on internal training data only.
    train = load_internal("train")
    _, train_features = predict(baseline, train.images, device)
    feature_detector = Mahalanobis().fit(train_features, train.labels)
    intensity_detector = Mahalanobis().fit(intensity_statistics(train.images), train.labels)
    for name, data in sets.items():
        arrays[f"{name}/mahalanobis"] = feature_detector.score(baseline_features[name])
        arrays[f"{name}/intensity"] = intensity_detector.score(intensity_statistics(data.images))

    config.PREDICTION_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(PREDICTIONS, **arrays)
    np.savez(SHIFT_STATS, means=feature_detector.means, precision=feature_detector.precision)
    print(f"Saved {PREDICTIONS.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
