"""Metrics and gateway-aware inference for all three approaches."""

import numpy as np
from sklearn.metrics import confusion_matrix

from app.model import scores

THRESHOLD = 0.5
APPROACHES = {"local": "Local only", "fedavg": "Flower FedAvg", "central": "Centralized"}


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def summary(tn, fp, fn, tp):
    tn, fp, fn, tp = map(int, (tn, fp, fn, tp))
    attack_f1 = ratio(2 * tp, 2 * tp + fp + fn)
    benign_f1 = ratio(2 * tn, 2 * tn + fp + fn)
    return {
        "samples": tn + fp + fn + tp, "benign": tn + fp, "attack": tp + fn,
        "attack_precision": ratio(tp, tp + fp), "attack_recall": ratio(tp, tp + fn),
        "macro_f1": (attack_f1 + benign_f1) / 2 if None not in (attack_f1, benign_f1) else None,
        "false_positive_rate": ratio(fp, fp + tn),
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def classification(y, probabilities):
    y, probabilities = np.asarray(y), np.asarray(probabilities)
    if y.ndim != 1 or probabilities.shape != y.shape or not np.isin(y, [0, 1]).all():
        raise ValueError("Classification requires a score for each binary label.")
    if not ((probabilities >= 0) & (probabilities <= 1)).all():
        raise ValueError("Classification scores must be finite and between 0 and 1.")
    return summary(*confusion_matrix(y, probabilities >= THRESHOLD, labels=[0, 1]).ravel())


def predict(approach, models, x, assigned):
    if approach not in APPROACHES:
        raise ValueError("Unknown approach.")
    if approach != "local":
        return scores(models[approach], x)
    result = np.empty(len(x), dtype=np.float32)
    for index in np.unique(assigned):
        mask = assigned == index
        result[mask] = scores(models[f"local_{index}"], x[mask])
    return result
