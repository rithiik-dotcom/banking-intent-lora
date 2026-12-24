"""Metrics shared by every model, so all results are comparable."""

from typing import Dict, Sequence

from sklearn.metrics import accuracy_score, f1_score


def score(labels: Sequence[int], predictions: Sequence[int]) -> Dict[str, float]:
    """Accuracy, plus macro F1, which weights all intents equally."""
    return {
        "accuracy": round(float(accuracy_score(labels, predictions)), 4),
        "macro_f1": round(float(f1_score(labels, predictions, average="macro", zero_division=0)), 4),
    }
