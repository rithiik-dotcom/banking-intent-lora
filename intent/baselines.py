"""Simple baselines that a fine-tuned model has to beat.

The shuffled-label control trains on randomly reordered labels. If it scores
close to the real baseline, the labels carry no signal and the data is broken.

Only validation scores are reported here. The test set is kept for the final
comparison.
"""

import json
from pathlib import Path

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from intent.data import SPLIT_SEED, load_splits
from intent.metrics import score

RESULTS_PATH = Path(__file__).resolve().parent.parent / "results" / "baselines_validation.json"


def tfidf_model():
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
        LogisticRegression(alpha=0.1, max_iter=1000),
    )


def main() -> None:
    data = load_splits()
    train, validation = data.train, data.validation
    shuffled = np.random.default_rng(SPLIT_SEED).permutation(train["label"])

    models = {
        "most_frequent": (DummyClassifier(strategy="most_frequent"), train["label"]),
        "tfidf_shuffled_labels": (tfidf_model(), shuffled),
        "tfidf_logistic_regression": (tfidf_model(), train["label"]),
    }
    results = {
        "split": "validation",
        "rows": {"train": len(train), "validation": len(validation), "test": len(data.test)},
        "removed_from_train": data.removed,
        "scores": {},
    }
    for name, (model, labels) in models.items():
        model.fit(train["text"], labels)
        results["scores"][name] = score(validation["label"], model.predict(validation["text"]))
        print(f"{name:<28}{results['scores'][name]}", flush=True)

    RESULTS_PATH.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
