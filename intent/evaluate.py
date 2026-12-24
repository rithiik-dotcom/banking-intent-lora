"""Score the final models on the test set, once.

    python -m intent.evaluate

The setups below were chosen on validation data. The script refuses to run
again if test results exist, so nothing can be tuned against the test set.
"""

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from transformers import AutoTokenizer

from intent.baselines import tfidf_model
from intent.compare import ROOT, load_model, top_confusions
from intent.data import load_splits
from intent.metrics import score
from intent.train import MODEL_NAME, pick_device, predict

SEEDS = (0, 1, 2)
FINAL_SETUPS = ("full_e5", "lora_r8_e15")
RESULTS_PATH = ROOT / "results" / "test.json"
PREDICTIONS_PATH = ROOT / "results" / "test_predictions.json"


def summarise_seeds(scores: List[Dict[str, float]]) -> Dict[str, Any]:
    """Mean and sample standard deviation over seeds, plus each seed's scores."""
    summary: Dict[str, Any] = {"seeds": len(scores)}
    for metric in ("accuracy", "macro_f1"):
        values = [s[metric] for s in scores]
        summary[metric] = round(float(np.mean(values)), 4)
        summary[f"{metric}_std"] = round(float(np.std(values, ddof=1)), 4) if len(values) > 1 else None
    return {**summary, "per_seed": scores}


def refuse_if_done(path: Path) -> None:
    if path.exists():
        raise SystemExit(f"{path} exists. The test set is only scored once.")


def main() -> None:
    refuse_if_done(RESULTS_PATH)
    missing = [
        f"{setup}_seed{seed}" for setup in FINAL_SETUPS for seed in SEEDS
        if not (ROOT / "checkpoints" / f"{setup}_seed{seed}").exists()
    ]
    if missing:
        raise SystemExit(f"Missing checkpoints, so nothing was scored: {missing}")

    data = load_splits()
    test, names = data.test, data.label_names
    labels = test["label"].tolist()
    tokenizer, device = AutoTokenizer.from_pretrained(MODEL_NAME), pick_device()

    baseline = tfidf_model().fit(data.train["text"], data.train["label"])
    predictions = {"tfidf": [baseline.predict(test["text"]).tolist()]}
    for setup in FINAL_SETUPS:
        predictions[setup] = [
            predict(load_model(f"{setup}_seed{seed}", len(names)).to(device), test, tokenizer, device)
            for seed in SEEDS
        ]

    everyone = [run for runs in predictions.values() for run in runs]
    report = {
        "split": "test",
        "questions": len(test),
        "scores": {name: summarise_seeds([score(labels, run) for run in runs]) for name, runs in predictions.items()},
        "top_confusions": {name: top_confusions(labels, runs, names) for name, runs in predictions.items()},
        "wrong_in_every_model": sum(all(run[i] != truth for run in everyone) for i, truth in enumerate(labels)),
    }
    PREDICTIONS_PATH.write_text(json.dumps(predictions) + "\n", encoding="utf-8")
    RESULTS_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["scores"], indent=2))
    print(f"Saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
