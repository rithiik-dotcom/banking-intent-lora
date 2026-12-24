"""Summarise all runs and analyse validation errors of the final setups.

    python -m intent.compare

The test set is not used here.
"""

import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from peft import PeftModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from intent.baselines import tfidf_model
from intent.data import load_splits
from intent.metrics import score
from intent.train import MODEL_NAME, pick_device, predict

ROOT = Path(__file__).resolve().parent.parent


def load_runs(results_dir: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(results_dir.glob("*_seed*.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        rows.append({
            "run": path.stem, "setup": path.stem.rsplit("_seed", 1)[0], "seed": run["seed"],
            **run["scores"], "trainable": run["trainable_parameters"], "seconds": run["training_seconds"],
        })
    return pd.DataFrame(rows)


def summarise(runs: pd.DataFrame) -> pd.DataFrame:
    """Mean and spread per setup. The spread is blank for a single seed."""
    return runs.groupby("setup").agg(
        seeds=("seed", "count"), accuracy=("accuracy", "mean"), accuracy_std=("accuracy", "std"),
        macro_f1=("macro_f1", "mean"), trainable=("trainable", "first"), seconds=("seconds", "mean"),
    ).round(4)


def top_confusions(labels: List[int], predictions: List[List[int]], names: List[str], count: int = 10) -> List[Dict[str, Any]]:
    """Most common (true, predicted) mistakes, averaged over seeds."""
    pairs = Counter(
        (truth, guess) for run in predictions for truth, guess in zip(labels, run) if truth != guess
    )
    return [
        {"true": names[truth], "predicted": names[guess], "errors_per_seed": round(n / len(predictions), 1)}
        for (truth, guess), n in pairs.most_common(count)
    ]


def load_model(run: str, num_labels: int):
    path = ROOT / "checkpoints" / run
    if run.startswith("lora"):
        base = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=num_labels)
        return PeftModel.from_pretrained(base, path)
    return AutoModelForSequenceClassification.from_pretrained(path)


def main() -> None:
    data = load_splits()
    validation, names = data.validation, data.label_names
    labels = validation["label"].tolist()
    runs = load_runs(ROOT / "results")
    summary = summarise(runs)
    print(summary.to_string())

    tokenizer, device = AutoTokenizer.from_pretrained(MODEL_NAME), pick_device()
    baseline = tfidf_model().fit(data.train["text"], data.train["label"]).predict(validation["text"]).tolist()
    predictions = {"tfidf": [baseline]}
    for setup in summary.index[summary["seeds"] > 1]:
        predictions[setup] = []
        for _, row in runs[runs["setup"] == setup].iterrows():
            guesses = predict(load_model(row["run"], len(names)).to(device), validation, tokenizer, device)
            if abs(score(labels, guesses)["accuracy"] - row["accuracy"]) > 0.002:
                raise ValueError(f"Checkpoint {row['run']} does not reproduce its saved accuracy.")
            predictions[setup].append(guesses)

    everyone = [guesses for runs_ in predictions.values() for guesses in runs_]
    always_wrong = [i for i, truth in enumerate(labels) if all(g[i] != truth for g in everyone)]
    report = {
        "split": "validation",
        "summary": json.loads(summary.reset_index().to_json(orient="records")),
        "top_confusions": {name: top_confusions(labels, p, names) for name, p in predictions.items()},
        "wrong_in_every_model": [
            {"text": validation["text"][i], "true": names[labels[i]],
             "predicted": Counter(names[g[i]] for g in everyone).most_common(1)[0][0]}
            for i in always_wrong
        ],
    }
    path = ROOT / "results" / "comparison_validation.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report["top_confusions"], indent=1))
    print(f"{len(always_wrong)} questions are wrong in every model\nSaved to {path}")


if __name__ == "__main__":
    main()
