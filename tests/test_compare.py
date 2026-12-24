import json

import pandas as pd

from intent.compare import load_runs, summarise, top_confusions


def test_runs_are_grouped_by_setup(tmp_path):
    for seed, accuracy in enumerate((0.90, 0.92)):
        (tmp_path / f"lora_r8_e15_seed{seed}.json").write_text(json.dumps({
            "seed": seed, "scores": {"accuracy": accuracy, "macro_f1": accuracy},
            "trainable_parameters": 10, "training_seconds": 5.0,
        }))
    (tmp_path / "baselines_validation.json").write_text("{}")
    summary = summarise(load_runs(tmp_path))
    assert list(summary.index) == ["lora_r8_e15"]
    assert summary.loc["lora_r8_e15", ["seeds", "accuracy"]].tolist() == [2, 0.91]


def test_single_seed_has_no_spread():
    runs = pd.DataFrame([{"setup": "a", "seed": 0, "accuracy": 0.9, "macro_f1": 0.9, "trainable": 1, "seconds": 1.0}])
    assert pd.isna(summarise(runs).loc["a", "accuracy_std"])


def test_top_confusions_averages_over_seeds():
    result = top_confusions([0, 1, 1], [[1, 1, 1], [1, 0, 1]], ["a", "b"])
    assert result[0] == {"true": "a", "predicted": "b", "errors_per_seed": 1.0}
    assert result[1]["errors_per_seed"] == 0.5
