"""Run the Day 3 experiments one after another.

1. Train LoRA for 15 epochs at rank 8 and rank 32, with seed 0.
2. Keep the rank with the better validation accuracy and add seeds 1 and 2.
3. Add seeds 1 and 2 for full fine-tuning.

Finished runs are skipped, so an interrupted sweep can be started again.
Runs are sequential because sharing one GPU would distort the training times.
"""

import json
import subprocess
import sys
from pathlib import Path
from typing import Dict

ROOT = Path(__file__).resolve().parent.parent
LORA_EPOCHS = 15
FULL_EPOCHS = 5
RANKS = (8, 32)
EXTRA_SEEDS = (1, 2)


def run(method: str, epochs: int, seed: int, rank: int = 8) -> float:
    """Train one model unless its result exists, and return its validation accuracy."""
    name = f"lora_r{rank}" if method == "lora" else "full"
    path = ROOT / "results" / f"{name}_e{epochs}_seed{seed}.json"
    if not path.exists():
        subprocess.run(
            [sys.executable, "-m", "intent.train", "--method", method, "--rank", str(rank),
             "--epochs", str(epochs), "--seed", str(seed)],
            cwd=ROOT, check=True,
        )
    accuracy = json.loads(path.read_text(encoding="utf-8"))["scores"]["accuracy"]
    print(f"DONE {path.stem}: {accuracy:.4f}", flush=True)
    return accuracy


def choose_rank(accuracies: Dict[int, float]) -> int:
    """Pick the most accurate rank, or the smaller one if they tie."""
    return min(accuracies, key=lambda rank: (-accuracies[rank], rank))


def main() -> None:
    best = choose_rank({rank: run("lora", LORA_EPOCHS, 0, rank) for rank in RANKS})
    print(f"CHOSEN rank {best}", flush=True)
    for seed in EXTRA_SEEDS:
        run("lora", LORA_EPOCHS, seed, best)
    for seed in EXTRA_SEEDS:
        run("full", FULL_EPOCHS, seed)


if __name__ == "__main__":
    main()
