"""Fine-tune BERT on Banking77 with full fine-tuning or LoRA.

    python -m intent.train --method full
    python -m intent.train --method lora

Scores are on the validation set. The test set is not used here.
"""

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from intent.data import load_splits
from intent.metrics import score

ROOT = Path(__file__).resolve().parent.parent
MODEL_NAME = "bert-base-uncased"
MAX_TOKENS = 64
BATCH_SIZE = 32
WARMUP_FRACTION = 0.1
# LoRA starts from near-zero adapters, so it needs a much higher learning rate.
LEARNING_RATES = {"full": 5e-5, "lora": 1e-3}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def synchronize(device: torch.device) -> None:
    """Wait for queued GPU work, so timings are correct."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def add_lora(model: torch.nn.Module, rank: int) -> torch.nn.Module:
    """Freeze BERT and train only LoRA adapters and the classification head."""
    return get_peft_model(model, LoraConfig(
        task_type=TaskType.SEQ_CLS, r=rank, lora_alpha=2 * rank, lora_dropout=0.1,
        target_modules=["query", "value"],
    ))


def count_parameters(model: torch.nn.Module) -> Tuple[int, int]:
    """Return (trainable, total) parameter counts."""
    sizes = [(p.numel(), p.requires_grad) for p in model.parameters()]
    return sum(n for n, trainable in sizes if trainable), sum(n for n, _ in sizes)


def length_grouped_order(texts: pd.Series, rng: np.random.Generator) -> np.ndarray:
    """Shuffle rows, but batch questions of similar length to waste less padding.

    Rows are shuffled, sorted by length within groups of 50 batches, and the
    batches are then shuffled. Every row is still used once per epoch.
    """
    lengths = texts.str.split().str.len().to_numpy()
    order = rng.permutation(len(texts))
    group = BATCH_SIZE * 50
    order = np.concatenate([
        rows[np.argsort(lengths[rows], kind="stable")]
        for rows in (order[i:i + group] for i in range(0, len(order), group))
    ])
    full = len(order) // BATCH_SIZE * BATCH_SIZE
    shuffled = rng.permutation(order[:full].reshape(-1, BATCH_SIZE)).ravel()
    return np.concatenate([shuffled, order[full:]])  # any short batch goes last


def batches(frame: pd.DataFrame, tokenizer: Any, device: torch.device, order: np.ndarray) -> Iterator[Dict[str, Any]]:
    texts, labels = frame["text"].tolist(), frame["label"].to_numpy()
    for start in range(0, len(order), BATCH_SIZE):
        rows = order[start:start + BATCH_SIZE]
        batch = tokenizer(
            [texts[i] for i in rows], padding=True, pad_to_multiple_of=16,
            truncation=True, max_length=MAX_TOKENS, return_tensors="pt",
        )
        batch["labels"] = torch.tensor(labels[rows])
        yield {name: tensor.to(device) for name, tensor in batch.items()}


def predict(model: torch.nn.Module, frame: pd.DataFrame, tokenizer: Any, device: torch.device) -> List[int]:
    model.eval()
    predictions: List[int] = []
    with torch.no_grad():
        for batch in batches(frame, tokenizer, device, np.arange(len(frame))):
            batch.pop("labels")
            predictions += model(**batch).logits.argmax(dim=-1).tolist()
    return predictions


def train(
    model: torch.nn.Module, tokenizer: Any, train_data: pd.DataFrame, validation: pd.DataFrame,
    learning_rate: float, epochs: int, seed: int, device: torch.device, max_steps: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], float]:
    """Train the model. Return per-epoch history and training seconds, excluding evaluation."""
    steps_per_epoch = -(-len(train_data) // BATCH_SIZE)
    total_steps = min(steps_per_epoch * epochs, max_steps or float("inf"))
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * WARMUP_FRACTION), total_steps)
    shuffler = np.random.default_rng(seed)

    history: List[Dict[str, Any]] = []
    seconds, step = 0.0, 0
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        started = time.perf_counter()
        for batch in batches(train_data, tokenizer, device, length_grouped_order(train_data["text"], shuffler)):
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            losses.append(loss.detach())
            step += 1
            if step == total_steps:
                break
        synchronize(device)
        seconds += time.perf_counter() - started

        epoch_loss = torch.stack(losses).mean().item()
        scores = score(validation["label"], predict(model, validation, tokenizer, device))
        history.append({"epoch": epoch, "train_loss": round(epoch_loss, 4), **scores})
        print(f"epoch {epoch}: {history[-1]} ({seconds:.0f}s training, {step / seconds:.1f} steps/s)", flush=True)
        if step == total_steps:
            break
    return history, seconds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--method", choices=["full", "lora"], required=True)
    parser.add_argument("--rank", type=int, default=8, help="LoRA rank")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, help="stop early for a speed check; nothing is saved")
    args = parser.parse_args()

    data = load_splits()
    set_seed(args.seed)
    device = pick_device()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=len(data.label_names))
    if args.method == "lora":
        model = add_lora(model, args.rank)
    model.to(device)
    trainable, total = count_parameters(model)
    name = f"lora_r{args.rank}" if args.method == "lora" else "full"
    print(f"{name}, seed {args.seed}, {device}: {trainable:,} of {total:,} parameters trainable", flush=True)

    history, seconds = train(
        model, tokenizer, data.train, data.validation, LEARNING_RATES[args.method],
        args.epochs, args.seed, device, args.max_steps,
    )
    if args.max_steps:
        return

    run = f"{name}_e{args.epochs}_seed{args.seed}"
    model.save_pretrained(ROOT / "checkpoints" / run)
    result = {
        "method": name, "seed": args.seed, "split": "validation",
        "learning_rate": LEARNING_RATES[args.method], "epochs": args.epochs, "batch_size": BATCH_SIZE,
        "trainable_parameters": trainable, "total_parameters": total,
        "training_seconds": round(seconds, 1), "device": device.type,
        # The last epoch is reported, not the best one, to avoid picking a lucky score.
        "scores": {key: history[-1][key] for key in ("accuracy", "macro_f1")},
        "history": history,
    }
    path = ROOT / "results" / f"{run}.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Saved to {path}")


if __name__ == "__main__":
    main()
