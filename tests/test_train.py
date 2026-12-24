import numpy as np
import pandas as pd
import pytest
import torch
from transformers import BertConfig, BertForSequenceClassification

from intent import train as training

CPU = torch.device("cpu")
WORDS = {"card": 1, "transfer": 2}


def tokenizer(texts, **_):
    """Tiny stand-in, so tests need no download."""
    ids = torch.tensor([[WORDS[t]] * 4 for t in texts])
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


def tiny_bert():
    torch.manual_seed(0)
    return BertForSequenceClassification(BertConfig(
        vocab_size=10, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
        intermediate_size=16, max_position_embeddings=8, num_labels=2,
    ))


def frame(copies):
    return pd.DataFrame({"text": ["card", "transfer"] * copies, "label": [0, 1] * copies})


def test_lora_trains_only_adapters_and_head():
    model = training.add_lora(tiny_bert(), rank=2)
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    assert any("lora_" in n for n in names) and any("classifier" in n for n in names)
    assert all("lora_" in n or "classifier" in n for n in names)


def test_full_fine_tuning_trains_everything():
    trainable, total = training.count_parameters(tiny_bert())
    assert trainable == total


@pytest.mark.parametrize("method", ["full", "lora"])
def test_training_learns_a_simple_task(method):
    model = tiny_bert() if method == "full" else training.add_lora(tiny_bert(), rank=2)
    frozen = {n: p.detach().clone() for n, p in model.named_parameters() if not p.requires_grad}
    history, seconds = training.train(model, tokenizer, frame(64), frame(4), 1e-2, 5, 0, CPU)
    assert history[-1]["accuracy"] == 1.0 and len(history) == 5 and seconds > 0
    assert all(torch.equal(p, frozen[n]) for n, p in model.named_parameters() if n in frozen)


def test_max_steps_stops_early():
    history, _ = training.train(tiny_bert(), tokenizer, frame(64), frame(4), 1e-3, 5, 0, CPU, max_steps=2)
    assert len(history) == 1


def test_batches_keep_texts_and_labels_together():
    data = frame(40)
    seen = list(training.batches(data, tokenizer, CPU, np.random.default_rng(0).permutation(len(data))))
    ids = torch.cat([b["input_ids"][:, 0] for b in seen])
    labels = torch.cat([b["labels"] for b in seen])
    assert len(ids) == 80 and torch.equal(ids - 1, labels)


def test_length_grouping_uses_every_row_once_and_reduces_padding():
    rng = np.random.default_rng(0)
    lengths = rng.integers(1, 40, size=1000)
    order = training.length_grouped_order(pd.Series(["word " * n for n in lengths]), rng)
    assert sorted(order) == list(range(1000))

    def padded_size(rows):
        size = training.BATCH_SIZE
        return sum(lengths[rows[i:i + size]].max() * len(rows[i:i + size]) for i in range(0, len(rows), size))

    assert padded_size(order) < 0.7 * padded_size(rng.permutation(1000))
