"""Download, clean and split the Banking77 dataset.

The official test set is left unchanged so results stay comparable with other
work. Cleaning only removes rows from the training data.
"""

import hashlib
import json
import urllib.request
from pathlib import Path
from typing import Dict, List, NamedTuple

import pandas as pd
import pyarrow.parquet as pq
from sklearn.model_selection import train_test_split

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
REVISION = "1846984189f2bc0ac51c6fc3a600fa9e1714e0c6"
BASE_URL = f"https://huggingface.co/datasets/PolyAI/banking77/resolve/{REVISION}/data"
SHA256 = {
    "train": "8dc89b87a188509c42cce5a086e8f7c1ff4a225bdd9ae3f23e6cdfa5806e363a",
    "test": "1f40f777c33f0edfa6c530ff84fe2878db6490838c12d22d036f626948905341",
}

VALIDATION_FRACTION = 0.1
SPLIT_SEED = 42  # fixed, so every model and training seed sees the same split


class Splits(NamedTuple):
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    label_names: List[str]
    removed: Dict[str, int]


def download(raw_dir: Path = RAW_DIR) -> None:
    """Download the pinned files if needed, and verify their checksums."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    for split, expected in SHA256.items():
        path = raw_dir / f"{split}.parquet"
        if not path.exists():
            urllib.request.urlretrieve(f"{BASE_URL}/{split}-00000-of-00001.parquet", path)
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Checksum mismatch for {path}. Delete the file and try again.")


def normalize(text: pd.Series) -> pd.Series:
    """Ignore case, punctuation and spacing when comparing questions."""
    return text.str.lower().str.replace(r"\W+", " ", regex=True).str.strip()


def clean_and_split(train: pd.DataFrame, test: pd.DataFrame, label_names: List[str]) -> Splits:
    """Remove leaked, conflicting and duplicate training rows, then hold out validation data."""
    removed = {}
    key = normalize(train["text"])

    keep = ~key.isin(set(normalize(test["text"])))
    removed["also_in_test"] = int((~keep).sum())
    train, key = train[keep], key[keep]

    keep = train.groupby(key)["label"].transform("nunique") == 1
    removed["conflicting_labels"] = int((~keep).sum())
    train, key = train[keep], key[keep]

    keep = ~key.duplicated()
    removed["duplicates"] = int((~keep).sum())
    train = train[keep]

    train, validation = train_test_split(
        train, test_size=VALIDATION_FRACTION, stratify=train["label"], random_state=SPLIT_SEED
    )
    return Splits(
        train.reset_index(drop=True), validation.reset_index(drop=True),
        test.reset_index(drop=True), label_names, removed,
    )


def load_splits(raw_dir: Path = RAW_DIR) -> Splits:
    download(raw_dir)
    metadata = pq.read_schema(raw_dir / "train.parquet").metadata[b"huggingface"]
    label_names = json.loads(metadata)["info"]["features"]["label"]["names"]
    return clean_and_split(
        pd.read_parquet(raw_dir / "train.parquet"), pd.read_parquet(raw_dir / "test.parquet"), label_names
    )
