import pandas as pd
import pytest

from intent import data
from intent.data import clean_and_split, normalize


def make_inputs():
    rows = [(f"question {label} number {i}", label) for label in (0, 1) for i in range(20)]
    rows += [
        ("Question 0, number 1!", 0),  # duplicate after normalizing
        ("same words", 0), ("Same words?", 1),  # conflicting labels
        ("Where is my card?", 1),  # also in the test set
    ]
    train = pd.DataFrame(rows, columns=["text", "label"])
    test = pd.DataFrame({"text": ["where is my card", "new question"], "label": [1, 0]})
    return train, test


def test_cleaning_removes_only_bad_training_rows():
    train, test = make_inputs()
    splits = clean_and_split(train, test, ["a", "b"])
    assert splits.removed == {"also_in_test": 1, "conflicting_labels": 2, "duplicates": 1}
    assert len(splits.train) + len(splits.validation) == 40
    pd.testing.assert_frame_equal(splits.test, test)


def test_no_question_appears_in_two_splits():
    splits = clean_and_split(*make_inputs(), ["a", "b"])
    train, validation, test = (set(normalize(s["text"])) for s in splits[:3])
    assert not (train & validation or train & test or validation & test)


def test_split_is_reproducible_and_stratified():
    first, second = (clean_and_split(*make_inputs(), ["a", "b"]) for _ in range(2))
    pd.testing.assert_frame_equal(first.validation, second.validation)
    assert first.validation["label"].value_counts().to_dict() == {0: 2, 1: 2}


def test_corrupted_download_is_rejected(tmp_path):
    (tmp_path / "train.parquet").write_bytes(b"not the dataset")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        data.download(tmp_path)
