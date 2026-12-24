from intent.metrics import score


def test_perfect_predictions():
    assert score([0, 1, 2], [0, 1, 2]) == {"accuracy": 1.0, "macro_f1": 1.0}


def test_macro_f1_exposes_ignored_classes():
    result = score([0] * 9 + [1], [0] * 10)
    assert result["accuracy"] == 0.9
    assert result["macro_f1"] < 0.5
