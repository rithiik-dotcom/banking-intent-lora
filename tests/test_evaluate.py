import pytest

from intent.evaluate import refuse_if_done, summarise_seeds


def test_seed_summary_has_mean_and_sample_spread():
    summary = summarise_seeds([{"accuracy": a, "macro_f1": a} for a in (0.90, 0.92, 0.94)])
    assert summary["accuracy"] == 0.92 and summary["accuracy_std"] == 0.02 and summary["seeds"] == 3


def test_single_run_has_no_spread():
    assert summarise_seeds([{"accuracy": 0.9, "macro_f1": 0.9}])["accuracy_std"] is None


def test_test_set_is_scored_only_once(tmp_path):
    refuse_if_done(tmp_path / "test.json")
    (tmp_path / "test.json").write_text("{}")
    with pytest.raises(SystemExit):
        refuse_if_done(tmp_path / "test.json")
