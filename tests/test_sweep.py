import json

from intent import sweep


def test_choose_rank():
    assert sweep.choose_rank({8: 0.90, 32: 0.91}) == 32
    assert sweep.choose_rank({8: 0.91, 32: 0.90}) == 8
    assert sweep.choose_rank({8: 0.90, 32: 0.90}) == 8


def test_finished_runs_are_skipped(tmp_path, monkeypatch):
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "lora_r8_e15_seed0.json").write_text(json.dumps({"scores": {"accuracy": 0.9}}))
    monkeypatch.setattr(sweep, "ROOT", tmp_path)
    monkeypatch.setattr(sweep.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(AssertionError("retrained")))
    assert sweep.run("lora", 15, 0, 8) == 0.9
