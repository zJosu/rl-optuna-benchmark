import json
from types import SimpleNamespace

import pytest

from scripts import analyze_multiseed, run_multiseed

TUNING = {"best_value_pipes": 1.0, "best_params": {"gamma": 0.95},
          "history": [{"trial": 0, "value": 1.0, "state": "COMPLETE"},
                      {"trial": 1, "value": 0.0, "state": "PRUNED"}]}


class _InlinePool:
    """Runs a fake training job in this process instead of spawning workers."""

    def __init__(self, workers):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def imap_unordered(self, _job, jobs):
        for name, _params, seed, _steps, _episodes in jobs:
            score = float(seed + (name == "tuned"))
            yield {"config": name, "seed": seed, "mean_score": score, "mean_shaped_return": score,
                   "mean_steps": score, "frac_truncated": 0.0, "episode_scores": [int(score)], "seconds": 0.0}


@pytest.fixture
def tune_calls(monkeypatch):
    calls = []
    monkeypatch.setattr(run_multiseed, "tune", lambda *args: calls.append(args) or TUNING)
    monkeypatch.setattr(run_multiseed.mp, "get_context", lambda _: SimpleNamespace(Pool=_InlinePool))
    return calls


def _snapshot(*dirs):
    return {p: p.read_bytes() for d in dirs for p in d.iterdir() if p.is_file()}


def test_out_starts_from_scratch_then_resumes(tmp_path, tune_calls, capsys):
    published = _snapshot(run_multiseed.OUT)
    out = tmp_path / "new" / "rerun"
    args = ["--seeds", "2", "--out", str(out)]

    run_multiseed.main(args)
    assert len(tune_calls) == 1
    assert "4 runs to do" in capsys.readouterr().out
    assert len((out / "runs.jsonl").read_text().splitlines()) == 4
    assert json.loads((out / "config.json").read_text())["tuned"]["gamma"] == 0.95

    run_multiseed.main(args)
    assert len(tune_calls) == 1
    assert "0 runs to do" in capsys.readouterr().out
    assert _snapshot(run_multiseed.OUT) == published


def test_analysis_of_another_directory_leaves_published_files_alone(tmp_path, tune_calls):
    published = _snapshot(analyze_multiseed.OUT, analyze_multiseed.DOCS)
    run_multiseed.main(["--seeds", "3", "--out", str(tmp_path)])
    analyze_multiseed.main(["--out", str(tmp_path)])
    assert json.loads((tmp_path / "summary.json").read_text())["mean_score"]["diff_mean"] == 1.0
    assert (tmp_path / "multiseed_comparison.png").exists()
    assert (tmp_path / "optuna_history_multiseed.png").exists()
    assert _snapshot(analyze_multiseed.OUT, analyze_multiseed.DOCS) == published


def test_longtrain_writes_results_file(tmp_path, monkeypatch):
    from scripts import run_longtrain

    monkeypatch.setattr(run_longtrain.mp, "get_context", lambda _: SimpleNamespace(Pool=_InlinePool))
    _InlinePool.map = lambda self, fn, jobs: [
        {"seed": s, "train_steps": st, "mean_score": float(s), "median_score": float(s), "max_score": s,
         "episode_scores": [s]} for s, st, _ in jobs]
    out = tmp_path / "long.json"
    run_longtrain.main(["--seeds", "2", "--out", str(out)])
    data = json.loads(out.read_text())
    assert [r["seed"] for r in data["runs"]] == [0, 1]
