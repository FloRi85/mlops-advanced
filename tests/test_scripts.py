import json
from pathlib import Path

import pytest

from revolutionary_mlops.metrics import compute_metrics
from scripts import train_validate


def test_minimum_score():
    actual = [True] * 5 + [False] * 5
    predicted = [True] * 4 + [False, True] + [False] * 4
    scores = compute_metrics(actual, predicted)
    assert scores["accuracy"] == scores["precision"] == scores["recall"] == 0.8
    assert train_validate.passes_validation(scores)

    for metric in ("accuracy", "precision", "recall"):
        lower = scores.copy()
        lower[metric] = 0.79
        assert not train_validate.passes_validation(lower)


def test_report_and_rejection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    template = Path("template.html").read_text(encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    Path("template.html").write_text(template, encoding="utf-8")
    Path("history").mkdir()
    history = Path("history/runs.json")
    history.write_text("[]", encoding="utf-8")
    page = Path("site/index.html")
    runs = Path("site/runs.json")

    Path("data").mkdir()
    Path("data/validate.csv").write_text("TRUE,0.5\n", encoding="utf-8")
    monkeypatch.setattr(train_validate, "run_training_pipeline", lambda: "MODEL_1.0")
    for run_id in ("1", "2", "2"):
        monkeypatch.setenv("GITHUB_RUN_ID", run_id)
        assert train_validate.main() == 0
        history.write_bytes(runs.read_bytes())

    html = page.read_text(encoding="utf-8")
    assert html.count("MODEL_1.0") == 2
    assert "Accuracy: 100.0%" in html
    assert len(json.loads(runs.read_bytes())) == 2

    monkeypatch.setattr(train_validate, "run_training_pipeline", lambda: "MODEL_0.0")
    assert train_validate.main() == 1
    assert page.read_text(encoding="utf-8") == html
    assert runs.read_bytes() == history.read_bytes()
