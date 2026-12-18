import json

from revolutionary_mlops.metrics import compute_metrics
from scripts.build_report import build_report
from scripts.train_validate import passes_validation


def test_minimum_score():
    assert passes_validation(0.80, 0.80, 0.80)
    assert not passes_validation(0.79, 1.0, 1.0)
    assert not passes_validation(1.0, 0.79, 1.0)
    assert not passes_validation(1.0, 1.0, 0.79)


def test_report_history(tmp_path):
    first = {
        "run_id": "1",
        "timestamp": "2026-01-01 10:00:00",
        "model_id": "MODEL_0.9",
        "metrics": compute_metrics([True], [True]),
    }
    second = dict(first, run_id="2", model_id="MODEL_1.0")
    build_report(second, [first], tmp_path)
    html = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert "MODEL_0.9" in html
    assert "MODEL_1.0" in html
    assert "Accuracy: 100.0%" in html

    build_report(second, [first, second], tmp_path)
    assert json.loads((tmp_path / "runs.json").read_bytes()) == [first, second]
