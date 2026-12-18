import json
import os
from datetime import UTC, datetime
from html import escape
from pathlib import Path

from revolutionary_mlops.metrics import Metrics
from revolutionary_mlops.pipelines.train_pipeline import run_training_pipeline
from revolutionary_mlops.pipelines.validate_pipeline import run_validation_pipeline

MIN_SCORE = 0.80


def passes_validation(metrics: Metrics) -> bool:
    return (
        metrics["accuracy"] >= MIN_SCORE
        and metrics["precision"] >= MIN_SCORE
        and metrics["recall"] >= MIN_SCORE
    )


def build_report(model_id: str, metrics: Metrics) -> None:
    history = json.loads(Path("history/runs.json").read_text(encoding="utf-8"))
    run_id = os.getenv("GITHUB_RUN_ID")
    if run_id:
        history = [run for run in history if run["run_id"] != run_id]

    rows = []
    for run in reversed(history):
        scores = run["metrics"]
        rows.append(
            f"<tr><td>{escape(run['timestamp'])}</td><td>{escape(run['model_id'])}</td>"
            f"<td>{scores['accuracy']:.1%}</td><td>{scores['precision']:.1%}</td>"
            f"<td>{scores['recall']:.1%}</td></tr>"
        )

    timestamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S")
    template = Path("template.html").read_text(encoding="utf-8")
    html = template.format(
        model_id=escape(model_id),
        timestamp=timestamp,
        rows="\n".join(rows),
        **metrics,
    )
    site = Path("site")
    site.mkdir(exist_ok=True)
    (site / "index.html").write_text(html, encoding="utf-8")

    history.append(
        {
            "run_id": run_id,
            "timestamp": timestamp,
            "model_id": model_id,
            "metrics": metrics,
        }
    )
    (site / "runs.json").write_text(
        json.dumps(history, indent=2) + "\n", encoding="utf-8"
    )


def main() -> int:
    model_id = run_training_pipeline()
    metrics = run_validation_pipeline(model_id)
    if not passes_validation(metrics):
        print(f"Model rejected. Each validation score must reach {MIN_SCORE:.0%}.")
        return 1

    build_report(model_id, metrics)
    print("Model accepted. Report saved to site/index.html")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
