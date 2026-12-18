import json
import os
from datetime import UTC, datetime
from pathlib import Path

from revolutionary_mlops.pipelines.train_pipeline import run_training_pipeline
from revolutionary_mlops.pipelines.validate_pipeline import run_validation_pipeline

MIN_SCORE = 0.80


def passes_validation(accuracy: float, precision: float, recall: float) -> bool:
    return accuracy >= MIN_SCORE and precision >= MIN_SCORE and recall >= MIN_SCORE


def main() -> int:
    result = Path("result.json")
    result.unlink(missing_ok=True)
    model_id = run_training_pipeline()
    metrics = run_validation_pipeline(model_id)
    if not passes_validation(
        metrics["accuracy"], metrics["precision"], metrics["recall"]
    ):
        print(f"Model rejected. Each validation score must reach {MIN_SCORE:.0%}.")
        return 1

    run = {
        "run_id": os.getenv("GITHUB_RUN_ID"),
        "timestamp": datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S"),
        "model_id": model_id,
        "metrics": metrics,
    }
    result.write_text(json.dumps(run, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
