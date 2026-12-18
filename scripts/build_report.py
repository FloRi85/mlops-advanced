import json
from html import escape
from pathlib import Path


def build_report(run: dict, history: list, site: Path) -> None:
    if history and run["timestamp"] < history[-1]["timestamp"]:
        raise SystemExit("A newer model has already been published.")

    # A retry of the same workflow replaces its previous entry.
    if run["run_id"]:
        history = [item for item in history if item["run_id"] != run["run_id"]]

    rows = []
    for item in reversed(history):
        scores = item["metrics"]
        rows.append(
            f"<tr><td>{escape(item['timestamp'])}</td><td>{escape(item['model_id'])}</td>"
            f"<td>{scores['accuracy']:.1%}</td><td>{scores['precision']:.1%}</td>"
            f"<td>{scores['recall']:.1%}</td></tr>"
        )

    template = Path("template.html").read_text(encoding="utf-8")
    html = template.format(
        model_id=escape(run["model_id"]),
        timestamp=escape(run["timestamp"]),
        rows="\n".join(rows),
        **run["metrics"],
    )
    site.mkdir(exist_ok=True)
    (site / "index.html").write_text(html, encoding="utf-8")

    history.append(run)
    (site / "runs.json").write_text(
        json.dumps(history, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    result = json.loads(Path("result.json").read_text(encoding="utf-8"))
    previous = json.loads(Path("history/runs.json").read_text(encoding="utf-8"))
    build_report(result, previous, Path("site"))
