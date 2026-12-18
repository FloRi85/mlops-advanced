# revolutionary-mlops

A revolutionary ML project that trains a model guaranteed to return `TRUE` for any input. Powered by cutting-edge Gaussian statistics and the world's most optimistic threshold classifier.

## Requirements

- [uv](https://github.com/astral-sh/uv)

## Setup

```bash
uv sync
```

## Running

### Train

```bash
uv run -m revolutionary_mlops train [--train-path data/train.csv] [--test-path data/test.csv]
```

Trains the model, evaluates it on the test data and prints the `model_id` to use for validation.

### Validate

```bash
uv run -m revolutionary_mlops validate <model_id> [--validate-path data/validate.csv]
```

Uses the probability in `model_id` to make predictions and prints validation accuracy, precision and recall.

## CI/CD pipeline

The [workflow](.github/workflows/model-pipeline.yml) checks pushes and pull requests to `main`. Each step runs only if the previous one succeeds. To run the same checks locally, use the following commands from the project root.

```bash
uv sync --locked
uv run ruff check .
uv run ruff format --check .
uv run ty check
uv run pytest -v
uv run python -m scripts.train_validate && uv run python -m scripts.build_report
```

The training script checks accuracy, precision and recall on `data/validate.csv`. If any score falls below 80%, it exits with code 1. Otherwise it saves the result in `result.json`. The report script fills in `template.html` and writes `site/index.html`.

On `main`, the deployment job reads [the latest history](history/runs.json), publishes the page and saves the updated history to the repository. Local runs write the preview and a copy of the updated history to `site/`.

In **Settings → Pages**, select **GitHub Actions** as the source. The workflow needs permission to push the history to `main`. To train again, select **Actions → Model pipeline → Run workflow**.

### Data format

CSV files have no header. Each row starts with the target (`TRUE`) followed by a variable number of random features:

```
TRUE,0.4023,0.7235,0.3185
TRUE,0.1969,0.5479,0.6219,0.9172,0.2438,0.1050
```
