# Status Classifier

Maps free-text external shipping status descriptions to standardized internal labels.

**Dataset:** 1222 records, 15 classes (e.g. `"PORT OUT"` → `"Port Out"`, `"TERMINAL IN"` → `"Inbound Terminal"`).

## Model Comparison (5-fold CV)

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Decision Tree | 99.67% | 99.70% | 99.67% | 99.66% |
| Random Forest | 99.43% | 99.48% | 99.43% | 99.39% |
| **LinearSVC** ✓ | **99.26%** | **99.54%** | **99.26%** | **99.32%** |
| SVM (RBF) | 98.12% | 98.45% | 98.12% | 98.13% |
| Logistic Regression | 97.95% | 97.43% | 97.95% | 97.53% |

The deployed model is **TF-IDF + LinearSVC** — fast, lightweight, and near-perfect accuracy. Decision Tree scores marginally higher because the external status strings are short keyword-driven phrases with near-deterministic mappings, which trees exploit well. LinearSVC generalises better on unseen phrasing.

## Stack

| Tool | Role |
|---|---|
| [uv](https://docs.astral.sh/uv/) | Package manager |
| [just](https://just.systems/) | Task runner |
| [ruff](https://docs.astral.sh/ruff/) | Linting & formatting |
| [mypy](https://mypy.readthedocs.io/) | Static type checking (strict) |
| [pytest](https://docs.pytest.org/) | Testing |
| [loguru](https://loguru.readthedocs.io/) | Logging |
| [scikit-learn](https://scikit-learn.org/) | TF-IDF + LinearSVC pipeline |
| [FastAPI](https://fastapi.tiangolo.com/) | Prediction API |

## Project Structure

```
app/
  data.py          # load dataset from data/dataset.json
  pipeline.py      # fit, load, predict (TF-IDF + LinearSVC)
  compare.py       # cross-validate all 5 sklearn models and print table
  evaluate.py      # accuracy / precision / recall / F1
  api.py           # FastAPI /predict/ endpoint
data/
  dataset.json     # 1222 labelled records
  models/          # saved pipeline.joblib + encoder.joblib (after training)
tests/
  test_status_classifier.py
  test_core.py
main.py            # CLI entrypoint (train / compare / serve)
Dockerfile         # multi-stage build — trains model at build time
```

## Local Usage

**Train and save model artifacts:**

```bash
uv run python main.py train
```

**Compare all models:**

```bash
uv run python main.py compare
```

**Start prediction API:**

```bash
uv run python main.py serve
```

**Predict (API running):**

```bash
curl -X POST http://localhost:8000/predict/ \
  -H "Content-Type: application/json" \
  -d '{"externalStatus": "PORT OUT"}'
# {"internalStatus": "Port Out"}
```

**Run tests / all checks:**

```bash
just test
just validate
```

## Docker

Multi-stage build — model is trained at build time and baked into the image, so the container starts serving immediately with no cold-training delay.

```bash
# Generate lock file first (required by Dockerfile)
uv sync

# Build
docker build -t status-classifier .

# Run
docker run -p 8000:8000 status-classifier
```

## Deploy to Render

A `render.yaml` Blueprint is included — Render reads it automatically and pre-fills all settings.

1. Push the repo to GitHub.
2. Go to [render.com](https://render.com) → **New → Blueprint**.
3. Connect your GitHub repo — Render detects `render.yaml` and configures the service.
4. Click **Apply**. Render builds the Docker image (model trains inside the build) and starts the container.

**Test the deployed endpoint:**

```bash
curl -X POST https://<your-app>.onrender.com/predict/ \
  -H "Content-Type: application/json" \
  -d '{"externalStatus": "PORT OUT"}'
# {"internalStatus": "Port Out"}
```

> **Note:** On Render's free tier the service spins down after inactivity. The first request after a period of inactivity can take ~50 seconds to wake up. Upgrade to a paid instance type to keep it always-on.
