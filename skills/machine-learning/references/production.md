# Models in production

Contents: packaging, serving, training-serving skew, monitoring, retraining,
model card.

## Packaging

Ship the whole pipeline as one artifact: preprocessing and model together, so
serving cannot apply a different transformation from training.

- scikit-learn and boosted trees: `joblib.dump(pipeline, "model.joblib")`, with
  the library versions pinned, or the library's native format
  (`booster.save_model`). Pickle-based formats run code on load, so only load
  artifacts you produced.
- PyTorch: `state_dict` plus the code that builds the model, or an exported
  format (TorchScript, ONNX) when the serving side is not Python.
- Store with each artifact: training data version, code commit, config, metrics,
  and the feature list with types. A model registry (MLflow or similar) does
  this bookkeeping.

## Serving

```python
from contextlib import asynccontextmanager

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    artifact = joblib.load("model.joblib")                  # saved as {"model": pipeline, "version": "..."}
    state["model"], state["version"] = artifact["model"], artifact["version"]
    yield


app = FastAPI(lifespan=lifespan)


class Features(BaseModel):
    age: int = Field(ge=0, le=120)
    income: float = Field(ge=0)
    segment: str


class Prediction(BaseModel):
    probability: float
    model_version: str


@app.post("/predict")
def predict(features: Features) -> Prediction:
    frame = pd.DataFrame([features.model_dump()])
    return Prediction(probability=float(state["model"].predict_proba(frame)[0, 1]), model_version=state["version"])
```

Validate inputs at the boundary with ranges, return the version stored in the
loaded artifact with every prediction (a hard-coded string goes stale on the
first rollback), and log request, prediction and version so outcomes can be joined
later. Use a plain `def` endpoint for CPU-bound inference so it runs in the
thread pool and does not block the event loop.

## Training-serving skew

The most common production failure: a feature is computed one way in the
training notebook and another way in the service.

- One implementation of each feature, imported by both training and serving.
- A parity test: sample logged production requests, recompute features with the
  training code, compare.
- Time-dependent features use only data available at prediction time; a batch
  job that joins on "latest value" leaks the future into training.
- Defaults for missing values are identical on both sides.

## Monitoring

| Watch | How | Act when |
|---|---|---|
| Service health | latency, error rate, throughput | outside the service target |
| Input drift | per-feature distribution against training (PSI, or KS for numeric) | PSI above about 0.2 on an important feature |
| Prediction drift | distribution of scores | shifts without a known cause |
| Outcome quality | the real metric once labels arrive, by segment | below the agreed floor |
| Data quality | missing rate, new categories, out-of-range values | any step change |

```python
import numpy as np


def psi(expected, actual, bins: int = 10) -> float:
    """Population stability index of `actual` against `expected` (numeric feature)."""
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:                                      # constant baseline: one bin for it, one for anything else
        edges = np.array([-np.inf, edges[0], np.nextafter(edges[0], np.inf), np.inf])
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))
```

Drift in inputs is a prompt to look, not proof of harm: a feature can shift
without hurting accuracy, and accuracy can fall with no visible input drift when
the relationship between inputs and outcome changes. Only outcome monitoring
catches the second case, so close the label loop even if labels are late.

## Retraining

Retrain on a trigger (outcome metric below the floor, sustained drift) or on a
schedule matched to how fast the domain moves. A retrained model is a new model:
it goes through the same evaluation, is compared with the current one on recent
data, and rolls out gradually (shadow, then a small share of traffic) with a
one-step rollback.

## Model card

```
Purpose        the decision it supports, and uses it is not fit for
Data           sources, period, size, known gaps and biases
Split          how train, validation and test were formed
Metrics        test results with intervals, by important segment
Limits         where it performs poorly; assumptions that must hold
Monitoring     what is watched, thresholds, owner
Version        code commit, data version, date trained
```
