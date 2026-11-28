# Tabular recipes

Contents: leak-free pipeline, group and time splits, LightGBM with early
stopping, Optuna, calibration and threshold, bootstrap interval.

## Leak-free pipeline

Everything that learns from data lives inside the pipeline, so cross-validation
refits it on each training fold.

```python
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_pipeline(numeric: list[str], categorical: list[str]) -> Pipeline:
    preprocess = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("encode", OneHotEncoder(handle_unknown="ignore", min_frequency=10))]), categorical),
    ])
    return Pipeline([("preprocess", preprocess), ("model", LogisticRegression(max_iter=1000, class_weight="balanced"))])


def evaluate(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series, seed: int = 0) -> pd.DataFrame:
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    scores = cross_validate(pipeline, X, y, cv=folds, scoring=["average_precision", "roc_auc", "neg_log_loss"])
    return pd.DataFrame(scores).filter(like="test_").agg(["mean", "std"])
```

`handle_unknown="ignore"` keeps the model working when production sends a
category it never saw. `min_frequency` folds rare categories together.

## Group and time splits

```python
from sklearn.model_selection import GroupKFold, TimeSeriesSplit

group_folds = GroupKFold(n_splits=5)                       # pass groups=customer_id to cross_validate
time_folds = TimeSeriesSplit(n_splits=5, gap=7)            # gap is counted in ROWS, not in time


def time_split(frame: pd.DataFrame, time_column: str, test_start, horizon: pd.Timedelta):
    """Train on rows whose label window ends before the test period starts."""
    when = frame[time_column]
    return frame[when + horizon < pd.Timestamp(test_start)], frame[when >= pd.Timestamp(test_start)]
```

`TimeSeriesSplit` needs rows sorted by time, and its `gap` only matches the label
horizon when there is exactly one row per time step. With several rows per day
(many customers, many assets) a gap of 7 rows covers minutes, so split on the
timestamp instead, as `time_split` does: a training row is kept only if its label
is fully known before the test period begins.

## LightGBM with early stopping

```python
import lightgbm as lgb


def fit_lgbm(X_train: pd.DataFrame, y_train: pd.Series, X_valid: pd.DataFrame, y_valid: pd.Series,
             seed: int = 0) -> lgb.LGBMClassifier:
    """The caller makes the split, so it can be stratified, by group or by time as the data requires."""
    model = lgb.LGBMClassifier(
        n_estimators=5000, learning_rate=0.03, num_leaves=31, min_child_samples=20,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed, verbose=-1,
    )
    model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], eval_metric="average_precision",
              callbacks=[lgb.early_stopping(100, verbose=False)])
    return model                                            # model.best_iteration_ is the tree count used
```

Set the tree count high and let early stopping choose it. Build the validation
set the same way the test set is built (by group, or later in time); a random
validation split on grouped or time-ordered data makes early stopping pick too
many trees. The rows used for early stopping have been seen by the model
selection process, so they cannot also be the final test set. LightGBM takes
pandas `category` columns directly; one-hot encoding them first usually hurts.

## Optuna

```python
import optuna
from sklearn.model_selection import cross_val_score


def tune(X: pd.DataFrame, y: pd.Series, cv, groups=None, n_trials: int = 50, seed: int = 0) -> dict:
    """cv is the splitter that matches the data: StratifiedKFold, GroupKFold (with groups) or TimeSeriesSplit."""

    def objective(trial: optuna.Trial) -> float:
        model = lgb.LGBMClassifier(
            n_estimators=400,
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            num_leaves=trial.suggest_int("num_leaves", 8, 128, log=True),
            min_child_samples=trial.suggest_int("min_child_samples", 5, 100),
            subsample=trial.suggest_float("subsample", 0.5, 1.0), subsample_freq=1,
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            random_state=seed, verbose=-1,
        )
        return cross_val_score(model, X, y, cv=cv, groups=groups, scoring="average_precision").mean()

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    return study.best_params
```

Search learning rate, leaf count and regularisation on a log scale. Fifty trials
find most of the gain; the last percent costs ten times as much and is often
within the noise between folds.

## Calibration and threshold

```python
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import precision_recall_curve


def calibrate(model, X: pd.DataFrame, y: pd.Series):
    """Refit `model` with cross-validated isotonic calibration."""
    return CalibratedClassifierCV(model, method="isotonic", cv=5).fit(X, y)


def threshold_for_precision(y_true, scores, min_precision: float) -> float:
    """Lowest threshold whose precision on validation data meets the target (maximises recall)."""
    precision, _, thresholds = precision_recall_curve(y_true, scores)
    ok = np.where(precision[:-1] >= min_precision)[0]
    if len(ok) == 0:
        raise ValueError(f"no threshold reaches precision {min_precision}; best is {precision[:-1].max():.3f}")
    return float(thresholds[ok[0]])
```

Calibrate when the probability itself is used (expected value, ranking across
models, risk scores). Use isotonic with thousands of rows, sigmoid with fewer.
Choose the threshold from the cost of each error on validation data; 0.5 is
right only by coincidence.

## Bootstrap interval for a test metric

```python
from sklearn.metrics import average_precision_score


def bootstrap_ci(y_true, scores, metric=average_precision_score, n: int = 1000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    y_true, scores = np.asarray(y_true), np.asarray(scores)
    values = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        if y_true[idx].min() != y_true[idx].max():          # need both classes
            values.append(metric(y_true[idx], scores[idx]))
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))
```

Two models whose intervals overlap heavily are not distinguishable on this test
set. For a direct comparison, bootstrap the difference on the same resamples.
