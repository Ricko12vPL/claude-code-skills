# Filters, regimes and causal checks

Contents: Kalman filter for a time-varying hedge ratio, regime models and their
look-ahead trap, causal checks for a signal.

## Kalman filter for a moving hedge ratio

A rolling regression gives a hedge ratio that lags and jumps as old data leaves
the window. A Kalman filter treats intercept and slope as slowly drifting
states and updates them with each observation.

```python
import numpy as np
import pandas as pd

def kalman_hedge(y: pd.Series, x: pd.Series, drift: float = 1e-5, noise: float = 1e-3) -> pd.DataFrame:
    """y_t = alpha_t + beta_t * x_t + e_t, with alpha and beta following random walks.
    Every row uses data up to that row only."""
    state, cov = np.zeros(2), np.eye(2)
    rows = []
    for yt, xt in zip(y.to_numpy(), x.to_numpy()):
        h = np.array([1.0, xt])
        cov = cov + drift * np.eye(2)                  # predict: states drift
        forecast_error = yt - h @ state                # the spread, before seeing y_t
        error_var = h @ cov @ h + noise
        gain = cov @ h / error_var
        state = state + gain * forecast_error          # update
        cov = cov - np.outer(gain, h) @ cov
        rows.append((state[0], state[1], forecast_error, np.sqrt(error_var)))
    return pd.DataFrame(rows, index=y.index, columns=["alpha", "beta", "spread", "spread_std"])
```

- `spread / spread_std` is a z-score that needs no lookback window. Check that
  its standard deviation is near 1 on data the tuning did not see; if it is not,
  `noise` is mis-set and the entry thresholds mean something else.
- `drift` controls how fast the ratio may move. Larger adapts faster and fits
  noise; choose it by walk-forward performance, not by eye.
- The forecast error is computed before the update, so trading on it is causal.
  The updated `beta` at row t already contains `y_t`; use it from t+1.
- A filter adapts to a broken relationship by quietly moving beta. Keep a limit
  on how far beta may drift before the pair is closed.

## Regime models

Hidden Markov models, mixture models and changepoint detectors label periods as
calm or turbulent, trending or reverting. They are useful for sizing and for
switching strategies off. They carry one specific trap:

| Probability | Uses | Safe in a backtest |
|---|---|---|
| Filtered, P(state at t given data to t) | the past only | yes |
| Smoothed, P(state at t given all data) | the future as well | no |

Most libraries return smoothed states by default from `predict` or `decode`, and
fit parameters on the full sample. A backtest built on them knows when each
crisis ends. Fit on a training window, then compute filtered probabilities
forward one step at a time, refitting on a schedule.

Other cautions: two or three states are usually all the data supports; states
are identified by volatility far more reliably than by mean return; and a
regime signal that changes state every few days is noise with transaction costs.
A plain volatility threshold on an exponentially weighted estimate is a strong
baseline to beat.

## Causal checks for a signal

A backtest shows association. Before sizing up, ask what else could produce it.

| Check | Question | How |
|---|---|---|
| Confounding by known factors | is this market, sector, size, value or momentum under another name? | regress the signal's returns on factor returns; neutralise exposures and re-test |
| Reverse timing | does the return predict the signal? | lead and lag the signal by a few periods; the effect should exist only at the traded lag |
| Placebo | does a meaningless version also "work"? | shuffle the signal across assets within each date, or use a random signal with the same turnover |
| Mechanism | who is on the other side, and why do they keep losing? | write it down before testing; an effect with no payer rarely persists |
| Selection | was the universe or period chosen after seeing results? | pre-specify; test on other markets and periods |
| Event overlap | do the profits come from a handful of dates? | drop the top days and re-measure |

If the placebo earns a similar Sharpe, the backtest is measuring its own
construction: usually a look-ahead, a survivorship effect or a cost assumption.
