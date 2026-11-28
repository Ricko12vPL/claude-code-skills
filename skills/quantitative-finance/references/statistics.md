# Statistics for trading

Contents: stationarity, cointegration and pairs, half-life, GARCH volatility,
factor regressions.

## Stationarity

```python
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, coint, kpss

def stationarity(series: pd.Series, alpha: float = 0.05) -> dict:
    y = series.dropna()
    adf_p = adfuller(y, autolag="AIC")[1]             # null: unit root
    kpss_p = kpss(y, regression="c", nlags="auto")[1] # null: stationary
    if adf_p < alpha and kpss_p > alpha:
        verdict = "stationary"
    elif adf_p >= alpha and kpss_p <= alpha:
        verdict = "unit root"
    else:
        verdict = "inconclusive"
    return {"adf_p": adf_p, "kpss_p": kpss_p, "verdict": verdict}
```

The two tests have opposite null hypotheses, so agreement is informative and
disagreement is an honest "inconclusive". On 1,500 observations of an AR(1)
process, both tests agree on "stationary" about 85% of the time at a coefficient
of 0.9 and only about 55% at 0.97: KPSS over-rejects slow mean reversion. For a
spread you intend to trade, the half-life below tells you more than a yes or no.
Prices are almost never stationary; returns and spreads may be.

## Cointegration and pairs

```python
def pair_spread(y: pd.Series, x: pd.Series) -> dict:
    """Engle-Granger: hedge ratio by OLS, then a unit-root test on the residual."""
    beta = sm.OLS(y, sm.add_constant(x)).fit().params.iloc[1]
    p_value = coint(y, x)[1]                           # uses the correct critical values
    spread = y - beta * x
    return {"hedge_ratio": beta, "p_value": p_value, "spread": spread}
```

- Do not run `adfuller` on the residual yourself: the hedge ratio was fitted, so
  the standard ADF critical values are too lenient. `coint` corrects for that.
- The result depends on which series is `y`. Test both directions.
- Screening many pairs produces false positives at the rate of the p-value
  threshold. Require an economic reason for the link, and re-estimate the hedge
  ratio on a later period to see whether it holds.
- Estimate the hedge ratio on a rolling or expanding window in a backtest. A
  full-sample ratio is look-ahead.

## Half-life of mean reversion

```python
def half_life(series: pd.Series) -> float:
    y = series.dropna()
    lagged, change = y.shift(1).iloc[1:], y.diff().iloc[1:]
    phi = 1 + sm.OLS(change, sm.add_constant(lagged)).fit().params.iloc[1]   # AR(1) coefficient
    if abs(phi) >= 1:
        return np.inf                                  # no mean reversion
    return 0.0 if phi == 0 else -np.log(2) / np.log(abs(phi))   # abs: a negative phi oscillates as it decays
```

The half-life sets the scale of everything else: the lookback for the z-score
(a small multiple of it) and the expected holding period. A half-life longer than
a few months leaves too few independent trades to test the idea.

## GARCH volatility

```python
from arch import arch_model

def garch_forecast(returns: pd.Series) -> float:
    """Next-period volatility forecast, in the units of `returns`."""
    fit = arch_model(returns.dropna() * 100, mean="Zero", vol="GARCH", p=1, q=1, dist="t").fit(disp="off")
    return float(fit.forecast(horizon=1).variance.iloc[-1, 0]) ** 0.5 / 100
```

Scale returns by 100 before fitting; the optimizer struggles with numbers near
1e-4. Student-t errors fit daily returns better than normal ones. For most
portfolio work an exponentially weighted variance (`returns.ewm(halflife=20).var()`)
is nearly as good and far simpler; reach for GARCH when the forecast horizon or
the term structure of volatility matters.

## Factor regressions

```python
def factor_regression(excess_returns: pd.Series, factors: pd.DataFrame, lags: int = 5):
    data = pd.concat([excess_returns.rename("y"), factors], axis=1).dropna()
    model = sm.OLS(data["y"], sm.add_constant(data[factors.columns]))
    return model.fit(cov_type="HAC", cov_kwds={"maxlags": lags})   # robust to autocorrelation
```

`fit.params["const"]` is the per-period alpha and `fit.tvalues["const"]` its
t-statistic. Use HAC (Newey-West) errors: plain OLS errors overstate significance
when returns are autocorrelated or volatility clusters. An alpha that vanishes
after adding a known factor (market, size, value, momentum) was that factor.
