# Backtesting

Contents: weight-based backtest, walk-forward splits, performance metrics, Sharpe
haircut for multiple trials, when to use an event-driven simulator.

## Weight-based backtest with delay and costs

Good for daily strategies on liquid assets. `weights` holds the target weights
decided at the close of each date, built only from data up to that date.

```python
import numpy as np
import pandas as pd

def backtest_weights(weights: pd.DataFrame, prices: pd.DataFrame,
                     cost_bps: float = 5.0, delay: int = 1) -> pd.DataFrame:
    """delay=1: trade at the close the signal was computed from (needs a signal
    ready before the close). delay=2: trade at the next day's close (strict)."""
    returns = prices.pct_change(fill_method=None)
    held = weights.shift(delay)                       # what is actually in the book
    gross = (held * returns).sum(axis=1)
    turnover = held.fillna(0.0).diff().abs().sum(axis=1)
    net = gross - turnover * cost_bps / 1e4
    return pd.DataFrame({"gross": gross, "turnover": turnover, "net": net})
```

Report gross and net side by side. A strategy whose net is a small fraction of its
gross is a bet on the cost estimate, and that estimate is the least certain input.

`pct_change(fill_method=None)` matters: the pandas default used to forward-fill
gaps, which invents zero returns for halted or delisted assets.

## Walk-forward splits

Fit on a window, test on the block after it, roll forward. `gap` drops the rows
whose labels overlap the test block (set it to the label horizon).

```python
def walk_forward(n: int, train: int, test: int, gap: int = 0):
    start = 0
    while start + train + gap + test <= n:
        yield slice(start, start + train), slice(start + train + gap, start + train + gap + test)
        start += test
```

Stitch the test blocks together and judge the strategy on that series only.
Parameters chosen inside each training window may differ between blocks; that
variation is part of what is being tested.

## Performance metrics

```python
def performance(returns: pd.Series, periods: int = 252) -> dict:
    r = returns.dropna()
    years = len(r) / periods
    growth = (1 + r).cumprod()
    drawdown = growth / growth.cummax() - 1
    sharpe = r.mean() / r.std(ddof=1) * np.sqrt(periods)
    return {
        "cagr": growth.iloc[-1] ** (1 / years) - 1,
        "volatility": r.std(ddof=1) * np.sqrt(periods),
        "sharpe": sharpe,
        "t_stat": sharpe * np.sqrt(years),
        "max_drawdown": drawdown.min(),
        "calmar": (growth.iloc[-1] ** (1 / years) - 1) / abs(drawdown.min()),
        "hit_rate": (r > 0).mean(),
        "skew": r.skew(),
    }
```

Hit rate says little on its own; a strategy can win 40% of days and be excellent,
or 70% and be selling tail risk. Read it with the skew.

## Sharpe haircut for multiple trials

The probability that the true Sharpe is above zero, after allowing for the number
of variants tried (deflated Sharpe ratio, Bailey and Lopez de Prado).

```python
from statistics import NormalDist

def deflated_sharpe(returns: pd.Series, n_trials: int) -> float:
    norm, gamma = NormalDist(), 0.5772156649
    r = returns.dropna().to_numpy()
    n, sd = len(r), r.std(ddof=1)
    sr = r.mean() / sd                                 # per period, not annualized
    z = (r - r.mean()) / sd
    skew, kurt = (z**3).mean(), (z**4).mean()
    hurdle = 0.0
    if n_trials > 1:                                   # expected best Sharpe of n_trials with no skill
        hurdle = (1 / (n - 1)) ** 0.5 * ((1 - gamma) * norm.inv_cdf(1 - 1 / n_trials)
                                         + gamma * norm.inv_cdf(1 - 1 / (n_trials * np.e)))
    return norm.cdf((sr - hurdle) * (n - 1) ** 0.5 / (1 - skew * sr + (kurt - 1) / 4 * sr**2) ** 0.5)
```

Count every variant that was evaluated, including the abandoned ones. If the count
is unknown, it is large.

## When a weight-based backtest is not enough

Use an event-driven simulator when fills are uncertain: orders that are large
relative to volume, limit orders, intraday strategies, or anything where partial
fills change the next decision. The `hedge-fund-blueprint` skill ships one with a
participation cap and a square-root impact model, plus a test that scrambles
future data to prove the past does not move.
