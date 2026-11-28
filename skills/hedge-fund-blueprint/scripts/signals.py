"""Build 04 - signal validation: purged walk-forward, net-of-cost edge, deflated Sharpe.

A signal is a forecast of return per asset over one fixed horizon. It is done
when its edge survives costs on data the model never saw, after accounting for
how many variants were tried on the way.
"""
from __future__ import annotations

from collections.abc import Iterator
from statistics import NormalDist

import numpy as np
import pandas as pd

from gates import Check

_N = NormalDist()
_EULER = 0.5772156649015329


def purged_walk_forward(
    n_dates: int, n_splits: int, horizon: int, embargo: int = 0, min_train: int | None = None
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Expanding-window splits over date positions.

    A label at date t looks `horizon` days ahead, so the last `horizon` training
    dates before each test block overlap it and are purged, plus an embargo.
    """
    min_train = min_train if min_train is not None else n_dates // (n_splits + 1)
    fold = (n_dates - min_train) // n_splits
    for k in range(n_splits):
        start = min_train + k * fold
        stop = n_dates if k == n_splits - 1 else start + fold
        yield np.arange(0, max(start - horizon - embargo, 0)), np.arange(start, stop)


def rank_ic(forecast: pd.DataFrame, forward_returns: pd.DataFrame) -> pd.Series:
    """Per-date Spearman correlation between the forecast and the return that followed."""
    return forecast.corrwith(forward_returns, axis=1, method="spearman").dropna()


def long_short_returns(forecast: pd.DataFrame, forward_returns: pd.DataFrame, cost_bps: float) -> pd.DataFrame:
    """Dollar-neutral book with gross exposure 1, weights proportional to the demeaned forecast."""
    centered = forecast.sub(forecast.mean(axis=1), axis=0)
    weights = centered.div(centered.abs().sum(axis=1), axis=0).fillna(0.0)
    gross = (weights * forward_returns).sum(axis=1)
    turnover = weights.diff().abs().sum(axis=1, min_count=1).fillna(weights.abs().sum(axis=1))  # first row = entry trade
    return pd.DataFrame({"gross": gross, "turnover": turnover, "net": gross - turnover * cost_bps / 1e4})


def sharpe(returns: pd.Series, periods_per_year: int = 252) -> float:
    spread = returns.std(ddof=1)
    return float(returns.mean() / spread * np.sqrt(periods_per_year)) if spread > 0 else 0.0


def deflated_sharpe(returns: pd.Series, n_trials: int, trial_sharpe_std: float | None = None) -> float:
    """Deflated Sharpe ratio (Bailey and Lopez de Prado): a 0-to-1 confidence that the observed
    Sharpe beats what the best of `n_trials` no-skill strategies would show. It is a significance
    score under the sampling distribution, not a posterior probability.

    trial_sharpe_std is the spread of per-period Sharpe ratios across the variants
    you tried. Without it the sampling error of a zero-skill strategy is used.
    """
    r = returns.dropna().to_numpy()
    n, spread = len(r), r.std(ddof=1)
    if n < 3 or spread == 0:
        return 0.0
    sr = r.mean() / spread
    z = (r - r.mean()) / spread
    skew, kurt = float(np.mean(z**3)), float(np.mean(z**4))
    benchmark = 0.0
    if n_trials > 1:
        sr_std = trial_sharpe_std if trial_sharpe_std is not None else (1.0 / (n - 1)) ** 0.5
        benchmark = sr_std * (
            (1 - _EULER) * _N.inv_cdf(1 - 1 / n_trials) + _EULER * _N.inv_cdf(1 - 1 / (n_trials * np.e))
        )
    denominator = max(1 - skew * sr + (kurt - 1) / 4 * sr**2, 1e-12) ** 0.5
    return float(_N.cdf((sr - benchmark) * (n - 1) ** 0.5 / denominator))


def gate_signal(holdout: pd.DataFrame, ic: pd.Series, n_trials: int, min_confidence: float = 0.95) -> list[Check]:
    """Done when the edge survives costs on data the model never saw.

    holdout is long_short_returns() on the final untouched period.
    n_trials is every variant that was evaluated, including the discarded ones.
    """
    ic_t = float(ic.mean() / ic.std(ddof=1) * np.sqrt(len(ic))) if len(ic) > 2 and ic.std(ddof=1) > 0 else 0.0
    confidence = deflated_sharpe(holdout["net"], n_trials)
    kept = holdout["net"].mean() / holdout["gross"].mean() if holdout["gross"].mean() > 0 else 0.0
    return [
        Check("out-of-sample rank IC is positive", ic.mean() > 0 and ic_t > 2, f"mean IC {ic.mean():.3f}, t {ic_t:.1f}"),
        Check("edge is positive after costs", holdout["net"].mean() > 0, f"net Sharpe {sharpe(holdout['net']):.2f}, gross {sharpe(holdout['gross']):.2f}, {kept:.0%} of gross edge kept"),
        Check(f"deflated Sharpe confidence >= {min_confidence:.0%}", confidence >= min_confidence, f"{confidence:.1%} after {n_trials} trials"),
    ]
