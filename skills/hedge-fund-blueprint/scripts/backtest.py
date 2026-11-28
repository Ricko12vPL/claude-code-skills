"""Build 02 - event-driven daily backtester with costs, delay and partial fills.

Timeline of one day t, in this order:
    1. The decision made at the close of t-1 is worked at the prices of t.
       Fills are capped at a share of that day's dollar volume (partial fills)
       and every fill pays spread, commission and market impact.
    2. The book is marked at the close of t.
    3. A new decision is made from data up to and including t. It trades on t+1.

The simulator has no random numbers and reads no clock, so the same raw data
always gives the same result. `decide` only ever receives history up to t.
"""
from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from gates import Check

Decide = Callable[[pd.DataFrame], pd.Series]  # price history up to t -> target weights of NAV


@dataclass(frozen=True)
class CostModel:
    half_spread_bps: float = 2.0
    commission_bps: float = 0.5
    impact_coef: float = 0.5  # impact = coef * daily vol * sqrt(trade / daily volume)
    max_participation: float = 0.05  # largest share of a day's volume one order may take
    min_commission: float = 0.0  # dollars per order; on a small account this minimum is most of the cost
    fallback_vol: float = 0.02  # daily vol assumed while there is too little history to estimate one

    def cost_bps(self, trade_dollars: pd.Series, volume_dollars: pd.Series, daily_vol: pd.Series) -> pd.Series:
        traded = trade_dollars.abs()
        participation = (traded / volume_dollars).fillna(0.0)
        median = daily_vol.median()
        vol = daily_vol.fillna(median if np.isfinite(median) else self.fallback_vol)  # never NaN: a NaN cost is summed as zero
        impact = self.impact_coef * vol * 1e4 * np.sqrt(participation)
        floor = (self.min_commission / traded.where(traded > 0) * 1e4).fillna(0.0)
        return self.half_spread_bps + np.maximum(self.commission_bps, floor) + impact


@dataclass(frozen=True)
class BacktestResult:
    nav: pd.Series
    costs: pd.Series  # dollars paid per day
    fills: pd.DataFrame  # date, asset, requested, filled, price, cost_bps

    def digest(self) -> str:
        payload = self.nav.to_csv(float_format="%.10g") + self.fills.to_csv(index=False, float_format="%.10g")
        return hashlib.sha256(payload.encode()).hexdigest()

    def returns(self) -> pd.Series:
        return self.nav.pct_change().dropna()


def run_backtest(
    prices: pd.DataFrame,
    dollar_volume: pd.DataFrame,
    decide: Decide,
    cost: CostModel = CostModel(),
    capital: float = 10_000_000.0,
    vol_window: int = 20,
) -> BacktestResult:
    """prices and dollar_volume are date x asset; NaN price means not tradable that day."""
    marks = prices.ffill()  # a delisted asset keeps its last price; put the delisting return in the data
    daily_vol = prices.pct_change(fill_method=None).rolling(vol_window, min_periods=5).std()
    shares = pd.Series(0.0, index=prices.columns)
    cash, target = capital, None
    nav_rows, cost_rows, fills = [], [], []

    for i, date in enumerate(prices.index):
        px, mark = prices.iloc[i], marks.iloc[i].fillna(0.0)
        paid = 0.0
        if target is not None:
            nav_before = cash + float((shares * mark).sum())
            tradable = px.notna() & (dollar_volume.iloc[i] > 0)
            wanted = (target * nav_before / px - shares).where(tradable, 0.0)
            cap = (cost.max_participation * dollar_volume.iloc[i] / px).where(tradable, 0.0)
            trade = wanted.clip(lower=-cap, upper=cap)
            dollars = (trade * px).fillna(0.0)
            bps = cost.cost_bps(dollars, dollar_volume.iloc[i], daily_vol.iloc[i - 1])  # vol known before trading
            paid = float((dollars.abs() * bps / 1e4).sum())
            cash -= float(dollars.sum()) + paid
            shares = shares + trade.fillna(0.0)
            for asset in trade.index[trade.abs() > 1e-9]:
                fills.append((date, asset, wanted[asset], trade[asset], px[asset], bps[asset]))
        nav_rows.append(cash + float((shares * mark).sum()))
        cost_rows.append(paid)
        target = decide(prices.iloc[: i + 1]).reindex(prices.columns).fillna(0.0)

    return BacktestResult(
        nav=pd.Series(nav_rows, index=prices.index, name="nav"),
        costs=pd.Series(cost_rows, index=prices.index, name="cost"),
        fills=pd.DataFrame(fills, columns=["date", "asset", "requested", "filled", "price", "cost_bps"]),
    )


def gate_backtester(
    prices: pd.DataFrame,
    dollar_volume: pd.DataFrame,
    make_decide: Callable[[pd.DataFrame, pd.DataFrame], Decide],
    cost: CostModel = CostModel(),
    cutoff_fraction: float = 0.6,
    seed: int = 0,
) -> list[Check]:
    """Done when raw data in gives the same result out, every time.

    make_decide(prices, dollar_volume) must build the whole strategy, features
    included, from the data it is given. That is what lets the causality check
    catch a feature computed over the full sample.
    """
    first = run_backtest(prices, dollar_volume, make_decide(prices, dollar_volume), cost)
    second = run_backtest(prices, dollar_volume, make_decide(prices, dollar_volume), cost)
    checks = [Check("two runs on the same raw data are identical", first.digest() == second.digest())]

    # Scramble everything after the cutoff. Nothing before the cutoff may move.
    cut = int(len(prices) * cutoff_fraction)
    rng = np.random.default_rng(seed)
    noise = np.exp(np.cumsum(rng.normal(0.0, 0.03, size=(len(prices) - cut, prices.shape[1])), axis=0))
    future_prices, future_volume = prices.copy(), dollar_volume.copy()
    future_prices.iloc[cut:] = prices.iloc[cut:].to_numpy() * noise
    future_volume.iloc[cut:] = dollar_volume.iloc[cut:].to_numpy() * rng.uniform(0.5, 2.0, size=noise.shape)
    scrambled = run_backtest(future_prices, future_volume, make_decide(future_prices, future_volume), cost)
    causal = np.array_equal(first.nav.iloc[:cut].to_numpy(), scrambled.nav.iloc[:cut].to_numpy())
    checks.append(Check("changing the future does not change the past", causal, f"cutoff at row {cut} of {len(prices)}"))

    traded = float(first.fills["filled"].abs().sum()) > 0
    checks.append(Check("trades pay costs", (not traded) or float(first.costs.sum()) > 0, f"total cost {first.costs.sum():,.0f}"))

    # An order far larger than the market must be cut to the participation cap, not filled in full.
    tradable = dollar_volume.iloc[1].where(prices.iloc[1].notna() & (dollar_volume.iloc[1] > 0)).dropna()
    if tradable.empty:
        checks.append(Check("an order larger than the market is only partly filled", False, "no tradable asset on the second day to probe with"))
        return checks
    asset = tradable.idxmin()
    whale = run_backtest(
        prices.iloc[:3], dollar_volume.iloc[:3], lambda history: pd.Series({asset: 1.0}), cost,
        capital=float(tradable[asset]) * 10,
    )
    if whale.fills.empty:
        checks.append(Check("an order larger than the market is only partly filled", False, "the probe order produced no fill"))
        return checks
    fill = whale.fills.iloc[0]
    limit = cost.max_participation * tradable[asset] / prices.iloc[1][asset]
    capped = abs(fill["filled"]) <= limit * (1 + 1e-9) and abs(fill["filled"]) < abs(fill["requested"])
    checks.append(Check("an order larger than the market is only partly filled", capped, f"asked {fill['requested']:,.0f} shares, got {fill['filled']:,.0f}"))
    return checks
