"""Run every build-sheet gate end to end on a synthetic market.

    python scripts/run_gates.py

This proves the reference loop works and shows how each gate is called. It says
nothing about a real fund: wire the same gate functions to real data, and treat
a build as done only when its gate passes there.

A leaky strategy is run through the backtester gate as a negative control. That
gate must FAIL for it; if it ever passes, the gate has stopped catching look-ahead.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import backtest as bt
import execution as ex
import operations as ops
import optimizer as opt
import pit
import risk_model as rm
import signals as sg
from gates import report


def make_world(seed: int = 7, n_assets: int = 80, n_factors: int = 4, n_days: int = 900) -> dict:
    """A market with a known factor structure and one real but small signal."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-04", periods=n_days)
    assets = [f"A{i:03d}" for i in range(n_assets)]
    exposures = rng.normal(0.0, 1.0, (n_assets, n_factors))
    factor_returns = rng.normal(0.0, 0.006, (n_days, n_factors))
    specific_vol = rng.uniform(0.010, 0.025, n_assets)

    def ar1(persistence: float) -> np.ndarray:  # slow-moving series with unit variance
        out = np.zeros((n_days, n_assets))
        for t in range(1, n_days):
            out[t] = persistence * out[t - 1] + np.sqrt(1 - persistence**2) * rng.normal(size=n_assets)
        return out

    score, ic = ar1(0.95), 0.08  # the true signal; far stronger than real signals so the demo is stable
    lagged = np.vstack([np.zeros(n_assets), score[:-1]])  # the return on day t reacts to the score at t-1
    specific = specific_vol * (ic * lagged + np.sqrt(1 - ic**2) * rng.normal(size=(n_days, n_assets)))
    returns = pd.DataFrame(factor_returns @ exposures.T + specific, index=dates, columns=assets)
    features = {f"x{j}": pd.DataFrame(score + ar1(0.9), index=dates, columns=assets) for j in range(3)}  # noisy views

    prices = 100.0 * (1.0 + returns).cumprod()
    volume = pd.DataFrame(rng.uniform(2e7, 2e8, n_assets) * rng.lognormal(0.0, 0.3, (n_days, n_assets)), index=dates, columns=assets)
    membership = pd.DataFrame({"asset": assets, "start": dates[0], "end": pd.NaT})
    for asset in assets[:5]:  # five names delist in the second half
        last = dates[int(rng.integers(n_days // 2, n_days - 50))]
        prices.loc[prices.index > last, asset] = np.nan
        membership.loc[membership["asset"] == asset, "end"] = last + pd.Timedelta(days=1)
    return dict(dates=dates, assets=assets, returns=returns, prices=prices, volume=volume,
                features=features, membership=membership, specific_vol=specific_vol)


def gate_01(world: dict) -> bool:
    closes = world["prices"].stack().rename("value").reset_index()
    closes.columns = ["event_date", "asset", "value"]
    closes["field"], closes["known_at"] = "close", closes["event_date"] + pd.Timedelta(hours=22)
    # Quarterly fundamentals arrive 45 days late and are restated once, 90 days after that.
    quarter_ends = world["dates"][::63]
    first = pd.DataFrame([(a, "book_value", q, q + pd.Timedelta(days=45), 10.0 + i) for i, a in enumerate(world["assets"]) for q in quarter_ends],
                         columns=["asset", "field", "event_date", "known_at", "value"])
    restated = first.assign(known_at=first["known_at"] + pd.Timedelta(days=90), value=first["value"] * 1.02)
    facts = pd.concat([closes, first, restated], ignore_index=True)[list(pit.FACT_COLUMNS)]
    probes = [world["dates"][i] for i in (120, 400, 700)]
    recorded = {d: pit.digest(pit.asof(facts[facts["known_at"] <= d], d)) for d in probes}  # as stored on the day
    return report("01 Data store - any past day rebuilds exactly, universe included",
                  pit.gate_data_store(facts, world["membership"], probes, recorded))


def reversal(prices: pd.DataFrame, volume: pd.DataFrame) -> bt.Decide:
    def decide(history: pd.DataFrame) -> pd.Series:
        if len(history) < 6:
            return pd.Series(0.0, index=history.columns)
        move = history.iloc[-1] / history.iloc[-6] - 1.0
        centered = -(move - move.mean())
        return (centered / centered.abs().sum()).fillna(0.0)
    return decide


def leaky(prices: pd.DataFrame, volume: pd.DataFrame) -> bt.Decide:
    average = prices.mean()  # full-sample mean: this is look-ahead
    def decide(history: pd.DataFrame) -> pd.Series:
        centered = -(history.iloc[-1] / average - 1.0)
        centered = centered - centered.mean()
        return (centered / centered.abs().sum()).fillna(0.0)
    return decide


def gate_02(world: dict) -> bool:
    prices, volume = world["prices"].iloc[:400], world["volume"].iloc[:400]
    ok = report("02 Backtester - raw data in, the same result out, every time", bt.gate_backtester(prices, volume, reversal))
    control = bt.gate_backtester(prices, volume, leaky)
    caught = not next(c for c in control if c.name.startswith("changing the future")).passed
    print(f"  [{'PASS' if caught else 'FAIL'}] negative control: a full-sample feature is caught as look-ahead")
    return ok and caught


def gate_03(world: dict) -> tuple[bool, rm.FactorModel]:
    returns = world["returns"].to_numpy()
    rng = np.random.default_rng(1)
    books = rng.normal(size=(20, returns.shape[1]))
    books = np.vstack([books / np.abs(books).sum(axis=1, keepdims=True), np.full(returns.shape[1], 1.0 / returns.shape[1])])
    factor, full = rm.n_parameters(3000, 60)
    print(f"\n  factor model for 3,000 stocks and 60 factors: {factor:,} numbers instead of {full:,}")
    ok = report("03 Risk model - predicted volatility tracks realized volatility", rm.gate_risk_model(returns, books, n_factors=4))
    return ok, rm.fit_pca_model(returns[-251:-1], 4)  # the last day is traded in gate 06, so it stays out of the fit


def ridge_forecast(world: dict, train: np.ndarray, test: np.ndarray, penalty: float = 10.0) -> pd.DataFrame:
    """Fit on the training dates, forecast the test dates. Target is the next day's return."""
    forward = world["returns"].shift(-1)
    stack = lambda rows: np.column_stack([f.iloc[rows].to_numpy().ravel() for f in world["features"].values()])
    x, y = stack(train), forward.iloc[train].to_numpy().ravel()
    keep = np.isfinite(y)
    x, y = x[keep], y[keep]
    beta = np.linalg.solve(x.T @ x + penalty * np.eye(x.shape[1]), x.T @ y)
    shape = (len(test), len(world["assets"]))
    return pd.DataFrame((stack(test) @ beta).reshape(shape), index=world["dates"][test], columns=world["assets"])


def gate_04(world: dict) -> tuple[bool, pd.DataFrame]:
    n, forward = len(world["dates"]), world["returns"].shift(-1)
    holdout_start = int(n * 0.75)
    for train, test in sg.purged_walk_forward(holdout_start, n_splits=4, horizon=1, embargo=1):
        ridge_forecast(world, train, test)  # research happens here, on the first 75% only
    train = np.arange(0, holdout_start - 2)  # purge the label overlap before the holdout
    test = np.arange(holdout_start, n - 1)
    forecast = ridge_forecast(world, train, test)
    realized = forward.iloc[test]
    holdout = sg.long_short_returns(forecast, realized, cost_bps=3.0)
    ok = report("04 Signals - edge survives costs on data the model never saw",
                sg.gate_signal(holdout, sg.rank_ic(forecast, realized), n_trials=5))
    return ok, forecast


def gate_05(world: dict, model: rm.FactorModel, forecast: pd.DataFrame) -> tuple[bool, np.ndarray]:
    z = forecast.iloc[-1]
    z = ((z - z.mean()) / z.std()).to_numpy()
    mu = 0.03 * world["specific_vol"] * z  # alpha = IC x specific vol x score
    w0 = np.zeros(len(mu))
    daily = lambda annual: annual / np.sqrt(252)
    ok = report("05 Optimizer - risk and turnover stay inside their limits",
                opt.gate_optimizer(mu, model, w0, risk_aversion=10.0, cost=5e-4, vol_limit=daily(0.10), turnover_limit=1.0))
    target = opt.optimize(mu, model, w0, 10.0, 5e-4, vol_limit=daily(0.10), turnover_limit=1.0, max_weight=0.05)
    k = opt.position_scale(0.10, 0.08)
    print(f"  position scale: target 10% / forecast 8% -> k = {k:.2f}")
    return ok, target


def gate_06(world: dict, target: np.ndarray) -> tuple[bool, ex.OrderManager, dict]:
    capital, cost = 10_000_000.0, bt.CostModel()
    limits = ex.Limits(max_order_notional=600_000, max_position_notional=600_000, max_gross_notional=2 * capital)
    manager, broker = ex.OrderManager(limits, capital), ex.PaperBroker(cost, seed=3)
    day, prev = world["dates"][-1], world["dates"][-2]
    price, close = world["prices"].loc[day], world["prices"].loc[prev]
    vol = world["returns"].iloc[-21:-1].std()
    marks = price.dropna().to_dict()
    rows, estimate_dollars, notional = [], 0.0, 0.0
    for i, asset in enumerate(world["assets"]):
        if not np.isfinite(price[asset]) or abs(target[i]) < 1e-6:
            continue
        shares_volume = world["volume"].loc[day, asset] / price[asset]
        order = ex.Order(f"{day:%Y%m%d}-{asset}", asset, target[i] * capital / price[asset])
        # Orders trade in the closing auction of `day`: the decision used data up to `prev`.
        if manager.submit(order, f"{day:%Y-%m-%d}T20:55:00", price[asset], close[asset], shares_volume, marks):
            continue
        quantity, fill_price, fee = broker.execute(order, price[asset], shares_volume, vol[asset])
        manager.on_fill(order.order_id, quantity, fill_price, fee, f"{day:%Y-%m-%d}T21:00:00")
        rows.append((asset, quantity, price[asset], fill_price, fee))
        dollars = pd.Series([quantity * price[asset]])
        bps = cost.cost_bps(dollars, pd.Series([world["volume"].loc[day, asset]]), pd.Series([vol[asset]]))
        estimate_dollars += abs(quantity) * price[asset] * float(bps.iloc[0]) / 1e4
        notional += abs(quantity) * price[asset]
    fills = pd.DataFrame(rows, columns=["asset", "quantity", "arrival", "price", "fee"])
    liquid = world["assets"][-1]
    probe = dict(asset=liquid, ref_price=price[liquid], last_close=close[liquid], adv_shares=world["volume"].loc[day, liquid] / price[liquid], marks=marks)
    estimate_bps = estimate_dollars / notional * 1e4 if notional > 0 else 0.0  # no fills: the cost check fails, it does not crash
    ok = report("06 Execution - paper fills match the backtest's cost estimate",
                ex.gate_execution(manager, fills, estimate_bps, probe))
    return ok, manager, marks


def gate_ops(world: dict, manager: ex.OrderManager, marks: dict, model: rm.FactorModel) -> bool:
    nav = manager.book.cash + sum(q * marks[a] for a, q in manager.book.positions.items())
    weights = np.array([manager.book.positions.get(a, 0.0) * marks.get(a, 0.0) / nav for a in world["assets"]])
    broker_statement = dict(manager.book.positions)  # in production this comes from the broker, not from you
    day_returns = world["returns"].iloc[-1].to_numpy()
    return report("Operations - books reconcile and P&L attribution adds up",
                  ops.gate_operations(manager.book.positions, broker_statement, weights, day_returns, model, cost=0.0002))


def main() -> int:
    world = make_world()
    results = [gate_01(world), gate_02(world)]
    ok3, model = gate_03(world)
    ok4, forecast = gate_04(world)
    ok5, target = gate_05(world, model, forecast)
    ok6, manager, marks = gate_06(world, target)
    results += [ok3, ok4, ok5, ok6, gate_ops(world, manager, marks, model)]
    print(f"\n{sum(results)} of {len(results)} gates passed on synthetic data")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
