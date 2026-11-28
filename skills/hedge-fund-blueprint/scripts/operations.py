"""Operations layer - what happened: reconciliation and P&L attribution.

Reconcile every morning before trading: the internal book against the broker
and, independently, against the fund administrator. Attribute every day's P&L
into factor bets, stock-specific alpha and costs, then feed that back into the
idea queue.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from gates import Check
from risk_model import FactorModel


def reconcile(internal: Mapping[str, float], external: Mapping[str, float], tolerance: float = 1e-6) -> pd.DataFrame:
    """Breaks between two position (or cash) records. An empty frame means they agree."""
    assets = sorted(set(internal) | set(external))
    table = pd.DataFrame(
        {"internal": [internal.get(a, 0.0) for a in assets], "external": [external.get(a, 0.0) for a in assets]},
        index=pd.Index(assets, name="asset"),
    )
    table["difference"] = table["internal"] - table["external"]
    broken = ~np.isfinite(table["difference"]) | (table["difference"].abs() > tolerance)  # a NaN balance is a break
    return table[broken]


def attribute_pnl(weights: np.ndarray, returns: np.ndarray, model: FactorModel, cost: float = 0.0) -> dict[str, float]:
    """Split one day's return into factor bets, stock-specific alpha and costs.

    weights are the start-of-day weights, returns that day's asset returns, cost
    the day's trading cost as a fraction of NAV. The parts sum to the total.
    """
    precision = 1.0 / model.D
    lhs = model.B.T @ (precision[:, None] * model.B)
    factor_returns = np.linalg.solve(lhs, model.B.T @ (precision * returns))  # cross-sectional GLS
    factor_part = model.exposures(weights) * factor_returns
    specific = float(weights @ (returns - model.B @ factor_returns))
    parts = {f"factor_{k}": float(v) for k, v in enumerate(factor_part)}
    parts.update(factors=float(factor_part.sum()), alpha=specific, costs=-float(cost))
    parts["total"] = parts["factors"] + parts["alpha"] + parts["costs"]
    return parts


def gate_operations(
    internal: Mapping[str, float], broker: Mapping[str, float],
    weights: np.ndarray, returns: np.ndarray, model: FactorModel, cost: float,
) -> list[Check]:
    """Books match the broker, a planted break is caught, and attribution adds up."""
    breaks = reconcile(internal, broker)
    asset = next(iter(internal), "PROBE")  # an all-cash book still gets a planted break
    planted = reconcile(internal, {**broker, asset: broker.get(asset, 0.0) + 100.0})
    parts = attribute_pnl(weights, returns, model, cost)
    direct = float(weights @ returns) - cost
    return [
        Check("internal book matches the broker", breaks.empty, f"{len(breaks)} breaks"),
        Check("a planted 100-share break is detected", list(planted.index) == [asset]),
        Check("factor + alpha + cost parts sum to the day's return", abs(parts["total"] - direct) < 1e-12, f"total {direct:.6%}"),
    ]
