"""Build 05 - portfolio optimizer and position scale.

    w* = argmax_w  mu'w - (lambda/2) w' Sigma w - kappa' |w - w0|

mu      blended forecast per asset, in return units over the trading horizon
Sigma   the factor risk model (used in factor form, never as a dense matrix)
lambda  risk appetite: higher means a smaller book for the same forecast
kappa   cost per unit of weight traded, in the same return units as mu
w0      the book you hold now

The L1 cost term is what creates a no-trade zone: a position changes only when
its forecast pays for the cost of trading it.
"""
from __future__ import annotations

import cvxpy as cp
import numpy as np

from gates import Check
from risk_model import FactorModel


def optimize(
    mu: np.ndarray,
    model: FactorModel,
    w0: np.ndarray,
    risk_aversion: float,
    cost: np.ndarray | float,
    *,
    max_weight: float | None = None,
    gross_limit: float | None = None,
    dollar_neutral: bool = False,
    turnover_limit: float | None = None,
    vol_limit: float | None = None,
    max_factor_exposure: float | None = None,
) -> np.ndarray:
    """Target weights. Every limit is a hard constraint, so the result is safe to send to risk checks."""
    n = len(mu)
    w = cp.Variable(n)
    trade = w - w0
    variance = cp.sum_squares(model.risk_root() @ w) + cp.sum_squares(cp.multiply(np.sqrt(model.D), w))
    kappa = np.broadcast_to(np.asarray(cost, dtype=float), (n,))
    objective = mu @ w - risk_aversion / 2 * variance - cp.norm1(cp.multiply(kappa, trade))

    constraints = []
    if max_weight is not None:
        constraints.append(cp.abs(w) <= max_weight)
    if gross_limit is not None:
        constraints.append(cp.norm1(w) <= gross_limit)
    if dollar_neutral:
        constraints.append(cp.sum(w) == 0)
    if turnover_limit is not None:
        constraints.append(cp.norm1(trade) <= turnover_limit)
    if vol_limit is not None:
        constraints.append(variance <= vol_limit**2)
    if max_factor_exposure is not None:
        constraints.append(cp.abs(model.B.T @ w) <= max_factor_exposure)

    problem = cp.Problem(cp.Maximize(objective), constraints)
    problem.solve(solver=cp.CLARABEL)
    if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        raise RuntimeError(f"optimizer did not converge: {problem.status}. Keep the current book and alert.")
    return np.asarray(w.value)


def position_scale(target_vol: float, predicted_vol: float, max_scale: float = 2.0) -> float:
    """k = sigma_target / sigma_predicted. Target 10%, forecast 8% gives 1.25."""
    if predicted_vol <= 0:
        return 0.0
    return float(min(target_vol / predicted_vol, max_scale))


def gate_optimizer(
    mu: np.ndarray, model: FactorModel, w0: np.ndarray, risk_aversion: float, cost: float,
    vol_limit: float, turnover_limit: float, tol: float = 1e-4,
) -> list[Check]:
    """Done when risk and turnover stay inside their limits."""
    w = optimize(mu, model, w0, risk_aversion, cost, vol_limit=vol_limit, turnover_limit=turnover_limit)
    vol, turnover = model.vol(w), float(np.abs(w - w0).sum())
    checks = [
        Check("predicted volatility is inside its limit", vol <= vol_limit * (1 + tol), f"{vol:.4%} vs limit {vol_limit:.4%}"),
        Check("turnover is inside its limit", turnover <= turnover_limit * (1 + tol), f"{turnover:.3f} vs limit {turnover_limit:.3f}"),
    ]

    # No-trade zone. At mu_hold the current book is exactly optimal without costs, so a
    # forecast change smaller than the cost must leave the book alone and a larger one must not.
    mu_hold = risk_aversion * (model.B @ (model.F @ (model.B.T @ w0)) + model.D * w0)
    small = optimize(mu_hold + 0.5 * cost, model, w0, risk_aversion, cost)
    large = optimize(mu_hold + 3.0 * cost, model, w0, risk_aversion, cost)
    quiet, active = float(np.abs(small - w0).max()), float(np.abs(large - w0).max())
    checks.append(Check("a forecast that does not pay for its cost causes no trade", quiet < 1e-5, f"largest trade {quiet:.2e}"))
    checks.append(Check("a forecast that pays for its cost does trade", active > 1e-4, f"largest trade {active:.2e}"))
    return checks
