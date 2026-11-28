"""Build 03 - factor risk model: Sigma = B F B^T + D.

B  exposures of each asset to each factor            (n_assets x n_factors)
F  covariance of the factor returns                  (n_factors x n_factors)
D  stock-specific variance, one number per asset     (n_assets,)

The full covariance matrix is never built. Portfolio variance is computed in
factor space, which is what makes 3,000 stocks tractable: 184,830 numbers to
estimate instead of 4,501,500.

fit_pca_model is the "start with" version (statistical factors). Swap in style
and industry factors with a cross-sectional regression when you need named
exposures; the FactorModel container and the gate stay the same.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gates import Check


@dataclass(frozen=True)
class FactorModel:
    B: np.ndarray
    F: np.ndarray
    D: np.ndarray

    def exposures(self, weights: np.ndarray) -> np.ndarray:
        return self.B.T @ weights

    def variance(self, weights: np.ndarray) -> float:
        x = self.exposures(weights)
        return float(x @ self.F @ x + np.sum(self.D * weights * weights))

    def vol(self, weights: np.ndarray) -> float:
        return float(np.sqrt(self.variance(weights)))

    def risk_root(self) -> np.ndarray:
        """R with ||R w||^2 equal to the factor variance. Hand it to the optimizer."""
        chol = np.linalg.cholesky(self.F + 1e-14 * np.eye(len(self.F)))
        return chol.T @ self.B.T

    def cov(self) -> np.ndarray:
        """Dense covariance. For tests and small universes only."""
        return self.B @ self.F @ self.B.T + np.diag(self.D)


def n_parameters(n_assets: int, n_factors: int) -> tuple[int, int]:
    """(numbers a factor model estimates, numbers a full covariance matrix estimates)."""
    factor = n_assets * n_factors + n_factors * (n_factors + 1) // 2 + n_assets
    return factor, n_assets * (n_assets + 1) // 2


def fit_pca_model(returns: np.ndarray, n_factors: int) -> FactorModel:
    """Statistical factor model from a (days x assets) return window with no NaN."""
    centered = returns - returns.mean(axis=0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    B = vt[:n_factors].T
    factor_returns = centered @ B
    F = np.atleast_2d(np.cov(factor_returns, rowvar=False))
    residual = centered - factor_returns @ B.T
    dof = max(len(returns) - n_factors - 1, 1)
    D = np.maximum((residual**2).sum(axis=0) / dof, 1e-10)
    return FactorModel(B=B, F=F, D=D)


def bias_statistics(
    returns: np.ndarray, portfolios: np.ndarray, n_factors: int, window: int = 250, refit_every: int = 20
) -> np.ndarray:
    """Out-of-sample std of (realized return / predicted vol), one value per test portfolio.

    1.0 means predicted volatility tracks realized volatility. Below 1 the model
    is too cautious, above 1 it under-predicts risk.
    """
    z_scores, model = [], None
    for t in range(window, len(returns)):
        if model is None or (t - window) % refit_every == 0:
            model = fit_pca_model(returns[t - window : t], n_factors)
        predicted = np.array([model.vol(w) for w in portfolios])
        z_scores.append((portfolios @ returns[t]) / predicted)
    return np.std(np.array(z_scores), axis=0, ddof=1)


def gate_risk_model(
    returns: np.ndarray, portfolios: np.ndarray, n_factors: int, window: int = 250, tolerance: float = 0.2
) -> list[Check]:
    """Done when predicted volatility tracks realized volatility."""
    bias = bias_statistics(returns, portfolios, n_factors, window)
    median, worst = float(np.median(bias)), float(bias[np.argmax(np.abs(bias - 1.0))])
    return [
        Check("median bias statistic is close to 1", abs(median - 1.0) <= tolerance, f"median {median:.2f} over {len(bias)} portfolios"),
        Check("no test portfolio is badly mis-predicted", abs(worst - 1.0) <= 2 * tolerance, f"worst {worst:.2f}"),
    ]
