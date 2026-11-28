# Portfolio construction and risk

Contents: covariance estimation, mean-variance with constraints, risk parity,
Black-Litterman, VaR and expected shortfall, Kelly sizing.

## Covariance estimation

The sample covariance of N assets from T days is unusable for optimization once N
is a meaningful fraction of T: its smallest eigenvalues are far too small, and an
optimizer puts the most weight exactly there.

```python
import cvxpy as cp
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

def shrunk_covariance(returns: pd.DataFrame) -> pd.DataFrame:
    cov = LedoitWolf().fit(returns.dropna().to_numpy()).covariance_
    return pd.DataFrame(cov, index=returns.columns, columns=returns.columns)
```

Ledoit-Wolf shrinkage is the right default up to a few hundred assets. Beyond that
use a factor model (`Sigma = B F B' + D`); see the `hedge-fund-blueprint` skill.

## Mean-variance with constraints

```python
def mean_variance(mu: np.ndarray, cov: np.ndarray, risk_aversion: float = 5.0,
                  long_only: bool = True, max_weight: float = 0.10) -> np.ndarray:
    w = cp.Variable(len(mu))
    constraints = [cp.sum(w) == 1, cp.abs(w) <= max_weight]
    if long_only:
        constraints.append(w >= 0)
    objective = cp.Maximize(mu @ w - risk_aversion / 2 * cp.quad_form(w, cp.psd_wrap(cov)))
    problem = cp.Problem(objective, constraints)
    problem.solve()
    if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):    # e.g. 9 assets cannot sum to 1 under a 10% cap
        raise ValueError(f"no portfolio satisfies the constraints: {problem.status}")
    return w.value
```

- Do not feed it historical mean returns. Their estimation error is larger than
  the differences between assets, so the output is a ranking of past luck.
  Use forecasts in the form `IC x volatility x score`, or implied returns (below).
- Maximizing mean minus variance with a risk-aversion parameter is a convex
  problem. Maximizing the Sharpe ratio directly is not, and general-purpose
  solvers such as SLSQP can stop at a poor answer without saying so.
- Position limits are the cheapest protection against a bad input.

## Risk parity

Each asset contributes the same share of portfolio risk. The convex formulation
below has a unique solution and needs no starting guess.

```python
def risk_parity(cov: np.ndarray) -> np.ndarray:
    n = len(cov)
    y = cp.Variable(n, pos=True)
    cp.Problem(cp.Minimize(0.5 * cp.quad_form(y, cp.psd_wrap(cov)) - cp.sum(cp.log(y)) / n)).solve()
    return y.value / y.value.sum()

def risk_contributions(weights: np.ndarray, cov: np.ndarray) -> np.ndarray:
    marginal = cov @ weights
    return weights * marginal / (weights @ marginal)   # sums to 1
```

Risk parity uses no return forecasts, which is its strength and its limit: it is a
sensible default allocation across asset classes, and it says nothing about which
assets are attractive.

## Black-Litterman

Start from the returns that would make the market portfolio optimal, then tilt
them toward your views in proportion to your confidence.

```python
def black_litterman(cov: np.ndarray, market_weights: np.ndarray, P: np.ndarray, q: np.ndarray,
                    risk_aversion: float = 2.5, tau: float = 0.05) -> np.ndarray:
    """P: one row per view (weights on assets). q: the view returns. Returns posterior mean."""
    implied = risk_aversion * cov @ market_weights
    scaled = tau * cov
    omega = np.diag(np.diag(P @ scaled @ P.T))         # view uncertainty proportional to its variance
    gain = scaled @ P.T @ np.linalg.inv(P @ scaled @ P.T + omega)
    return implied + gain @ (q - P @ implied)
```

With no views (or views equal to what the market implies) the result is the
implied return vector, so an optimizer with the same risk aversion and no binding
constraints hands back the market portfolio. That is the point: the portfolio moves away from the benchmark only as far as the views
justify.

## VaR and expected shortfall

```python
def var_es(returns: pd.Series, level: float = 0.99) -> tuple[float, float]:
    """Historical one-period VaR and expected shortfall, as positive loss fractions."""
    losses = -returns.dropna()
    var = losses.quantile(level)
    return float(var), float(losses[losses >= var].mean())
```

- VaR is the loss exceeded on (1 - level) of days. It says nothing about how bad
  those days are. Expected shortfall is the average of them and is the number to
  set limits on.
- Scaling a one-day figure by sqrt(days) assumes independent, identically
  distributed returns. For anything with volatility clustering or illiquid
  positions it understates multi-day risk.
- A historical window with no crisis in it produces a comfortable number.
  Add stress scenarios: replay the worst historical episodes on today's book.

## Kelly sizing

For one bet with expected excess return `mu` and variance `sigma^2`, the
growth-optimal fraction of capital is `mu / sigma^2`. For several, it is
`inverse(cov) @ mu`.

Full Kelly assumes `mu` is known. It is estimated, usually too high, and betting
full Kelly on twice the true edge has zero expected growth. Trade a quarter to a
half of the estimate, and cap leverage separately. At full Kelly the chance of
halving capital at some point is 50%; at half Kelly it is 12.5%.
