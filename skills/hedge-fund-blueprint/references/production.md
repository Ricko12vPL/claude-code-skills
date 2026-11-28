# Production layer: what to trade

Read this when working on the signal blend, the risk model (Build 03), the
optimizer (Build 05), risk checks or execution (Build 06).

Contents: signal blend, risk model, optimizer, position scale, risk checks,
execution, the gates.

## Signal blend: one forecast

The optimizer takes one expected return per asset. The blend produces it from the
approved signals, each already expressed in return units over the same horizon.

- Start with an equal-weight average of z-scored signals. It is hard to beat and
  cannot overfit.
- Next, weight by out-of-sample IC adjusted for correlation: weights proportional
  to `C^-1 IC`, where `C` is the correlation of the signals' forecasts. Shrink the
  result halfway toward equal weight; estimated ICs are noisy.
- Fit blend weights only on out-of-sample forecasts. Fitting on in-sample
  forecasts rewards whichever signal overfits most.
- Two signals with correlation 0.9 are close to one signal. Count breadth honestly.

## Risk model (Build 03): Sigma = B F B^T + D

| Symbol | Meaning | Shape for 3,000 stocks, 60 factors |
|---|---|---|
| `B` | each stock's exposure to each factor | 3,000 x 60 |
| `F` | covariance of factor returns | 60 x 60 |
| `D` | stock-specific variance | 3,000 |

That is 184,830 numbers to estimate instead of the 4,501,500 in a full covariance
matrix. With about 750 days of history a full matrix cannot even be inverted, and
an optimizer fed a noisy matrix loads up on whatever it mis-measured as safe.

Two ways to get factors:

| Kind | How | Use when |
|---|---|---|
| Statistical (PCA) | top principal components of returns | starting out; no extra data needed |
| Style and industry | cross-sectional regression of returns on known exposures (size, value, momentum, volatility, sector) | you need to name, limit and attribute the bets |

Estimation details that matter once the basic model works: exponential weighting
with a shorter half-life for variances than for correlations, shrinkage of
specific variances toward their cross-sectional mean, and a correction for serial
correlation when using daily data for a monthly horizon.

Never form the dense matrix in production. Compute risk as
`||F^(1/2) B^T w||^2 + sum(D w^2)`; `FactorModel.risk_root()` gives the factor part.

The same model object serves the optimizer, the pre-trade risk checks and the
attribution. Three different risk numbers for one book is a common and avoidable mess.

## Optimizer (Build 05)

```
w* = argmax_w   mu'w  -  (lambda/2) w' Sigma w  -  kappa' |w - w0|
```

- `mu` is the blended forecast, `Sigma` the risk model, `lambda` the risk appetite,
  `kappa` the cost per unit traded, `w0` the current book.
- All three terms must be in the same units over the same horizon. A one-day
  forecast compared with a full round-trip cost will never trade; either forecast
  over the expected holding period or amortize the cost over it.
- The L1 cost term creates a no-trade zone. A position moves only when the change
  in its forecast exceeds its cost. Quadratic cost terms do not do this: they
  shrink trades but still make thousands of tiny ones.
- Put hard limits in as constraints: gross and net exposure, position size, factor
  exposure, turnover, predicted volatility. Limits enforced only by penalty terms
  get traded away on the day the forecasts are extreme, which is the day they matter.
- Decide in advance what happens when the solve fails or is infeasible: keep the
  current book and alert. Never send a partial solution.

Start with cvxpy and an open solver. Move to MOSEK or Gurobi when solve time at
your universe size becomes the bottleneck, or when you need integer constraints
such as round lots or a maximum number of names.

`scripts/optimizer.py` implements the problem in factor form with these constraints.

## Position scale

```
k = sigma_target / sigma_predicted
```

Scale the whole book to a volatility target. Aiming for 10% with a book the risk
model puts at 8% gives k = 1.25, and every position grows by a quarter. Cap `k`:
a model that suddenly reads low risk is more often wrong than the market is calm.

Scaling after the optimizer can push a position past its cap or the book past its
turnover limit. Either put the volatility target inside the optimizer (as a limit,
with risk aversion set to reach it), or clip `k` so that every hard limit still
holds after scaling, and re-run the limits on the scaled book.

## Risk checks: pre-trade limits

Independent of the optimizer, run on every order, by code that does not share the
optimizer's bugs:

- order notional and share of average daily volume (catches fat-finger sizes)
- resulting position, gross and net exposure
- price collar against the last close (catches bad reference prices)
- restricted list
- duplicate order id
- kill switch that blocks everything and is tested regularly

A rejected order is logged with its reasons. Compliance rules (restricted names,
ownership thresholds, short-sale rules) belong here too and come from the fund's
compliance officer, not from the model.

## Execution (Build 06)

Order lifecycle: `new -> accepted -> partially filled -> filled`, or `rejected`,
or `canceled`. Enforce the transitions; an order that jumps from filled back to
open is a bug that costs money.

- Give every order an id generated before sending, so a retry after a timeout
  cannot become a second order.
- Algos work a parent order into child orders: TWAP and VWAP follow a schedule,
  participation tracks volume, implementation-shortfall algos trade off impact
  against the risk of waiting. Start with the broker's algos.
- Start on a broker API with a paper account. Move to an in-house OMS speaking FIX
  to several brokers when you need control over routing, or broker redundancy.
- Feed realized costs back into the backtester's cost model. Build 06 is done when
  the two agree, which closes the loop between research and production.

`scripts/execution.py` has the order states, pre-trade checks, a hash-chained
event log with replay, and a paper broker.

## The gates

```python
from risk_model import gate_risk_model      # predicted volatility tracks realized
from optimizer import gate_optimizer        # risk and turnover stay inside limits
from execution import gate_execution        # paper fills match the backtest's cost estimate
```

The risk model gate reports a bias statistic: the standard deviation of realized
return divided by predicted volatility, out of sample. 1.0 is perfect. Run it on
random books, on the equal-weight book and, above all, on the optimizer's own
output, because optimized books are where risk models under-predict.
