---
name: quantitative-finance
description: Use when working on one quantitative finance or systematic trading problem - designing or checking a backtest, testing a signal or alpha idea, time-series statistics (stationarity, cointegration, half-life, GARCH), factor regressions, portfolio construction (mean-variance, risk parity, Black-Litterman), risk (VaR, expected shortfall, drawdown), position sizing and Kelly, execution and transaction costs, market making (Avellaneda-Stoikov, adverse selection, inventory), options (Black-Scholes, Greeks, implied volatility, delta hedging), Kalman filters and regime models, causal checks on a signal, choosing an open-source trading library or data source, or planning what to study for a quant goal. Triggers - pairs trading, momentum, mean reversion, walk-forward, overfitting, look-ahead, slippage, order book, "is this result real", "which backtester should I use", "what should I read to build X". For assembling a whole fund platform in build order, use hedge-fund-blueprint.
---

# Quantitative Finance

Results in this field are wrong by default, and every common mistake errs in the
flattering direction: look-ahead, survivorship, missing costs and picking the best
of many tries all raise the Sharpe ratio. So the working stance is the reverse of
most engineering: a good result is a bug report until it has been explained.

State every result as net of costs, out of sample, on point-in-time data. When one
of those three does not hold, say which, next to the number.

## Five questions before trusting a result

Ask them in this order; the early ones invalidate everything after them.

| # | Question | Typical failure | Check |
|---|---|---|---|
| 1 | Could each input have been known when the trade was placed? | signal and return on the same bar; restated fundamentals; full-sample scaling | lag everything; scramble the future and confirm the past does not move |
| 2 | Is the universe the one that existed then? | today's index members applied to history | include delisted names with their final returns |
| 3 | What did trading cost? | zero cost, or commission only | spread + impact + commission, plus borrow and financing for shorts and leverage |
| 4 | How many versions were tried? | best of 50 variants reported as the result | count trials, apply a deflated Sharpe, keep one untouched holdout |
| 5 | How much independent evidence is there? | overlapping returns counted as separate; one regime | t-stat = Sharpe x sqrt(years); compare sub-periods |

## Conventions

| Topic | Default | Why |
|---|---|---|
| Returns | simple returns across assets, log returns across time | portfolio return is a weighted sum of simple returns; log returns add over time |
| Sharpe | arithmetic mean over standard deviation, times sqrt(periods) | using the compounded return in the numerator understates it and mixes definitions |
| Excess return | subtract the cash rate from any return that includes interest on cash or collateral; trading P&L of a dollar-neutral book that excludes that interest is already an excess return | interest earned on collateral is not skill |
| Annualizing | sqrt(252) only when daily returns are close to uncorrelated | autocorrelation makes sqrt-time scaling wrong in either direction |
| Execution | a signal from the close of day t trades no earlier than the next bar | same-bar fills are the most common look-ahead |
| Volatility | exponentially weighted, short half-life for variance | volatility clusters; flat windows react late |

## Numbers worth knowing

| Quantity | Rule | Use |
|---|---|---|
| Significance of a Sharpe | t = Sharpe x sqrt(years) | a Sharpe of 1 needs about 4 years to reach t = 2 |
| Best of N random tries | expected max Sharpe is about 2.2 standard errors at N = 50 and 2.5 at N = 100 | 50 tries on 2 years of data gives about 1.5 by luck alone |
| Fundamental law | IR is about IC x sqrt(breadth) | small edge, many independent bets |
| Score to forecast | alpha = IC x volatility x z-score | puts signals and costs in the same units |
| Half-life | -ln 2 / ln(1 + b), b from regressing the change on the lagged level | holding period for a mean-reverting spread |
| Kelly | f = mu / sigma^2, then trade a quarter to a half of it | mu is estimated, and full Kelly on an overestimate is ruinous |
| Volatility target | weight = target vol / forecast vol, capped | keeps risk steady through regimes |
| Impact | cost is about Y x daily vol x sqrt(order / daily volume) | doubling size raises cost per share by about 41% |
| Pairs screening | 100 stocks make 4,950 pairs; 5% of them pass a cointegration test by chance | require an economic link and out-of-sample stability |

## Mistakes that keep recurring

```python
# Same-bar execution: the weight uses the close it is about to earn
pnl = (weights * returns).sum(axis=1)             # wrong
pnl = (weights.shift(1) * returns).sum(axis=1)    # needs a fill at the close of t; shift(2) if the signal uses that close

# Full-sample scaling: every row sees the future mean and std
z = (x - x.mean()) / x.std()                                          # wrong
z = (x - x.expanding(60).mean()) / x.expanding(60).std()              # only the past

# Costs: turnover must be charged on the positions actually held
net = gross - held.diff().abs().sum(axis=1) * cost_bps / 1e4

# Max-Sharpe on sample means is an error maximizer: it buys whatever was luckiest.
# Use forecasts shrunk toward zero or implied returns, and a shrunk or factor covariance.
```

## References

Read the one that matches the task. The method files have working code.

| File | Covers |
|---|---|
| `references/backtesting.md` | weight-based backtest with delay, drift-aware turnover and costs, walk-forward splits, performance metrics, Sharpe haircut for multiple trials |
| `references/statistics.md` | stationarity, cointegration and pairs, half-life, GARCH volatility, factor regressions with robust errors |
| `references/portfolio-and-risk.md` | covariance shrinkage, mean-variance with constraints, risk parity, Black-Litterman, VaR and expected shortfall, Kelly sizing |
| `references/execution.md` | implementation shortfall, impact model, TWAP and VWAP schedules, order book measures, transaction cost analysis |
| `references/market-making.md` | spread decomposition, markouts, Avellaneda-Stoikov quotes, a simulator to compare quoting rules, what the model omits |
| `references/volatility-and-options.md` | volatility estimators, Black-Scholes price and Greeks, implied volatility, parity checks, binomial tree, what delta hedging earns |
| `references/filters-and-regimes.md` | Kalman filter for a moving hedge ratio, regime models and the smoothed-probability trap, causal checks for a signal |
| `references/reading-plans.md` | what to learn in what order for 30 goals, with free books from the hft.md shelf |
| `references/open-source-stack.md` | which open-source engine, backtester, data source or broker client to use for a job, adoption rules, and a catalog of about 195 projects |

## Learning and tooling requests

When the user asks what to study, start from `references/reading-plans.md`: find
the goal, check which steps of the core sequence they can already explain, and
teach from the first gap with a small coded example. When the user asks which
library to use, start from `references/open-source-stack.md`, apply its adoption
rules, and verify the project's current licence and activity before recommending
it; that file records a directory listing, not an audit.

## Related skills

- `hedge-fund-blueprint`: the whole platform in build order, with a gate per build.
- `senior-quantitative-researcher`, `senior-quantitative-developer`,
  `senior-systematic-trader`, `senior-quantitative-trader`: role playbooks.
- `machine-learning`: model training and evaluation; the leakage rules there apply
  twice over to financial data.

Nothing here is investment advice. These are methods for testing ideas honestly.
