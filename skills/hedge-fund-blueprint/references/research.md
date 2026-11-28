# Research layer: what works

Read this when working on the idea queue, features, the backtester (Build 02) or
signals (Build 04).

Contents: idea queue, feature pipeline, backtester, what a signal is, validation
protocol, signal library, model choice, the gates.

## Idea queue

Research time is the scarce resource, so ideas are ranked before they are tested.
One entry per idea:

| Field | Why it is recorded |
|---|---|
| Hypothesis and who is on the other side | an effect with no reason to exist rarely survives |
| Data needed, and whether it is point-in-time | decides the cost of the test |
| Expected horizon, IC and capacity | decides the size of the prize |
| Effort to test | value divided by effort is the rank |
| Every variant tried, with result | the count feeds the deflated Sharpe |

Operations feeds this queue: attribution shows which signals earn and which decay,
and that evidence, more than intuition, sets the order.

## Feature pipeline: same code as live

A feature is a pure function of an as-of snapshot:

```python
def book_to_price(snapshot) -> pd.Series:   # snapshot = everything known at decision time
    ...
```

Research maps that function over historical dates. Production calls it once for
today. There is one implementation. A second "fast research version" will drift
from the live one, and the backtest stops describing what trades.

Parity test to keep in CI: for a sample of past dates, the value the live path
produces equals the value in the research panel.

Features computed over a whole panel at once (a z-score using the full-sample
mean, a scaler fitted before the split) leak the future. The backtester gate
catches this class of bug by scrambling the future and checking the past. That
test is evidence about features only. Trading on the same bar the signal was
computed from is a separate error, and the simulator rules it out by design:
a decision made at the close of day t is worked on day t+1.

## Backtester (Build 02)

Event-driven, in this order each day: work yesterday's decision at today's prices,
mark the book, then decide from data up to today. That one-day delay is the
difference between a result and a fantasy.

Model from the first version:
- spread and commission on every fill, including the broker's per-order minimum
  (on a small account trading many names, that minimum is most of the cost)
- market impact that grows with the order's share of volume (square-root model)
- a participation cap, so large orders fill partly and the rest carries over

Add when the strategy needs them: short borrow fees and availability, financing,
dividends and withholding, the opening and closing auctions, intraday bars.

Determinism is a requirement: no unseeded randomness, no wall-clock reads, no
dependence on dictionary or file ordering. Raw data in, the same result out.

Calibrate the cost model from real fills once Build 06 produces them. Until then
choose costs you would be relieved to beat.

`scripts/backtest.py` is a compact implementation with these properties.

## What a signal is

A forecast of return per asset over one fixed horizon, in return units. Raw scores
become forecasts with:

```
alpha = IC x specific volatility x z-score
```

A score with IC 0.03 on a stock with 2% daily specific volatility at z = 1.5 is a
forecast of 0.03 x 0.02 x 1.5 = 9 bps for that day. Forecasts in a common unit and
horizon are what let the blend and the optimizer compare signals with costs.

## Validation protocol

1. Set the final holdout aside before any exploration. It is used once.
2. Explore with purged walk-forward splits. A label that looks `h` days ahead
   overlaps the next `h` days, so those training rows are dropped, plus an embargo.
3. Judge on net-of-cost results: IC and its t-statistic, net Sharpe, the share of
   gross edge that survives costs, turnover, IC decay by horizon.
4. Count every variant evaluated, including discarded ones, and compute the
   deflated Sharpe. The best of 50 random strategies has an annual Sharpe near 1.5
   on two years of data; the deflated figure shows it is noise.
5. Run the holdout once. If it fails, the idea goes back to the queue with that
   fact recorded. Tuning against the holdout turns it into training data.

Capacity: re-run with the impact term at the target fund size. A signal that only
works at small size is still useful, as long as it is sized that way.

`scripts/signals.py` has the splits, IC, net long-short returns and deflated Sharpe.

## Signal library: tested and versioned

A signal enters production as an immutable artifact: code version, parameter set,
digest of the data snapshot it was fitted on, validation report, date and owner.
A changed signal is a new version that goes through the gate again. This is what
makes attribution meaningful later: you know exactly what was trading.

## Model choice

Start with ridge regression and gradient boosting. Linear models are hard to
overfit, cheap to retrain and easy to attribute; boosting finds interactions with
little tuning. Deep learning on GPU clusters earns its cost only with large
alternative datasets or intraday sample sizes, and only once the loop around it
is trustworthy.

## The gates

Build 02, done when raw data in gives the same result out every time:

```python
from backtest import gate_backtester
checks = gate_backtester(prices, dollar_volume, make_decide)
```

`make_decide(prices, dollar_volume)` must build the whole strategy from the data
it receives, features included, so the causality check can catch look-ahead.

Build 04, done when edge survives costs on data the model never saw:

```python
from signals import gate_signal, long_short_returns, rank_ic
holdout = long_short_returns(forecast, forward_returns, cost_bps=5.0)
checks = gate_signal(holdout, rank_ic(forecast, forward_returns), n_trials=37)
```
