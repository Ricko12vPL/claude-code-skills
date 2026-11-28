# Execution and transaction costs

Contents: implementation shortfall, impact model, schedules, order book measures,
transaction cost analysis.

## Implementation shortfall

The cost of a trade is measured against the price when the decision was made
(arrival price), with the sign set by the side.

```python
import numpy as np
import pandas as pd

def implementation_shortfall(side: int, arrival: float, fill_prices, fill_sizes,
                             fees: float = 0.0) -> dict:
    """side: +1 buy, -1 sell. Returns cost in dollars and in basis points of arrival notional."""
    prices, sizes = np.asarray(fill_prices, float), np.asarray(fill_sizes, float)
    average = (prices * sizes).sum() / sizes.sum()
    cost = side * (average - arrival) * sizes.sum() + fees
    return {"average_price": average, "cost": cost, "cost_bps": cost / (arrival * sizes.sum()) * 1e4}
```

A sell that fills below arrival is a cost, exactly as a buy that fills above it.
Forgetting the side sign is the classic error in home-made TCA. If only part of
the order filled, the unfilled part has an opportunity cost: value it at the
closing price against arrival.

## Impact model

```python
def expected_cost_bps(order_dollars: float, daily_volume_dollars: float, daily_vol: float,
                      half_spread_bps: float = 2.0, coefficient: float = 0.5) -> float:
    participation = abs(order_dollars) / daily_volume_dollars
    return half_spread_bps + coefficient * daily_vol * 1e4 * np.sqrt(participation)
```

The square-root law: impact grows with the square root of the order's share of
daily volume. The coefficient is typically between 0.5 and 1 for equities;
calibrate it from your own fills. It implies capacity: at some size the impact on
the marginal dollar equals the forecast and the strategy stops scaling.

## Schedules

```python
def schedule(total_shares: int, profile) -> list[int]:
    """Split an order across intervals in proportion to `profile`; exact total, largest-remainder rounding."""
    weights = np.asarray(profile, float) / np.sum(profile)
    raw = total_shares * weights
    shares = np.floor(raw).astype(int)
    for i in np.argsort(raw - shares)[::-1][: total_shares - shares.sum()]:
        shares[i] += 1
    return shares.tolist()
```

`schedule(q, [1] * n)` is TWAP; passing the historical intraday volume curve gives
VWAP. Choosing between them:

| Algo | Follows | Use when |
|---|---|---|
| TWAP | the clock | thin or erratic volume; you want predictability |
| VWAP | the volume curve | benchmark is the day's VWAP; no urgency |
| Participation (POV) | a fixed share of traded volume | size is large relative to volume |
| Implementation shortfall | a trade-off of impact against price risk | the signal decays quickly |

Faster execution pays more impact; slower execution carries more risk that the
price moves away. The right speed depends on how fast the forecast decays.

## Order book measures

```python
def book_measures(bid: float, ask: float, bid_size: float, ask_size: float) -> dict:
    mid = (bid + ask) / 2
    imbalance = (bid_size - ask_size) / (bid_size + ask_size)
    microprice = (bid * ask_size + ask * bid_size) / (bid_size + ask_size)   # leans toward the thin side
    return {"mid": mid, "spread_bps": (ask - bid) / mid * 1e4, "imbalance": imbalance, "microprice": microprice}

def sweep_cost_bps(side: int, shares: float, levels: list[tuple[float, float]], mid: float) -> float:
    """Cost of crossing the book now. levels: (price, size) from best outward on the side being hit."""
    remaining, paid = shares, 0.0
    for price, size in levels:
        take = min(remaining, size)
        paid += take * price
        remaining -= take
        if remaining <= 0:
            break
    if remaining > 0:
        return float("inf")                                                   # book too thin
    return side * (paid / shares - mid) / mid * 1e4
```

## Transaction cost analysis

Segment realized cost by order size relative to volume, time of day, venue, algo
and volatility regime. Averages hide the fact that a few large orders usually
carry most of the cost.

Then close the loop: compare realized cost with what the backtest assumed for the
same trades. If live cost is higher, every backtest result that used the old
assumption is overstated and should be re-run.
