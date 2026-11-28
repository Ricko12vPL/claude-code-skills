# Market making

Contents: where the spread comes from, the Avellaneda-Stoikov quoting model,
a simulation to test quoting rules, what the model leaves out.

## Where the spread comes from

A market maker quotes both sides and earns the spread when both fill. Three
costs eat it, and a quoting rule is a way of pricing them:

| Cost | Mechanism | Shows up as |
|---|---|---|
| Adverse selection | the counterparty knows something; fills arrive just before the price moves against the quote | fills that lose money over the next seconds (negative markout) |
| Inventory risk | a filled quote leaves a position that moves with the market | P&L variance, forced liquidation at bad prices |
| Fixed costs | fees, tick size, latency, technology | a floor on the viable spread |

Measure markout first: the mid price some seconds after each fill, relative to
the fill price, signed by side. A strategy whose markouts are negative beyond
the half-spread it earns is paying informed traders, and no inventory rule
fixes that.

## Avellaneda-Stoikov quotes

The standard starting model. The maker holds inventory `q`, the mid is `s`, the
volatility is `sigma` (price units per square root of time), risk aversion is
`gamma`, time left in the session is `T - t`, and orders arrive at a quote placed
`delta` away from the mid with intensity `A exp(-k delta)`.

```
reservation price  r = s - q * gamma * sigma^2 * (T - t)
total spread         = gamma * sigma^2 * (T - t) + (2 / gamma) * ln(1 + gamma / k)
bid = r - spread / 2        ask = r + spread / 2
```

The reservation price shifts the quotes against the inventory: long inventory
lowers both quotes, which makes selling more likely and buying less likely.
The spread widens with volatility and risk aversion, and narrows when order
flow is dense and price-sensitive (large `k`).

```python
import numpy as np

def as_quotes(mid: float, inventory: float, sigma: float, gamma: float, k: float,
              time_left: float) -> tuple[float, float]:
    reservation = mid - inventory * gamma * sigma**2 * time_left
    spread = gamma * sigma**2 * time_left + (2 / gamma) * np.log(1 + gamma / k)
    return reservation - spread / 2, reservation + spread / 2
```

## Simulation

Compare the inventory-aware quotes with symmetric quotes of the same width.

```python
def simulate_maker(inventory_aware: bool, n_steps: int = 2000, dt: float = 1 / 2000, sigma: float = 2.0,
                   gamma: float = 0.1, k: float = 1.5, a: float = 140.0, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    mid, cash, inventory, path = 100.0, 0.0, 0, []
    for step in range(n_steps):
        time_left = 1.0 - step * dt
        bid, ask = as_quotes(mid, inventory if inventory_aware else 0, sigma, gamma, k, time_left)
        if rng.random() < a * np.exp(-k * (mid - bid)) * dt:      # someone sells to us at the bid
            inventory, cash = inventory + 1, cash - bid
        if rng.random() < a * np.exp(-k * (ask - mid)) * dt:      # someone buys from us at the ask
            inventory, cash = inventory - 1, cash + ask
        mid += sigma * np.sqrt(dt) * rng.normal()
        path.append(inventory)
    return {"pnl": cash + inventory * mid, "max_inventory": int(np.max(np.abs(path)))}
```

Over many seeds the two rules earn a similar average P&L, and the
inventory-aware rule has a visibly smaller P&L spread and smaller peak
inventory. That is the model's whole claim: it buys lower risk, not higher
return. If a backtest shows inventory skew raising the mean a lot, look for a bug.

## What the model leaves out

- **Queue position.** In a real book a quote fills only after everything ahead
  of it at that price. Fill models that ignore the queue overstate fills on the
  good side and understate adverse selection. Use an order-book replay
  backtester for anything beyond a sketch.
- **Informed flow.** The model assumes arrivals independent of the next price
  move. They are not. Widen or pull quotes when order-flow imbalance or
  short-term volatility spikes.
- **Tick size and fees.** The optimal spread is often below one tick, where the
  real decision is whether to join the queue at all; maker rebates and taker
  fees can exceed the modelled edge.
- **Latency.** A stale quote is a free option for faster traders.
- **Parameters.** `sigma`, `k` and `a` drift through the day; estimate them on a
  rolling window and treat `gamma` as the knob that sets the inventory limit.
- **Hard limits.** Keep a maximum inventory and a kill switch outside the model.
