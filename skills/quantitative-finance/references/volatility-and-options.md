# Volatility and options

Contents: measuring volatility, Black-Scholes price and Greeks, implied
volatility, parity and no-arbitrage checks, a binomial tree for early exercise,
what delta hedging earns.

## Measuring volatility

| Estimator | Uses | Notes |
|---|---|---|
| Close-to-close standard deviation | daily closes | noisy; needs many days |
| Exponentially weighted | daily closes | reacts to regime change; half-life 10 to 30 days |
| Realized variance | sum of squared intraday returns | far more precise; microstructure noise biases it up at very high frequency, so sample every few minutes |
| GARCH | daily returns | models clustering and mean reversion of variance (see `statistics.md`) |
| Implied | option prices | the market's price of future variance, including a risk premium |

Volatility is far more predictable than returns: it clusters and reverts to a
long-run level. Implied volatility has on average exceeded what was later
realized, which is the premium option sellers earn for bearing crash risk.

## Black-Scholes price and Greeks

```python
from math import erf, exp, log, pi, sqrt

def _cdf(x: float) -> float:
    return 0.5 * (1 + erf(x / sqrt(2)))

def black_scholes(spot: float, strike: float, t: float, rate: float, vol: float,
                  call: bool = True, dividend: float = 0.0) -> dict:
    """t in years, rate and dividend continuously compounded, vol annualized."""
    d1 = (log(spot / strike) + (rate - dividend + vol**2 / 2) * t) / (vol * sqrt(t))
    d2 = d1 - vol * sqrt(t)
    pdf = exp(-d1**2 / 2) / sqrt(2 * pi)
    df_r, df_q = exp(-rate * t), exp(-dividend * t)
    if call:
        price, delta = spot * df_q * _cdf(d1) - strike * df_r * _cdf(d2), df_q * _cdf(d1)
    else:
        price, delta = strike * df_r * _cdf(-d2) - spot * df_q * _cdf(-d1), -df_q * _cdf(-d1)
    return {"price": price, "delta": delta, "gamma": df_q * pdf / (spot * vol * sqrt(t)),
            "vega": spot * df_q * pdf * sqrt(t)}          # vega per 1.00 of vol; divide by 100 for per point
```

| Greek | Sensitivity to | Use |
|---|---|---|
| Delta | spot | hedge ratio |
| Gamma | change in delta | how fast the hedge goes stale; long gamma profits from movement |
| Vega | implied volatility | exposure to repricing of volatility |
| Theta | time | the rent paid for gamma |

## Implied volatility

```python
def implied_vol(price: float, spot: float, strike: float, t: float, rate: float,
                call: bool = True, dividend: float = 0.0) -> float:
    low, high = 1e-4, 5.0
    if not black_scholes(spot, strike, t, rate, low, call, dividend)["price"] <= price <= \
           black_scholes(spot, strike, t, rate, high, call, dividend)["price"]:
        raise ValueError("price is outside no-arbitrage bounds for this contract")
    for _ in range(100):                                   # bisection: slow, and cannot diverge
        mid = (low + high) / 2
        if black_scholes(spot, strike, t, rate, mid, call, dividend)["price"] < price:
            low = mid
        else:
            high = mid
    return (low + high) / 2
```

Implied volatility differs by strike and maturity (the smile and the term
structure). Black-Scholes is used as a quoting convention, not as a belief that
volatility is constant. Compute it from mid prices of liquid contracts; a wide
bid-ask spread in the option is a wide band of implied volatility.

## Parity and sanity checks

```python
def parity_gap(call: float, put: float, spot: float, strike: float, t: float,
               rate: float, dividend: float = 0.0) -> float:
    """Zero for European options under no arbitrage: C - P = S e^(-qT) - K e^(-rT)."""
    return (call - put) - (spot * exp(-dividend * t) - strike * exp(-rate * t))
```

A parity gap larger than the bid-ask spreads and borrow cost almost always
means stale quotes, a wrong dividend or rate, or American-style contracts, not
free money. Check it before trusting any options dataset.

## Binomial tree for early exercise

```python
def binomial_american_put(spot: float, strike: float, t: float, rate: float, vol: float, steps: int = 500) -> float:
    dt = t / steps
    up = exp(vol * sqrt(dt)); down = 1 / up
    p = (exp(rate * dt) - down) / (up - down)
    values = [max(strike - spot * up**j * down**(steps - j), 0.0) for j in range(steps + 1)]
    for i in range(steps - 1, -1, -1):
        values = [max(exp(-rate * dt) * (p * values[j + 1] + (1 - p) * values[j]),
                      strike - spot * up**j * down**(i - j)) for j in range(i + 1)]
    return values[0]
```

## What delta hedging earns

A delta-hedged long option earns, over each small interval, about

```
0.5 * gamma * spot^2 * (realized variance - implied variance) * dt
```

So a hedged option position is a bet on realized against implied volatility,
weighted by gamma along the path the price actually takes. Hedging more often
tracks the model better and pays more spread; transaction costs make the
optimal hedge a band around zero delta, not continuous rebalancing. Selling
options and hedging collects the volatility premium most of the time and loses
many months of it in a crash. Size for the crash.
