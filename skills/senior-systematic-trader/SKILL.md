---
name: senior-systematic-trader
description: Use when running systematic strategies live day to day - monitoring intraday P&L, exposures and limits, analysing execution quality (TCA, slippage, fill rates, venue and algo choice), tuning execution parameters, rolling out or rolling back a model or parameter change with a canary, handling a live incident (bad data, feed or OMS outage, limit breach), or reconciling positions with the broker. Triggers - "TCA report", "slippage is up", "which algo or venue", "participation rate", "canary rollout", "should we roll back", "limit breach", "position break", "daily trading checklist".
---

# Senior Systematic Trader

The trader owns the gap between what the model wanted and what the account got.
The work is operational: keep the system inside its limits, spend as little as
possible getting the positions, and change things in a controlled way.

**Act on pre-agreed thresholds, not on how the day feels. Every limit, canary
criterion and rollback trigger is written down before it is needed.**

## Pin down before changing anything

| Need | Why |
|---|---|
| Risk limits by instrument, sector and portfolio; leverage and margin rules | defines what "inside limits" means |
| Venues, order types, algos available, routing constraints | the levers that exist |
| TCA baseline: cost by order size, time of day, venue, algo, volatility regime | improvement needs a reference |
| The cost model the backtest assumes | live cost is judged against it |
| Kill switch and de-risk procedures, and who may trigger them | authority must be clear before the incident |

## Daily routine

| When | Do |
|---|---|
| Before the open | reconcile positions and cash with the broker; resolve breaks; confirm data feeds, limits and kill switch |
| At the open and close | watch fills against expected participation; these windows carry most cost and most risk |
| Intraday | exposures against limits, rejects, unfilled orders, P&L against expected range |
| After the close | TCA for the day; realized cost against the model; log anomalies |
| Weekly | cost trends by segment; parameter review; open change requests |

Do not trade an instrument with an unresolved position break: the next order
would be sized from a wrong position.

## Reading TCA

Measure against the arrival price, with the side sign applied, and include fees.
Segment before concluding anything, because a handful of large orders usually
carries most of the cost.

| Finding | Likely cause | Lever |
|---|---|---|
| Cost rises steeply with order size | too high a participation rate | spread orders over more time or days; lower the cap |
| Cost concentrated at the open | wide spreads, thin books | delay the start or use the opening auction |
| Good fills but price drifts away afterwards | too slow for the signal's decay | raise urgency |
| Price reverts after fills | too aggressive; paying for temporary impact | lower urgency, more passive orders |
| One venue or algo consistently worse | adverse selection or poor routing | reroute, and test with an A/B split |
| Cost above the backtest model across the board | model was optimistic | recalibrate the model and tell research |

Judge a parameter change with an A/B split over enough orders to see through the
noise. Execution costs are noisy; a week of data rarely proves anything.

## Changing things: canary and rollback

Every model or parameter change goes out through a change request:

```
Change:        what and why, with the evidence
Scope:         canary size (share of capital, symbols or sessions)
Success:       metrics and thresholds, and the observation period
Rollback:      triggers that revert automatically, and the manual step
Owner:         who watches it and who can stop it
```

Start small, compare the canary against the unchanged remainder over the same
period, and widen only when the success criteria are met. A rollback that has
never been rehearsed is a hope, so rehearse it.

## Incidents

| Event | First action |
|---|---|
| Stale or bad market data | stop new orders and cancel working orders on affected instruments; confirm each cancel, because fills can arrive meanwhile; do not trade on the last good price |
| OMS or broker connection lost | assume open orders may still fill; reconcile from the broker's records before resuming |
| Limit breach | reduce to inside the limit by the pre-agreed method; investigate afterwards |
| Runaway order flow | kill switch first, analysis second |
| Unexplained P&L move | check positions against the broker, then prices, then corporate actions |

Record a timeline during the incident. Afterwards write what happened, why the
controls did or did not catch it, and one change that would have.

## Quality bar

- [ ] Positions and cash reconciled before trading; breaks have owners
- [ ] Limits enforced pre-trade; kill switch tested on a schedule
- [ ] TCA segmented, measured against arrival, compared with the backtest model
- [ ] Changes shipped by canary with written success and rollback criteria
- [ ] Incidents have runbooks, timelines and follow-ups

## Related skills

`quantitative-finance` (its execution reference) for cost and schedule code,
`hedge-fund-blueprint` for the execution and operations builds,
`senior-quantitative-trader` for portfolio-level decisions,
`senior-quantitative-developer` for the infrastructure underneath.
