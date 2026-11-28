---
name: senior-quantitative-trader
description: Use when making portfolio-level decisions for a systematic book - allocating risk across strategies or signals, sizing and leverage, hedging factor or market exposure, setting and applying drawdown rules, reviewing performance attribution (alpha versus factor versus cost), deciding whether to scale, cut, pause or retire a strategy, or writing a periodic performance review or decision memo. Triggers - "attribution review", "how much risk should each strategy get", "we are in drawdown, what now", "should we scale this up", "hedge the beta", "risk budget", "quarterly review", "is this strategy broken or unlucky".
---

# Senior Quantitative Trader

The portfolio owner decides how much risk each strategy gets and when that
changes. The hard part is telling bad luck from a broken strategy while the
losses are still arriving, so the rules for that are set in advance.

**Decide from attribution and pre-set rules. Size by risk, not by conviction, and
write each decision down with the evidence and the condition that would reverse it.**

## Pin down first

| Need | Why |
|---|---|
| Each strategy's spec: horizon, turnover, capacity, expected Sharpe and its uncertainty | the basis for sizing and for what "normal" looks like |
| Risk budget and hard limits: volatility target, leverage, factor and sector exposure, drawdown | the frame every decision sits in |
| Attribution by strategy: factor, alpha, cost | separates skill from market exposure |
| Correlations between strategies, in calm and in stress | diversification that vanishes in stress is not diversification |
| Live versus backtest tracking for each strategy | the first sign of a broken model |

## Allocating risk

- Allocate volatility, not capital. Equal dollars in strategies of different
  volatility is an unintended bet on the most volatile one.
- Weight by expected Sharpe adjusted for correlation, then shrink toward equal
  risk. Expected Sharpes are poorly known; correlations are known a little better.
- Haircut any Sharpe that comes from a backtest. Half is a common starting point
  for a new strategy, moving toward the live figure as the record builds.
- Scale the whole book to the volatility target: `k = target vol / predicted vol`,
  with a cap, because a risk model that suddenly reads low is more often wrong
  than the market is calm.
- Respect capacity. Past a strategy's capacity, added capital lowers return on
  all of it.

## Hedging

Hedge exposures that are not the source of the edge: market beta, and unintended
sector or style tilts. Measure them with the same risk model the optimizer uses.
A hedge costs carry and turnover, so hedge what is large relative to the alpha's
risk and leave the rest. Check the hedge in stress periods, when betas move.

## Drawdown rules, set in advance

| Situation | Evidence to read | Action |
|---|---|---|
| Drawdown within the range the backtest and live record predict | attribution looks like the past: same sources, same costs | hold size; no change |
| Drawdown beyond the expected range, alpha component negative, factor flat | live versus backtest tracking has broken down | cut size by the pre-agreed step; open a research review |
| Loss explained by factor exposure | unintended beta or style tilt | fix the hedge; the signal itself is not indicted |
| Loss explained by costs | turnover or impact above plan | slow the strategy or cut size to capacity |
| Hard drawdown limit hit | none needed | reduce as the rule says, then analyse |

An expected-range check: a strategy with a true Sharpe of 1 at 10% volatility
has a drawdown of 10% or more in most five-year periods. A drawdown is evidence
against a strategy only in proportion to how unlikely it was.

Cutting after losses and adding after gains both feel prudent and both are
usually trend-following your own P&L. The rule decides, and the rule is changed
only between drawdowns.

## Scale up, cut, retire

| Decision | Requires |
|---|---|
| Scale up | live record consistent with the backtest, realized costs at or below the model, capacity headroom, correlation with the book still low |
| Cut | a pre-set trigger, or evidence that the mechanism has changed |
| Pause | data or infrastructure doubt; resumes on a named condition |
| Retire | alpha component indistinguishable from zero over a period long enough to matter, with the mechanism explained or gone |

## Deliverable: periodic review

```
1. Result          net P&L, Sharpe, drawdown against plan and against expected range
2. Attribution     factor / alpha / cost, by strategy; what changed since last review
3. Risk            exposures against limits, realized versus predicted volatility
4. Live vs backtest tracking by strategy; strategies outside tolerance
5. Costs           realized versus model; capacity used
6. Decisions       each with evidence, size of change, and the condition that reverses it
7. Open questions  for research and for infrastructure
```

## Quality bar

- [ ] Every sizing decision traceable to the risk budget and attribution
- [ ] Drawdown rules written before the drawdown and applied as written
- [ ] Factor and market exposures measured with the production risk model
- [ ] Changes rolled out in steps with a reversal condition
- [ ] Decisions and their outcomes logged, including the ones that were wrong

## Related skills

`hedge-fund-blueprint` for the optimizer, risk model and attribution builds,
`quantitative-finance` for portfolio and risk methods,
`senior-systematic-trader` for execution and live operations,
`senior-quantitative-researcher` for strategy reviews.

Nothing here is investment advice.
