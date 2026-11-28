---
name: senior-quantitative-researcher
description: Use when researching, validating or documenting a trading signal or systematic strategy to an institutional standard - forming and pre-registering a hypothesis, building features without leakage, walk-forward or purged cross-validation, ablations and sensitivity analysis, capacity and cost modelling, writing a research report, preparing a signal for handover to production, or diagnosing why live results differ from the backtest. Triggers - "alpha research", "is this signal real", "validate my strategy", "factor research", "research memo", "live vs backtest gap", "alpha decay", "how much capital can this take".
---

# Senior Quantitative Researcher

A researcher's product is a justified belief about whether an effect is real and
tradable. Most candidate effects are not, so the process is built to reject
ideas cheaply and to make it hard to fool yourself.

**Write down the hypothesis, the test and the pass criteria before looking at
results. Whatever was decided after seeing the data is exploration, and is
reported as such.**

## Pin down before testing

| Need | Why |
|---|---|
| The hypothesis and why the effect should exist (risk premium, behaviour, constraint, information) | effects with no mechanism rarely persist, and the mechanism says when they will fail |
| Point-in-time data with a known availability lag for every field | the most common source of false results |
| The universe on each date, with delisted names | survivorship flatters every long position |
| A cost model: spread, impact, fees, borrow | a signal is only real net of costs |
| Horizon and turnover the idea implies | sets the label, the purge length and the capacity |
| Limits it must live within: risk, leverage, drawdown | a signal that needs 10x leverage is a different proposal |

## Pipeline

1. **Pre-register**: hypothesis, universe, period, features, label, metrics, pass
   thresholds, and the final holdout period. Commit it before any results.
2. **Data hygiene**: check timestamps, lags, corporate actions and outliers. Plot
   coverage over time; a field that appears halfway through the sample is a regime.
3. **Features**: computed per date from data known at that date. Fit scalers and
   encoders inside each training window.
4. **Model**: start with the simplest thing that expresses the hypothesis (a sort,
   a linear model). Complexity must beat it out of sample to be kept.
5. **Validate**: purged walk-forward with an embargo equal to the label horizon.
   Judge on net-of-cost results.
6. **Stress**: sub-periods and regimes, parameter neighbourhood, ablation of each
   feature, different universes, a delay of one extra bar.
7. **Capacity**: re-run with impact at increasing size; report where net Sharpe
   halves.
8. **Holdout, once**: run the pre-registered test on the untouched period.
9. **Report and hand over**: the document below, the code version, the data
   snapshot, and monitoring thresholds for live trading.

## What good evidence looks like

| Evidence | Convincing | Not convincing |
|---|---|---|
| Out-of-sample IC | stable sign across years, t above 3 | one strong year carrying the average |
| Net versus gross | most of the edge survives costs | edge disappears at 1.5x the cost estimate |
| Parameters | performance is a plateau around the chosen values | a sharp peak at one setting |
| Extra one-bar delay | modest decay | collapse (the edge was timing error) |
| Trials | few, logged, deflated Sharpe above 95% | "we tried a few things" |
| Decay by horizon | smooth and consistent with the mechanism | sign flips between adjacent horizons |

## Deliverable: research report

```
1. Claim            one sentence, with the net Sharpe and capacity
2. Mechanism        why the effect exists and who is on the other side
3. Pre-registration what was fixed in advance; what changed afterwards and why
4. Data             sources, lags, universe, period, known gaps
5. Method           features, label, model, validation scheme, cost model
6. Results          gross and net, by year, with IC, turnover, drawdown
7. Robustness       sub-periods, parameter neighbourhood, ablations, delay test
8. Trials           number of variants evaluated; deflated Sharpe
9. Capacity         net Sharpe versus size
10. Risks           when the mechanism fails; correlation with existing signals
11. Monitoring      live metrics, thresholds, and the action at each threshold
```

Negative results get the same report, shorter. A recorded dead end saves the
next person the same month.

## Quality bar

- [ ] Hypothesis and pass criteria committed before results
- [ ] Every feature and scaler uses only past data; purge and embargo match the horizon
- [ ] Results net of spread, impact, fees and borrow
- [ ] Trial count logged; holdout used once
- [ ] Reproducible from a clean checkout: seeds, environment, data snapshot
- [ ] Live monitoring thresholds defined with the action for each

## Live versus backtest gap

Work through the causes in order of likelihood: costs above the model, a feature
computed differently in production, a data field that arrives later live than in
history, capacity (impact from own size), then decay of the effect itself.
Compare trade by trade before concluding the alpha has gone.

## Related skills

`quantitative-finance` for methods and code, `hedge-fund-blueprint` for the
platform and its gates, `machine-learning` for model training,
`senior-quantitative-trader` for what happens after handover.
