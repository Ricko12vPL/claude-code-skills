# Operations layer: what happened

Read this when working on the event log, reconciliation, attribution or the trade
lifecycle, or when setting up the daily run.

Contents: one trade start to finish, event log, reconciliation, attribution, fund
administrator, daily schedule, the gate.

## One trade, start to finish

| Step | When | What happens | Fails when |
|---|---|---|---|
| 1 Decide | trade date | optimizer sets the target; the OMS turns the difference from the current book into orders | targets built on stale positions |
| 2 Check | trade date | pre-trade risk and compliance approve or reject each order | checks share code with the optimizer |
| 3 Execute | trade date | algos work each order into fills | no cap on participation |
| 4 Allocate | trade date | fills are split by fund or account and confirmed with the broker | average-price allocation done by hand |
| 5 Clear | trade date | a clearinghouse nets the trades and guarantees them | trade details do not match the counterparty's |
| 6 Settle | settlement date | cash and securities change hands | short of cash or of borrowed stock |
| 7 Reconcile | settlement date onward | books are matched to the broker and the administrator | done weekly instead of daily |

US, Canadian and Mexican equities settle one business day after the trade (T+1).
The EU, UK and Switzerland are scheduled to move from T+2 to T+1 on 11 October 2027.
Settlement cycles differ by market and instrument and change over time, so confirm
the current rule for each market traded, and manage cash by settlement date, not
trade date.

## Event log: append only, replayable

Every order, acknowledgment, fill, rejection, cancel and manual adjustment is an
event appended to a log. Nothing is edited. The book at any moment is the result of
replaying the log up to that moment.

- Timestamps come from the event source, never from the code that replays the log.
- Each event carries the hash of the previous one, so edits and gaps inside the
  log show. A chain cannot show that its tail was cut off or that all of it was
  rewritten, so copy the latest hash each day to a place the writer cannot change
  (the administrator's file, a separate account) and compare it on replay.
- A correction is a new event that reverses the old one. The mistake stays visible.

This gives three things for free: an audit trail, the ability to rebuild state
after a crash, and a way to test new code against real history.

## Reconciliation: every morning

Before any trading, match three independent records: your book, the broker's
statement, and the administrator's.

- Positions by asset, cash by currency, and yesterday's trades one by one.
- Any difference is a break. Each break gets an owner and an age.
- Do not trade an asset with an open position break. The optimizer is about to
  size a trade from a number that is wrong.
- Typical causes: a fill the OMS missed, a corporate action booked on different
  days, a fee, a trade booked to the wrong account.

`scripts/operations.py` has `reconcile`, which returns the breaks between two records.

## Attribution: alpha, factors, costs

Each day's return is split three ways using the same risk model production uses:

```
return = factor exposures x factor returns   (bets on the market, sectors, styles)
       + stock-specific return                (alpha: what the signals are for)
       - costs                                (spread, impact, fees, financing)
```

Read it for decisions:

| Observation | Likely meaning | Action |
|---|---|---|
| P&L is mostly factor | the book is a disguised style or market bet | tighten factor limits |
| Alpha positive, costs eat it | turnover is too high for the edge | raise the cost term, slow the signal |
| A signal's realized IC drifts to zero | decay or crowding | cut its blend weight, queue a refresh |
| Realized cost above the model | backtests are optimistic | recalibrate the cost model, re-run the gates |

These results set the order of the idea queue. That link closes the loop.

## Fund administrator: independent NAV

An outside firm keeps its own books, prices the portfolio from its own sources and
strikes the official net asset value that investors transact on. The point is
independence: the people who earn fees on performance do not also measure it.
Investors, auditors and regulators expect it. Your internal NAV must reconcile to
theirs, and differences are breaks like any other.

Fund structure, registration, the administrator, auditor, prime broker and
compliance program are legal and regulatory matters that need qualified
professionals in the fund's jurisdiction. This blueprint covers the engineering.

## Daily schedule

| When | Run |
|---|---|
| Before the open | ingest overnight data, store the day's digest, reconcile positions and cash, clear breaks |
| Before trading | build features, blend, run the optimizer, pass orders through risk checks |
| During the session | work orders, watch fills, limits and the kill switch |
| After the close | mark the book, attribute P&L, compare realized cost to the model, archive the log |
| Weekly | review attribution, re-rank the idea queue, re-run all gates |

## The gate

```python
from operations import gate_operations
checks = gate_operations(internal_positions, broker_positions, weights, returns, model, cost)
```

The book matches the broker, a planted break is detected, and the factor, alpha
and cost parts sum to the day's return.
