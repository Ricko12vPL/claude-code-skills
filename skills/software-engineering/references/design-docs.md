# Design docs, ADRs and estimates

Contents: design doc template, ADR template, capacity estimates.

## Design doc

Use for anything that takes more than a few days or crosses a team boundary.
Two to four pages. Its job is to let reviewers find the flaw before the code exists.

```markdown
# <Title>

Status: draft | in review | accepted | superseded     Author:      Date:

## Context
The problem, who has it, and why now. Link to data.

## Goals and non-goals
Goals as measurable outcomes. Non-goals are things a reader might expect and will not get.

## Requirements
Load, data volume and growth, latency and availability targets, consistency, compliance.

## Options considered
For each of two or three options: how it works, what it costs, what it risks.

## Decision
The chosen option, why, and what was given up.

## Design
Components and their responsibilities, data model, interfaces, failure handling.
One diagram of the data flow.

## Rollout
Slices, migration steps, feature flags, how to roll back.

## Risks and open questions
What could make this wrong, and how we would find out early.
```

## ADR (architecture decision record)

One page per decision, kept in the repository (`docs/adr/0007-use-postgres.md`),
never edited after acceptance; a later decision supersedes it.

```markdown
# 7. Use PostgreSQL for order storage

Date: 2026-11-28    Status: accepted

## Context
The forces at play: requirements, constraints, what hurts today.

## Decision
We will ...

## Consequences
What becomes easier, what becomes harder, what we now have to maintain.

## Alternatives considered
Each with the reason it lost.
```

The Consequences section is the valuable part. A decision with no stated downside
has not been examined.

## Capacity estimates

Rough numbers decide between designs long before a benchmark does.

| Quantity | Rule of thumb |
|---|---|
| Seconds in a day | 86,400, about 10^5 |
| 1 million requests per day | about 12 per second on average; plan for 5 to 10 times that at peak |
| Storage | rows per day x bytes per row x retention days, times 2 to 3 for indexes and replicas |
| Availability 99.9% | about 43 minutes of downtime per month |
| Availability 99.99% | about 4 minutes per month |
| Chained dependencies | availabilities multiply when failures are independent: three services at 99.9% give about 99.7%; a shared dependency (one database, one region) fails them together |

Worked example: 2 million orders a day at 1 KB each is 2 GB a day, about 730 GB a
year before indexes; average write rate 23 per second, peak perhaps 200. One
well-indexed relational database handles that comfortably, so a design that
introduces sharding or a queue has to justify it on other grounds.
