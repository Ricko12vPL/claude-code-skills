# Routine: decisions due for review

The decision log only teaches anything if decisions get closed. This routine finds the ones whose review date has arrived, gathers what can be observed, and puts a proposed verdict in front of the operator. It never closes a decision.

1. Run `decisions.py verify`. If the log fails verification, file one `approval` item saying so and stop: nothing built on a broken log can be trusted.
2. Run `decisions.py review-due`. If nothing is due, finish with the one-line final message and write no brief.
3. For each decision that is due, read its `expected` line: it says what should be observable, and by when. Look for exactly that, in the repository and in the project's data sources. Do not judge whether the decision was wise; judge whether the expected outcome occurred.
4. Propose `hit`, `partial` or `miss` only when the evidence supports it. Otherwise propose nothing and name the data that would settle it.
5. File one item per decision, unless an open item already refers to it: `inbox.py add --kind review --ref <decision id> --title "<id> <title>: looks like a <verdict>"`, or `"...: cannot tell yet"`, with the evidence and its sources in the body, and the command the operator would run: `decisions.py close --id <id> --outcome <verdict>`.
6. Also list, without filing anything, authorisations that expire within seven days (`decisions.py list --status open`, entries with `covers` and `valid_until`).
7. Write the brief: the decisions due, the proposal for each with its evidence, the expiring authorisations.
