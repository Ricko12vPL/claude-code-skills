---
description: Show the inbox, open decisions, reviews due, calibration, routines, agent and guard statistics, and what the desk cannot see
allowed-tools: Bash, Read
---

Report the state of the executive desk for this project.

1. From `${CLAUDE_PLUGIN_ROOT}/skills/exec-desk/scripts/`, run with `python3`: `decisions.py verify`, `decisions.py list --status open`, `decisions.py review-due`, `decisions.py score`, `trace.py stats`, `inbox.py list` and `routines.py list`.
2. Print, in this order: whether the log is intact; what waits in the inbox (id, kind, title, age); decisions due for review (id, title, owner, expected outcome); open decisions that authorise irreversible actions and when each expires; the Brier score overall, by proposing role and by each role's own forecasts, with the number of closed decisions behind each; from the trace, memos per role with how many were sent back or stayed invalid, and what the guard held or let through; the routines that are on, with when each runs and the date of its newest brief in `.exec/briefs/`; the guard mode from `.exec/config.json`; the profile's confirmed type and stage and its date.
3. If any decision is due for review, ask the operator for the outcome of each (hit, partial or miss) and close them with `decisions.py close`.

A Brier score from fewer than ten closed decisions is reported with the words "too few to judge".
