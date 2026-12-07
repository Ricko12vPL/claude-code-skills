# Routine: weekly operating review

The week measured against what was committed, in the form of the weekly operating review in `references/templates.md`. Written from the operations seat: exceptions first.

1. Read the template "Weekly operating review" in `templates.md` next to this directory, and the last file in `.exec/briefs/` that ends in `-weekly-review.md`, for the commitments made a week ago.
2. Collect for the last seven days: what shipped (default branch history and merged pull requests), what was committed and did not happen, what is blocked and on whom, what the inbox still holds and for how long, the metric the profile names as the one that matters, with its source.
3. Run `decisions.py score` and `trace.py stats`. Report the calibration line as the desk does: with fewer than ten closed decisions behind a number, write "too few to judge".
4. Write the brief from the template. Exceptions and misses come before progress. Every commitment for next week has an owner and a date, taken from what the operator or the log already says; do not invent owners.
5. File inbox items for: a commitment that slipped twice, a blocker older than a week, an inbox item open longer than seven days. One `note` each, unless one is already open.
6. If the role agents are available (`exec-desk:coo`), you may give the collected facts to that one role and quote its POSITION line in the brief. Do not run the board in a routine.
