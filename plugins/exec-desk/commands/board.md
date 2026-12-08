---
description: Run the board loop on a decision - independent role memos, board challenge, decision memo
argument-hint: <the decision or question>
allowed-tools: Agent, Bash, Read, Grep, Glob
---

Run the decision loop from the `exec-desk` skill on: $ARGUMENTS

Scripts are in `${CLAUDE_PLUGIN_ROOT}/skills/exec-desk/scripts/`; run them with `python3`.

1. If `.exec/profile.json` is missing, run `python3 "${CLAUDE_PLUGIN_ROOT}/skills/exec-desk/scripts/profile_project.py" --root .` and carry on with the decision, using what the operator told you and saying in one line what the profile could not tell. Do not stop to set the desk up first: offer `/exec-desk:init` at the end.
2. Frame the question as a decision: the options (doing nothing is one), the deadline, reversible or not. If the question is too vague to frame, ask one clarifying question and stop.
3. Mark the run: `trace.py mark --event run_start --title "<the decision>"`. Keep the run id.
4. Choose the roles that have something to say. Dispatch them in parallel with the Agent tool as `exec-desk:ceo`, `exec-desk:coo`, `exec-desk:cfo` and `exec-desk:cto`, each with the framed decision and the facts the operator gave, word for word, and nothing else. Give each dispatch the `model` and `effort` that `models.py show` lists under that role's `pass` (nothing when it is empty: the agents run on Claude Opus 5.5 at high effort). Do not pass one role's memo to another.
5. Give the framed decision and the memos, unedited, to `exec-desk:board`, with the `model` and `effort` listed under the board's `pass`.
6. Write the decision memo from `${CLAUDE_PLUGIN_ROOT}/skills/exec-desk/references/templates.md`. Quote each role's POSITION line unchanged. List every DATA MISSING item once. Add the calibration line from `decisions.py score`.
7. Do not decide and do not record anything. End by asking the operator for their decision; `/exec-desk:decide` records it.
