---
description: Record the operator's decision in the decision log with an owner, an expected outcome and a review date
argument-hint: <what was decided>
allowed-tools: Bash, Read
---

Record this decision: $ARGUMENTS

1. Collect what is missing, in one message: the accountable owner, whether it is reversible, the observable expected outcome, the confidence (0 to 1) that it occurs, the review date, any dissent to keep on record, and - if it is irreversible - which action kinds it covers (`deploy-prod`, `publish-package`, `push-main`, `force-push`, `delete-data`, `infra-apply`, `db-migrate`, `spend`, `external-message`, `other`) and until when.
2. If role memos or a board verdict exist in this conversation, prepare `--position role:stance:confidence` for each memo (stance is `for` or `against` the option chosen; a role that took no position is `role:none`, with no confidence) and `--board pass`, `conditions` or `block`. If the board blocked and the operator goes ahead anyway, ask for their reason and pass it as `--override`.
3. Show the complete entry and wait for the operator to approve it.
4. Run `python3 "${CLAUDE_PLUGIN_ROOT}/skills/exec-desk/scripts/decisions.py" add ...` with those values.
5. Print the returned id and the review date. If a run is open, close it: `python3 "${CLAUDE_PLUGIN_ROOT}/skills/exec-desk/scripts/trace.py" mark --event run_end --run <run id> --decision <id>`.

Never invent the owner, the expected outcome, the confidence or the review date. They are the operator's.
