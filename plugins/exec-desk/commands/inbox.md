---
description: Go through what the desk left for you - approvals a routine could not give itself, decisions due for review, drafts ready to look at
allowed-tools: Bash, Read
---

Go through the operator's inbox for this project.

1. Run `python3 "${CLAUDE_PLUGIN_ROOT}/skills/exec-desk/scripts/inbox.py" list`. If it is empty, say so in one line and stop.
2. Show the open items oldest first: id, kind, title, which routine raised it and when. Then take them one at a time.
3. For each item, give the evidence from its body with the sources, open the `ref` if it is a file or a decision id, and say plainly what each answer would mean. Ask for the operator's answer; never answer for them.
4. Record the answer with `inbox.py resolve --id <id> --status approved|rejected|done --note "<their words>"`.
5. An answer authorises nothing by itself. Carry it through:
   - `approval`, approved: the action is still theirs. Either they do it in this session, or, if it is irreversible and should pass the guard, record a decision that covers it with `/exec-desk:decide`.
   - `review`: close the decision with their verdict, `decisions.py close --id <ref> --outcome hit|partial|miss --note "<what was observed>"`, then resolve the item as `done`.
   - `draft`: point to the branch or pull request. Merging, or throwing it away with `git worktree remove` and deleting the branch, is theirs.
   - `brief` and `note`: `done` once read.

Finish with what is still open, and one line on anything that now waits on the operator outside the inbox.
