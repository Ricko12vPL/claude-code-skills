---
description: Run one of the desk's routines now, in this session, with you present - a brief, a review, or one of your own
argument-hint: "<routine id>"
allowed-tools: Bash, Read, Write, Edit, Agent
---

Run a routine now, attended. The routine: $ARGUMENTS

1. Run `python3 "${CLAUDE_PLUGIN_ROOT}/skills/exec-desk/scripts/routines.py" list`. If no id was given or it is not in the list, show the ids and ask which one.
2. Read `${CLAUDE_PLUGIN_ROOT}/skills/exec-desk/references/routines/_shared.md`, then the routine's playbook in the same directory, or its `prompt` from the list if it is one the operator wrote.
3. Carry it out with these differences, because the operator is here:
   - skip `routines.py begin` and `end`: they mark a session as unattended, and this one is not;
   - you may ask one question when the answer changes the result;
   - leave the branch and the files as they are: do not commit, push or open a pull request for the desk's state.
   Everything else in `_shared.md` holds, including what a routine never does.
4. Write the brief to `.exec/briefs/`, file inbox items for what needs the operator later, and give the short final message.
