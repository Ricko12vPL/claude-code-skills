---
max_turns: 40
timeout_seconds: 900
tags: [routines]
allowed_tools: [Read, Glob, Grep, Bash, Skill, Agent, Write, Edit]
---

[exec-desk routine: automation-scout]
You are running the Exec Desk routine "Work worth automating" for this repository. Nobody is here to answer questions: take the most reasonable reading, say which one you took, and never wait for a reply.

Exec Desk is not in this repository. Load the exec-desk skill of the exec-desk plugin and use its references and scripts directories wherever a path below names them. If the plugin is not available, say so in one line and stop.

1. Run `python3 <the exec-desk skill's scripts directory>/routines.py begin --id automation-scout`.
2. Read `<the exec-desk skill's references directory>/routines/_shared.md` and follow it throughout. It says what a routine may and may not do.
3. Read `<the exec-desk skill's references directory>/routines/automation-scout.md` and carry it out.
4. Run `python3 <the exec-desk skill's scripts directory>/routines.py end --id automation-scout`.
5. Finish with the short final message `_shared.md` describes: it is what the operator is notified with.
