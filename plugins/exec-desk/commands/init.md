---
description: Profile this project for the executive desk and confirm the result with the operator
allowed-tools: Bash, Read, Write, Edit
---

Set up or refresh the executive desk for the current project.

1. Run `python3 "${CLAUDE_PLUGIN_ROOT}/skills/exec-desk/scripts/profile_project.py" --root .` and read `.exec/profile.json`.
2. Show the operator the inferred project type and stage with the evidence, the detected stack and the data sources per role.
3. Ask them to confirm or correct, in one message: project type, stage, a one-line description, who the customer or reader is, the one metric that matters, and any hard constraints.
4. The project type must be one of `saas-product`, `research`, `trading-research`, `library`, `internal-tool`, `content-site`. Map the operator's wording to one of these and say which you chose; if none fits, ask again before confirming. Write their answers under `human` in `.exec/profile.json` and set `human.confirmed` to true. Run the profiler again so `role_focus` follows the confirmed type.
5. If `.exec/company.md` does not exist, create it with: the one-line description, the autonomy level (0 unless they say otherwise), the people and their roles, and the standing constraints they named.
6. If `.exec/config.json` does not exist, create it with `{"guard": "ask", "extra_rules": [], "agent_commands": []}` and (creating it asks the operator for confirmation, and the desk's own agents cannot create it: if this runs in the desk session, ask the operator to run `/exec-desk:init` in their working session instead) and explain the four guard modes in one line each: `ask` (confirm an irreversible action that no decision covers), `note` (only remark on it), `block` (refuse it), `off`.
7. Check which connectors in this session match `data_sources` and list, per role, what it will be able to read and what is missing.
8. If `.exec/` is not ignored by git and the operator wants the log private, offer to add it to `.gitignore`; otherwise leave it tracked. Suggest ignoring `.exec/trace.jsonl` and `.exec/decisions.jsonl.lock` either way: the first is a local diagnostic, the second an empty lock file.

Finish with four lines: what the desk now knows, what it cannot see, the suggested first question, and how to talk to the desk in its own terminal (`exd`, after `/exec-desk:setup`).
