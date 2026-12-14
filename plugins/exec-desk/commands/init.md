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
6. If `.exec/config.json` does not exist, create it with `{"guard": "ask", "extra_rules": [], "agent_commands": [], "staff_commands": []}` (creating it asks the operator for confirmation, and the desk's own agents cannot create it: if this runs in the desk session, ask the operator to run `/exec-desk:init` in their working session instead) and explain the four guard modes in one line each: `ask` (confirm an irreversible action that no decision covers), `note` (only remark on it), `block` (refuse it), `off`.
7. Check which connectors in this session match `data_sources` and list, per role, what it will be able to read and what is missing.
8. `.exec/` is meant to be committed: it is the state the desk shares between this terminal, runs in the cloud and the Claude app. Ask the operator which they want, shared (the default) or private, then:
   - Either way, make sure `.exec/.gitignore` holds the lines `trace.jsonl`, `*.lock`, `work/`, `.runs/`, `history.md`, `drafts/posts/` and `reviews/` (a local diagnostic, lock files, staff worktrees, run markers, the digest of past sessions, and drafted posts and reviews, which can name a submission under double-blind review). Add the ones that are missing and keep every other line the file already has; never replace the file.
   - Either way, run `git ls-files .exec/trace.jsonl .exec/work .exec/.runs`. A path that is already tracked stays tracked whatever the ignore file says. If anything is listed, say so and, after they agree, run `git rm -r --cached` on exactly those paths. The files stay on disk.
   - Shared: run `git check-ignore -v .exec/profile.json`. If a rule elsewhere, usually `.exec/` in the repository's own `.gitignore`, ignores the desk, the state will never reach a commit or a cloud run. Show the rule and offer to remove that line.
   - Private, and only then: add `.exec/` to the repository's `.gitignore` and tell them that routines in the cloud will start from an empty desk. If `git ls-files .exec` lists anything, tell them, and only after they agree run `git rm -r --cached .exec` (the files stay on disk; the removal is part of their next commit). Say plainly that this does not take the desk's files out of commits that already exist or out of a remote they were pushed to.
9. Offer the two next steps and do neither unasked: `/exec-desk:routines` to schedule what the desk does on its own, and `/exec-desk:embed` to put the desk's files in this repository so cloud runs and teammates get the same team.

Finish with four lines: what the desk now knows, what it cannot see, the suggested first question, and how to talk to the desk in its own terminal (`exd`, after `/exec-desk:setup`).
