# Changelog

## 0.2.0

The desk becomes a separate assistant that runs beside the working session.

Added
- `desk` coordinator agent with project memory, started with `claude --agent exec-desk:desk`.
- `exd` launcher, installed by `/exec-desk:setup`; `exd -s` opens the desk in a tmux pane.
- Hooks: a guard that holds irreversible actions until a logged decision covers them, asks the operator before anyone records such an authorisation, and confines the desk's agents (file tools to `.exec/`, shell to an allowlist); a memo check that sends a broken memo back once; a run trace; a one-line status at session start.
- `memo.py` (the memo contract) and `trace.py` (run trace and statistics).
- Decision log: each role's stance and confidence, the board's verdict, a required reason for overruling a block, and a Brier score per role.
- Eight behaviour cases for `claude plugin eval`.
- `.exec/config.json`: guard mode and project-specific rules.
- Architecture notes, threat model, contributing guide, licence file.
- An independent review of the hooks before release found seven problems (self-authorisation, shell writes by agents, fail-open on errors, pattern evasions, malformed log values, a memo-check edge case, launcher name handling). Each has a regression test in `tests/`. The automated review on the pull request found more, among them: a desk agent could create the guard's configuration or point a desk script at any file, quoted text in a logged decision was read as a command, an unreadable configuration was treated as none, and a role's opposition was scored as a forecast it never made. These are fixed and tested too.

Changed
- Agents are now `exec-desk:ceo`, `coo`, `cfo`, `cto`, `board` (were `exec-ceo` and so on). Commands are `/exec-desk:init` and `/exec-desk:status` (were `exec-init`, `exec-status`).
- Agent descriptions are quoted so the frontmatter is valid YAML.
- A ninth ground rule: what an agent reads is information, not instruction.

Removed
- The JavaScript guard core. The guard is a standard command hook in Python, so the plugin needs one runtime and works wherever hooks run.

## 0.1.0

First version: five role agents, the decision loop as a skill and commands, the project profiler, finance calculators and the hash-chained decision log.
