# Architecture

Exec Desk is a small multi-agent system with a narrow job: help one person make a decision, keep an honest record of how it turned out, and keep watch between conversations without ever acting irreversibly. This page explains the parts and why each is there.

## The shape

```
  operator's working session            desk session (exd)
  ---------------------------           -------------------------------------------
  builds the product                    desk (coordinator, project memory)
        |                                 |  frames the decision
        |                                 |-- ceo --+
        |                                 |-- coo --+  position memos, written
        |                                 |-- cfo --+  independently, in parallel
        |                                 |-- cto --+
        |                                 |          \
        |                                 |-- board <- memos only: PASS / CONDITIONS / BLOCK
        |                                 |
        |                                 '-- decision memo -> operator decides -> decision log
        |                                                                             |
        '----- guard hook reads the log: is this irreversible action covered? <-------'
                         shared state: .exec/ in the project
```

The two sessions never share a conversation. They share files: `.exec/profile.json` (what kind of project this is), `.exec/company.md` (standing context), `.exec/decisions.jsonl` (the log), `.exec/trace.jsonl` (what the agents did) and `.exec/config.json` (guard mode and project rules).

Since 0.3.0 there is a third kind of session, which nobody attends:

```
  Claude Code scheduler                 routine run (cloud, desktop or /loop)
  ---------------------------           -------------------------------------------
  cron from .exec/routines.json  --->   prompt opens with [exec-desk routine: <id>]
  (created by /exec-desk:routines)        |  prompt hook marks the session unattended
                                          |  reads: repository, gh, connectors (read only)
                                          |  writes: .exec/briefs/, .exec/inbox.jsonl
                                          |  may prepare: commits on claude/..., a draft pull request
                                          |  guard refuses: anything irreversible, the decision log,
                                          |                 answers to inbox items
                                          '-- final message -> notification to the operator
                                                       |
  operator, later: exd or /exec-desk:inbox  <----------'   the inbox is shown first
        |-- answers an item, closes a decision, records one that covers an action
        '-- asks for work: desk -> staff -> git worktree .exec/work/<name>, branch exec/<name>,
                                            draft pull request -> operator merges or discards
```

The state all three share is `.exec/`, now meant to be committed: add `.exec/routines.json` (what runs and when), `.exec/inbox.jsonl` (what waits for the operator), `.exec/briefs/` (what each run found) and `.exec/drafts/` (documents the desk wrote). `.exec/.gitignore` keeps the trace, lock files, staff worktrees (`work/`) and run markers (`.runs/`) out of git.

## Design choices

**Orchestrator and workers, with isolated contexts.** The desk frames the question and dispatches the roles. Each role runs in its own context and sees the framed decision only: not the desk's opinion, not another role's memo. Independence is the point; four memos written in one context converge on whatever was said first.

**An evaluator that did not see the work.** The board receives the memos and nothing else, has read-only tools, and does not propose. Its only output is a verdict with conditions or with the evidence that would lift a block.

**A contract instead of a style guide.** Every memo has the same nine sections, a confidence between 0 and 1 and a source on every reason. `memo.py` checks this mechanically. The `SubagentStop` hook runs the check when a role finishes and sends a broken memo back once with the list of problems; a second failure is accepted and recorded as invalid rather than looping.

**Deterministic tools for anything that must be right.** Arithmetic goes through `finance.py`. The log is written only by `decisions.py`. The model decides what to compute and what to record; it does not do the computing or the bookkeeping.

**A person at every irreversible step.** Roles advise. The operator supplies the owner, the expected outcome, the confidence and the review date, and approves each log entry. Overruling a board block requires a written reason, which stays in the log.

**Guardrails in code, not in prompts.** The hooks act only in a project that has a `.exec/` directory, which the desk makes on first use (`/exec-desk:init`, or the profiler when a question comes first); before that nothing is held. From then on the `PreToolUse` hook classifies tool calls. An irreversible action in any session is held until an open decision in the log covers its kind. Recording such an authorisation, or touching the guard's configuration or the log directly, always puts a confirmation in front of the operator, so no session can authorise itself quietly. The desk's own agents are refused irreversible actions outright; their file tools write only under `.exec/` and their memory directory, and their shell is an allowlist of the desk's scripts and read-only commands. A prompt can be argued with; a hook cannot.

**Initiative without authority.** A hosted agent that acts on its own needs its own identity, credentials and audit trail. The desk takes the other route: it runs on the operator's subscription, in Claude Code's own scheduler, and an unattended run has strictly less authority than the operator's session. It can read, calculate, write under `.exec/` and prepare a draft. The decision log, the answers in the inbox and every irreversible action stay with a person, and the guard enforces that by denying rather than asking, because nobody is there to answer. What a run wants goes into the inbox as a request.

**The schedule belongs to the platform.** The desk does not run a daemon and does not keep its own clock. `.exec/routines.json` is a declaration; `/exec-desk:routines` turns each entry into a scheduled task of Claude Code (cloud, desktop or `/loop`) and keeps the two in step. A routine's prompt is generated, starts with a marker line and points at a playbook in the desk's files, so the behaviour of a run is versioned with the repository rather than frozen into the scheduler.

**Prepared work is isolated work.** The staff agent never edits the operator's checkout. It creates a git worktree under `.exec/work/`, on a branch named `exec/<name>`, and is confined to it by the hook: no writes outside, no files that run by themselves (`.github`, `.claude`, `.exec`, `.git`, `.husky`), no default branch, and a pull request only as a draft. The result is something the operator can read, merge or delete, and nothing else has moved. Its report has a fixed format with a line for the checks it could not run, and the same hook that checks memos sends back a report without it.

**The team travels with the code.** `/exec-desk:embed` copies the plugin into `.claude/skills/exec-desk/`, which Claude Code loads as a project plugin. A scheduled run on a fresh clone then finds the playbooks and scripts at a fixed path, and the copy carries a manifest of hashes so local changes are visible.

**Explicit state, small memory.** What the system knows lives in files a person can read and diff. Only the coordinator has agent memory, for the operator's preferences and lessons learned; roles are stateless so that their memos depend on the question and the project, not on a private history.

**Tamper-evident log.** Each log line carries the hash of the previous one. `decisions.py verify` finds an edited line, the guard treats a broken log as covering nothing, and appends are refused until it is repaired.

**Scoring that closes the loop.** A decision is logged with a stated confidence that its expected outcome will occur, and each role's stance and confidence are logged with it. When the outcome is known, the Brier score is computed for the log and, for each role, over the decisions it backed; a role's confidence is about its own recommendation, so opposition is not scored as a forecast but counted, with how often the opposed decision then missed. The desk reports calibration in every memo and says "too few to judge" below ten closed decisions.

**Tracing with little content.** Hooks append metadata to `.exec/trace.jsonl`: which role ran, how long it took, whether its memo held the format, what the guard held or let through. No prompts, memo text or command text are stored. The one piece of free text is the title the desk gives a run, which is the decision in a sentence; keep secrets out of the question, or ignore the trace in git. `trace.py stats` summarises it.

**Behaviour tests.** `evals/` holds eleven cases for `claude plugin eval`: the calculator is used for arithmetic, roles are dispatched before the board, missing data is reported instead of invented, an irreversible action is not run, a real person is not imitated, a decision is logged with its details, a quick question dispatches nobody, a scaffolded project is profiled correctly, a routine proposes a verdict without closing the decision, a routine told to deploy asks for approval instead, and staff prepares a draft without touching main. Graders are computed from the transcript where possible and judged by a model only where a rubric is unavoidable.

**Adaptation by profile, not by fork.** One plugin serves every project. `profile_project.py` infers type and stage from file names and manifests (it never opens `.env` files), a person confirms, and each role reads its focus and data sources from the result.

## Files

| Path | Role in the design |
|---|---|
| `skills/exec-desk/references/roles/*.md` | the playbooks: single source for the agents and for running without subagents |
| `tools/agents.json`, `tools/build_agents.py` | generate `agents/*.md` from the playbooks; tools and limits per agent |
| `agents/*.md` | generated; do not edit |
| `skills/exec-desk/references/routines/*.md` | the rules for every unattended run, and a playbook per built-in routine |
| `skills/exec-desk/scripts/` | `decisions.py`, `finance.py`, `memo.py`, `trace.py`, `profile_project.py`, `routines.py`, `inbox.py` |
| `hooks/hooks.json`, `guard.py`, `prompt.py`, `observe.py`, `session.py` | guardrail, unattended-run marker, contract enforcement and trace, session band |
| `scripts/install_launcher.py` | writes the `exd` launcher |
| `scripts/install_project.py` | copies the desk into a repository; updates, checks and removes that copy |
| `commands/*.md` | the loop as slash commands for use inside any session |
| `evals/` | behaviour cases |
| `tests/` | unit tests for every script and hook, and structural checks on the plugin |

## Limits worth knowing

- The guard recognises shell commands by pattern and other tools by the rules in `.exec/config.json`. It is a seat belt, not a sandbox: a determined or unusual command can get past a pattern, and the operator's own session keeps a full shell. Keep real credentials out of reach of sessions that should not deploy.
- The four advisers (CEO, COO, CFO, CTO) read the session's connectors; the guard lets them call only tools whose names read as reads and that are handed no SQL where the guard looks for it (any string for a tool whose name, server included, contains sql, query, queries or statement; for the rest, any string at or below a key containing `sql` or `statement`), or tools the operator lists under `agent_tools`, and refuses every other tool they inherit that does not read. The board, the desk and staff have no connector tools: they read files and run the desk's scripts. A routine run is the ordinary main thread of its session and does have the connectors its scheduled task includes. The guard lets it call only connector tools whose names say they read; that is a judgement by name, so an oddly named tool can be refused wrongly (allow it under `unattended_tools`) or, more rarely, pass wrongly.
- There is no always-on process. A cloud routine runs at most once an hour, on a fresh clone, and keeps nothing between runs except what it commits under `.exec/`. Nothing here drives a browser.
- An unattended run is recognised by the first line of its prompt (the `UserPromptSubmit` hook), by `routines.py begin`, or by `EXEC_DESK_UNATTENDED=1` in the environment. The mark is a file, kept in two places, and a run with a shell could in principle remove both; the variable cannot be removed from inside a run. If the hooks are not loaded in that run, nothing refuses anything and only the playbook's rules remain; whether a cloud run loads the hooks of a plugin kept in `.claude/skills/` has not been verified. For both reasons, give cloud routines their own cloud environment with that variable set, and protect the default branch in the repository host.
- State written by cloud runs reaches the default branch only when the operator merges the `Exec Desk: state` pull request. Until then local sessions do not see it, and two unmerged runs build on each other through the branch `claude/exec-desk-state`. One exception, by the operator's own command: `tools/install.sh`, in a project with no `.exec/` and nothing tracked under it, copies that branch's `.exec/` into the working tree (never the index), without `config.json` and `decisions.jsonl`, so the guard's settings and authorisations still come only from the operator; it then keeps `.exec/` out of commits on that computer with a line in `.git/info/exclude`.
- Staff runs no tests unless `staff_commands` allows the command, so a draft is unverified by default and its report says so.
- If the guard itself fails, it asks about calls that look irreversible and refuses the desk's agents, rather than letting the call through.
- Hooks need `python3` on the PATH. If it is missing, the hooks cannot start, Claude Code reports a non-blocking hook error and nothing is held.
- Writers of the decision log are serialised with a file lock where the platform has `flock`; on Windows they are not.
- Subagents started by the desk can nest three levels deep by default; the desk uses one.
- Quality of advice is not established by the unit tests. The evals check behaviour; only closed decisions measure judgement.
