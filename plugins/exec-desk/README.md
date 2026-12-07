# Exec Desk

An executive desk for any project, as a Claude Code plugin. It runs beside your working session, in its own terminal: a coordinator agent takes your question, four role agents (CEO, COO, CFO, CTO) examine it independently, an independent board challenges the result, and you decide. Every decision is logged with an owner, an expected outcome and a review date, so the desk and each role can be scored on how things turned out.

The desk adapts to the project it runs in. A profiler reads file names and dependency manifests, infers the project type and stage, and each role takes its focus and data sources from that profile. A person confirms the profile once.

Open source under the MIT licence. Python standard library only; no services, no telemetry, no network calls of its own.

## Install into one project

From the project's directory, in your shell:

    claude plugin marketplace add Ricko12vPL/claude-code-skills
    claude plugin install exec-desk@ricko12vpl-skills --scope local

`--scope local` enables it for you in this repository only. `--scope project` writes the entry to `.claude/settings.json`, which you commit, so it is enabled for everyone who works in the repository.

Then, once, in a Claude Code session in that project:

    /exec-desk:init      # profile the project and confirm it; creates .exec/
    /exec-desk:setup     # install the three-letter launcher, exd

Requirements: `python3` (3.9 or newer) on the PATH, because the hooks are Python scripts, and a current Claude Code (checked with 2.1.337). The guard and the other hooks work only in a project that has a `.exec/` directory, which `/exec-desk:init` creates; before that, and on a machine without `python3`, nothing is held.

## Use

Open a second terminal (or a tmux pane) in the project and talk to the desk:

    exd                                # talk to the desk
    exd -s                             # open it in a tmux pane beside the current one
    exd "should we raise the price?"   # start with a question

`exd` is `claude --agent exec-desk:desk`. The desk session and your working session share nothing but the `.exec/` directory in the project. The desk does not touch product code. A hook, not good intentions, keeps it there: its file tools write only under `.exec/` and its memory directory, and its shell runs only the desk's own scripts and read-only commands.

From inside any session the same loop is available as commands:

    /exec-desk:board <question>            # role memos, board verdict, decision memo
    /exec-desk:decide <what was decided>   # record it with owner, expectation, review date
    /exec-desk:status                      # reviews due, authorisations, calibration, statistics

## What is in the box

| Part | What it does |
|---|---|
| `agents/desk` | coordinator: sorts the request, frames the decision, dispatches roles, takes the memos to the board, records what you decide |
| `agents/ceo`, `coo`, `cfo`, `cto` | role agents; each returns a position memo in one fixed format with a confidence and its sources |
| `agents/board` | independent gate with read-only tools; ends with PASS, PASS WITH CONDITIONS or BLOCK |
| `hooks/guard.py` | holds an irreversible action (production deploy, push to main, migration, recursive delete) in any session until a logged decision covers it; asks you before anyone records such an authorisation; confines the desk's agents |
| `hooks/observe.py` | checks every memo against the format, sends a broken one back once, and traces what the agents did |
| `hooks/session.py` | one line at session start: open decisions, reviews due, live authorisations |
| `scripts/decisions.py` | append-only, hash-chained decision log; Brier score for the log and for each role's own forecasts |
| `scripts/finance.py` | runway, unit economics, DuPont, break-even |
| `scripts/memo.py`, `trace.py`, `profile_project.py` | memo contract, run trace and statistics, project profile |
| `evals/` | eight behaviour cases for `claude plugin eval` |

`docs/ARCHITECTURE.md` explains the design; `SECURITY.md` has the threat model.

## What it will not do

It advises; you decide. Its agents do not spend money, deploy, send messages to people outside the session, or delete data, and the guard refuses them if they try. Roles speak in their own voice and do not imitate any real person. It does not measure whether its advice is good until you close decisions with their outcomes; until ten are closed, it says "too few to judge".

## Develop

    make test       # unit tests, generated agents in sync
    make agents     # regenerate agents/ from skills/exec-desk/references/roles/
    make validate   # claude plugin validate .
    make evals      # behaviour cases with claude plugin eval; calls the model and costs tokens

Requires Python 3.9 or newer. The tests also use PyYAML to read frontmatter. See `CONTRIBUTING.md`.
