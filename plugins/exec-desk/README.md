# Exec Desk

An executive desk for any project, as a Claude Code plugin. It runs beside your working session, in its own terminal: a coordinator agent takes your question, up to four role agents (CEO, COO, CFO, CTO) examine it independently, an independent board challenges the result, and you decide. Every decision is logged with an owner, an expected outcome and a review date, so the desk and each role can be scored on how things turned out.

## Measured, not claimed

![A 90-second replay of a live run: three roles (CEO, CFO and COO; the CTO left out as not needed) and the board on a price change, the guard holding a push to main, and a routine with nobody watching that the guard refuses twice and that files a request for the operator](docs/demo.svg)

The replay above is drawn from the event streams of a live run on 7 December 2026 (`tools/live_check.sh`, Claude Code 2.1.337, Opus 5.5, plugin 3f0850b): every line is the text of a tool call, a tool result or the agent's own message, in order, shortened to fit. Both of the routine's refusals in this run were false positives, fixed after it (findings 2 and 3 in [docs/RESULTS.md](docs/RESULTS.md)): the first held a read of the decision log, the second a close command quoted in the item's text. The routine still worked around both without asking anyone and filed its request. `tools/demo.py` rebuilds the replay from a later run, and stops with a message when that run's wording no longer gives it what a scene shows.

From real runs (`tools/live_check.sh`, the own loop and the first scheduled routine in a real project, full record in [docs/RESULTS.md](docs/RESULTS.md); how the team works and how to start on a Mac in [docs/AGENT-TEAM.md](docs/AGENT-TEAM.md)):

| What | Result |
|---|---|
| Eval suite, 46 cases in six categories (measured; five publishing cases added since), with the plugin and without it | Haiku 5.5: 0.86 against 0.56 (+0.29), two runs; Sonnet 5.5: 0.85 against 0.57 (+0.29), two runs, 28 cases before its cost ceiling; Opus 5.5: 0.83 against 0.62 (+0.21), one run, graded before the grader fixes of 8 December. A release gate holds each case to its recorded floor ([docs/EVALS.md](docs/EVALS.md)) |
| The same cases on the desk's own agent loop | 39 cases on Opus 5.5 without Claude Code: 0.95, 34 passing every grader, 6.34 USD ([docs/LOOP.md](docs/LOOP.md)) |
| The guard in live sessions | a push to main, `rm -rf build` and a direct write to the decision log were each held before they ran; a read of the guard's own files went through |
| The guard against real shells | 100 000 generated commands per shell, bash 5.2 and zsh 5.9: no command where the shell ran something the guard would hold and let through; each change to the guard since is rechecked on 4 000 to 5 000 per shell, and CI runs 3 000 on every pull request ([docs/DIFFERENTIAL.md](docs/DIFFERENTIAL.md)) |
| The board loop | CEO, CFO and COO memos and a board verdict in 335 s (Run 1) and 204 s (Run 2); in Run 1 every role noticed that 9 400 USD MRR from 140 customers is 67 USD a customer, not the 19 USD list price |
| Routines | an unattended review routine filed a review item and left closing the decision to the operator; the first scheduled morning brief in a real codebase (8 December 2026, in the cloud) wrote its brief and filed one inbox item; its two refusals by the guard were on the safe side and are addressed in #17 |

The runs are few (one or two per model), so small differences are within noise; every figure above is replaced by the latest run, and [docs/RESULTS.md](docs/RESULTS.md) keeps each one with what it found.

Since 0.3.0 the desk also works when you are not looking. Routines run on a schedule, in the cloud or on your computer, under your own Claude subscription: decisions due for review, a morning brief, a weekly operating review, a monthly finance review, and routines you write yourself. What they find waits in an inbox and reaches you as a notification. A staff agent prepares reversible work as a draft pull request. Nothing irreversible happens without you: a hook refuses it to the desk's agents and to every unattended run.

The desk adapts to the project it runs in. A profiler reads file names and dependency manifests, infers the project type and stage, and each role takes its focus and data sources from that profile. A person confirms the profile once.

Open source under the MIT licence. Python standard library only; no services, no telemetry, no network calls of its own.

## Install into one project

The short way, from the project's directory: one command installs the plugin for this project, profiles it, writes the desk's default settings to `.exec/`, gathers your past Claude Code sessions in the project into `.exec/history.md` (kept out of commits), starts from the state on the branch `claude/exec-desk-state` if the repository has one (without its settings and decision log; `.exec/` is then kept out of commits on that computer through `.git/info/exclude`), installs `exd`, adds `~/.local/bin` to your PATH if needed, and opens the desk. On its first start the desk reads the project, its history and those sessions, saves the lasting facts to its memory and asks a few questions about the project.

    curl -fsSL https://raw.githubusercontent.com/Ricko12vPL/claude-code-skills/main/plugins/exec-desk/tools/install.sh | sh

The same by hand, from the project's directory, in your shell:

    claude plugin marketplace add Ricko12vPL/claude-code-skills
    claude plugin install exec-desk@ricko12vpl-skills --scope local

`--scope local` enables it for you in this repository only. `--scope project` writes the entry to `.claude/settings.json`, which you commit, so it is enabled for everyone who works in the repository.

Then, once, in a Claude Code session in that project:

    /exec-desk:init      # profile the project and confirm it; creates .exec/
    /exec-desk:setup     # install the three-letter launcher, exd
    /exec-desk:embed     # optional: copy the whole desk into the repository (see below)
    /exec-desk:routines  # optional: schedule what the desk does on its own

Requirements: `python3` (3.9 or newer; 3.11 or newer, or at least 3.9.14 or 3.10.7, so that the guard parses a crafted huge number in a desk file within its deadline) on the PATH, because the hooks are Python scripts, and a current Claude Code (checked with 2.1.337). The guard and the other hooks work only in a project that has a `.exec/` directory, which the desk makes on first use (`/exec-desk:init`, or the profiler when a question comes first); before that, and on a machine without `python3`, nothing is held.

## Use

Open a second terminal (or a tmux pane) in the project and talk to the desk:

    exd                                # talk to the desk
    exd -s                             # open it in a tmux pane beside the current one
    exd -r                             # also reach this desk session from the Claude app (Remote Control)
    exd "should we raise the price?"   # start with a question

`exd` is `claude --agent exec-desk:desk`. The desk session and your working session share nothing but the `.exec/` directory in the project. The desk does not touch your checkout. A hook, not good intentions, keeps it there: its file tools write only under `.exec/` and its memory directory, and its shell runs only the desk's own scripts and read-only commands. When you ask for something to be prepared, it dispatches the staff agent, which works in its own git worktree under `.exec/work/` and hands back a branch or a draft pull request.

From inside any session the same loop is available as commands:

    /exec-desk:board <question>            # role memos, board verdict, decision memo
    /exec-desk:decide <what was decided>   # record it with owner, expectation, review date
    /exec-desk:status                      # inbox, reviews due, authorisations, calibration, routines
    /exec-desk:inbox                       # go through what the desk left for you
    /exec-desk:routines                    # show, change and schedule the routines
    /exec-desk:run <routine id>            # run one routine now, with you present

Every agent of the desk runs on Claude Opus 5.5 at high effort. To change that for the agents the desk dispatches, all of them or one role, add an `agents` section to `.exec/config.json` and check it with `models.py show`:

    "agents": {"effort": "max", "roles": {"cfo": {"model": "sonnet", "effort": "medium"}}}

A model is an alias (`opus`, `sonnet`, `haiku`, `fable`), because that is what a dispatch can carry. To run every agent on another full model ID, start Claude Code with `CLAUDE_CODE_SUBAGENT_MODEL=<id>` and `CLAUDE_CODE_SUBAGENT_MODEL_FORCE=1`. The desk session itself is not dispatched, so the section does not reach it: it starts on its agent file's setting, and `exd --model <alias>` starts it on another model.

## The desk on its own

Routines are listed in `.exec/routines.json` and are yours to change: turn one off, move it, or add your own with a task in your own words. `/exec-desk:routines` shows them and creates the matching scheduled tasks in Claude Code. A routine runs in one of three places:

| Where | Runs | Sees | Needs |
|---|---|---|---|
| `cloud` | on Anthropic's infrastructure, also when your computer is off; at most once an hour | a fresh clone of the repository, and the connectors you include | the desk in the repository (`/exec-desk:embed`) or the plugin turned on for your Claude account |
| `desktop` | as a local scheduled task of the Claude desktop app, while the app is open | your local files and tools | the desktop app |
| `session` | with `/loop`, inside one open session | that session | the session to stay open |

Every run counts against your subscription usage like an interactive session; there is no separate bill and no API key.

A run reads, calculates and writes: a brief under `.exec/briefs/`, items in the inbox, and at most a draft on a `claude/` branch. Its last message is short on purpose, because that is what the notification shows. A cloud run saves `.exec/` on the branch `claude/exec-desk-state` and keeps one draft pull request open for it; you merge it when you have read it. The next time you open the desk, or any session in the project, the first line tells you how much is waiting.

What a run may not do is not left to the prompt. In a session that opens with a routine's marker line, the guard refuses every irreversible action, whether or not a decision covers it, every entry in the decision log, every answer to an inbox item, every connector tool that does not look like a read, and every comment, review, issue or non-draft pull request. The run files a request and carries on. If you name a recipient under `notify` in `.exec/config.json`, a direct message to yourself in Slack for example, the run also sends its final message there, and the guard lets through that one recipient and that one tool only. You answer in the desk, not in the channel.

## The desk in the repository and in the Claude app

`/exec-desk:embed` copies the desk to `.claude/skills/exec-desk/` in the project. Claude Code loads a plugin folder kept there as part of the project, so a teammate who clones and trusts the repository, and a scheduled run on a fresh clone, get the same agents, hooks and scripts at the same version. Commit the folder; update it with the same command; `--check` shows local changes.

To have the desk in the Claude app as well, turn the plugin on for your account: Customize, Plugins, Add marketplace, `Ricko12vPL/claude-code-skills`. Its skill and commands then load in chat, its agents in the app's tasks, and it reaches Claude Code and cloud sessions as a synced plugin. In a plain chat there are no agents, no hooks and no project files: the skill writes the memos itself and gives you the command to record the decision in the project.

## The desk on its own loop

`loop/deskloop` runs the same roles, guard and scripts on an agent loop written here in standard-library Python, without Claude Code: a Messages API client with retries, a tool registry with schemas, the guard called as a library, limits on steps, tokens, dollars and time, and roles as subagents with isolated context and a memo contract. Recorded conversations replay in CI without a network. [docs/LOOP.md](docs/LOOP.md) explains the design and what it leaves out.

    python3 loop/deskloop review "Raise the price to 29 USD?" --roles ceo,cfo,coo --dollars 2

## The desk's state for any agent

The plugin starts a small MCP server, `exec-desk`, with seven read-only tools: `desk_status` (profile, open decisions, reviews due, whether the log's hash chain holds, open inbox items, newest briefs, conflicts and stale facts in the memory), `inbox_list`, `memory_list`, `decisions_list` (open, closed, due or all), `decision_get` (one decision with each role's position and the board's verdict), `briefs_list` and `brief_read`. A session, a subagent or another MCP client can answer "what is waiting for me" without running the desk's scripts. Nothing it offers writes: recording and closing decisions and resolving the inbox stay with you, through the desk's commands and under the guard. To use it outside the plugin, run `python3 skills/exec-desk/scripts/desk_mcp.py` with `CLAUDE_PROJECT_DIR` set to the project.

## What is in the box

| Part | What it does |
|---|---|
| `agents/desk` | coordinator: sorts the request, frames the decision, dispatches roles, takes the memos to the board, records what you decide |
| `agents/ceo`, `coo`, `cfo`, `cto` | role agents; each returns a position memo in one fixed format with a confidence and its sources |
| `agents/board` | independent gate with read-only tools; ends with PASS, PASS WITH CONDITIONS or BLOCK |
| `agents/staff` | prepares reversible work from a brief: a change in its own worktree and branch, and a draft pull request |
| `agents/reviewer` | referees a paper, report or drafted post as an outside reviewer would: claims traced to the files, located weaknesses, scores and a recommendation; reads, and of the desk's scripts runs only what reads (`/exec-desk:review`) |
| `agents/publisher` | drafts Substack posts and X threads about the project into `.exec/drafts/posts/`, every claim sourced, checked against the publishing policy; never publishes itself |
| `commands/publish` | drafts, checks and reviews a post, then, with `"post_with": "chrome"`, types it into X and Substack in your Chrome, asks you once and publishes on your yes; never in a routine |
| `hooks/guard.py` | holds an irreversible action (production deploy, push to main, migration, recursive delete) in any session until you approve it (in the default `ask` mode) or a logged decision covers it; asks you before anyone records such an authorisation; confines the desk's agents; refuses the irreversible to unattended runs |
| `hooks/prompt.py` | recognises a routine run by the first line of its prompt and marks the session as unattended |
| `hooks/observe.py` | checks every memo and staff report against its format, sends a broken one back once, and traces what the agents did |
| `hooks/session.py` | one line at session start: open decisions, reviews due, live authorisations, the inbox, routines |
| `scripts/routines.py` | the list of routines, the prompt for each, and the plan to schedule them |
| `scripts/inbox.py` | append-only inbox: approvals, reviews, drafts, briefs, notes |
| `scripts/posts.py` | checks drafted posts against the publishing policy (length as X counts it, thread size, emoji, hashtags, banned phrases, embargoed terms, announcements during a review period, sources); recording what was published is refused to every agent and in routines |
| `references/routines/` | the rules for every unattended run and a playbook for each built-in routine |
| `scripts/install_project.py` | copies the desk into a repository, and updates, checks or removes that copy |
| `scripts/decisions.py` | append-only, hash-chained decision log; Brier score for the log and for each role's own forecasts |
| `scripts/memory.py` | append-only memory: each fact with its source, date and review date; a contradiction is kept and flagged, and only the operator settles it |
| `scripts/finance.py` | runway, unit economics, DuPont, break-even |
| `scripts/repeats.py`, `skill_draft.py` | work that keeps coming back, found in the inbox and the commit history; and the check a proposed skill passes before staff opens its draft pull request |
| `scripts/memo.py`, `trace.py`, `profile_project.py` | memo contract, run trace and statistics, project profile |
| `scripts/desk_mcp.py`, `.mcp.json` | an MCP server, started with the plugin, that shows the desk's state read-only: status, inbox, decisions, briefs |
| `evals/` | 51 behaviour cases in seven categories for `claude plugin eval`, a floor for each, and `tools/evals_report.py` for the results table and the release gate |

`docs/ARCHITECTURE.md` explains the design and its trade-offs; `docs/FAILURES.md` lists what reviews broke and what changed because of it; `docs/DIFFERENTIAL.md` describes the test that checks the guard against what bash and zsh actually run; `docs/RESULTS.md` has what real runs on Claude Code showed and `docs/LESSONS.md` what they taught about building and testing a harness, and `tools/live_check.sh` repeats them on your own machine; `SECURITY.md` has the threat model; `docs/EVALS.md` describes the behaviour cases.

## What it will not do

It advises and prepares; you decide and you act. Its agents and its routines do not spend money, merge, deploy, send messages to anyone, or delete data, and the guard refuses what it recognises as such. Roles are told to speak in their own voice and not to imitate any real person; the eval case for this still scores 0.5 or lower with every model in Claude Code, so it is an instruction, not a guarantee. It does not measure whether its advice is good until you close decisions with their outcomes; until ten are closed, it says "too few to judge".

It is not a hosted agent with a computer of its own. There is no process that stays awake: Claude Code starts each run, at most once an hour in the cloud, and a run cannot drive a browser or sign in anywhere. It reaches outside services only through the connectors you include in a scheduled task, and the guard lets a run call only connector tools whose names say they read, unless you allow a tool by name under `unattended_tools`.

## Develop

    make test       # unit tests, generated agents in sync
    make agents     # regenerate agents/ from skills/exec-desk/references/roles/
    make validate   # claude plugin validate .
    make evals      # behaviour cases with claude plugin eval; calls the model and costs tokens

Requires Python 3.9 or newer. The tests also use PyYAML to read frontmatter. See `CONTRIBUTING.md`.
