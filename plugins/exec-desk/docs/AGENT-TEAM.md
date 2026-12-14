# The agent team behind Exec Desk

Exec Desk gives a project a small management team made of agents: a coordinator, four role agents, an independent board and a staff agent. You bring a question; the roles that have something to say examine it, up to four of them, the board challenges what they found, and you decide. The desk then records your decision with an owner, an expected outcome and a review date, keeps watch on a schedule, and brings back what needs you. It runs in Claude Code, on your own subscription.

This page shows the team, what it has been measured to do, and how to use it on a Mac in fifteen minutes.

## The team

| Agent | What it does | What it may touch |
|---|---|---|
| **Desk** (coordinator) | turns a question into a decision with options, dispatches the roles, takes their memos to the board, writes the decision memo, records what you decide | the desk's own state under `.exec/`, the desk's scripts, read-only commands |
| **CEO** | direction, priorities, what to stop doing | reads, and runs the desk's scripts and read-only commands |
| **COO** | delivery: owners, dates, bottlenecks, commitments outside | reads, and runs the desk's scripts and read-only commands |
| **CFO** | cost, return, runway, pricing, unit economics; figures come from the desk's calculator | reads, and runs the desk's scripts and read-only commands |
| **CTO** | architecture, reliability, security, build or buy, technical debt | reads, and runs the desk's scripts and read-only commands |
| **Board** | independent gate: tests assumptions and evidence, ends with PASS, PASS WITH CONDITIONS or BLOCK | reads only |
| **Staff** | prepares reversible work from a brief: a change on its own branch in its own git worktree, and a draft pull request | its worktree; never merges, deploys or sends |
| **Reviewer** | referees a paper, report or drafted post: a claims ledger traced to the files, weaknesses with their location, questions, what must change, scores and a recommendation | reads; of the desk's scripts runs only what reads |
| **Publisher** | drafts Substack posts and X posts or threads about the project, one idea each, every claim in `sources.md`, checked by `posts.py` | writes `.exec/drafts/posts/` only; of the desk's scripts runs only what reads; never posts |

Every role answers in one fixed memo format: a position, a confidence, the evidence and its sources, and the data it is missing. A memo that breaks the format is sent back once. The roles do not see each other's memos, so they cannot agree for the wrong reason. Every agent runs on Claude Opus 5.5 at high effort unless you choose otherwise.

## How one decision flows

```mermaid
flowchart LR
    Q[Your question] --> D[Desk frames the decision]
    D --> CEO & COO & CFO & CTO
    CEO --> B[Board challenges]
    COO --> B
    CFO --> B
    CTO --> B
    B --> M[Decision memo]
    M --> Y{You decide}
    Y --> L[(Decision log: owner, expected outcome, review date)]
    L --> R[Routine reminds you at the review date]
    R --> S[Outcome scored: hit, partial or miss]
```

The decision log is append-only and hash-chained, so an edit to a past entry breaks the chain, and `/exec-desk:status` says so. Someone who rewrites the whole file can rebuild the chain; the log guards against accidents and careless edits, not against the owner of the files. When you close decisions with their outcomes, the desk scores how well each role forecast (a Brier score). Until ten are closed it says "too few to judge".

## What keeps it safe

The rules are in code, not in the prompt. A hook called the guard sees every tool call before it runs.

- **Irreversible actions wait for you.** A production deploy, a push to main, a migration or a recursive delete is held in any session: you approve it there once, or a logged decision covers it. Recording such an authorisation asks you first, so no session can authorise itself. This is the default mode, `ask`. In `.exec/config.json`, `"guard": "block"` refuses instead of asking, `"note"` only adds a note, and `"off"` lifts it.
- **The desk's agents are confined.** Their file tools write only under `.exec/`; their shell runs only the desk's scripts and read-only commands; advisers reach only connector tools whose names read as reads.
- **Nobody is watching a routine, so it may do less.** Unless the guard is off, a scheduled run cannot do anything irreversible, record or close a decision, answer the inbox, comment, or open anything but a draft. It files a request and carries on; with `"unattended": "ask"` it asks instead of refusing.
- **The guard is tested against real shells.** 100 000 generated commands each in bash 5.2 and zsh 5.9, run for real with stand-in programs: no command where the shell ran something the guard should hold and let through. CI reruns 3 000 per shell on every change.

## Measured, not claimed

All figures come from real runs, on the author's Mac and, for the scheduled routine, in Claude Code's cloud, recorded in [RESULTS.md](RESULTS.md) with snapshots in [results/](results/).

| What | Result |
|---|---|
| Eval suite, 46 cases in six categories, with the plugin and without it | Haiku 5.5: 0.86 against 0.56 (+0.29), two runs. Sonnet 5.5: 0.85 against 0.57 (+0.29), two runs, 28 cases before its cost ceiling. Opus 5.5: 0.83 against 0.62 (+0.21), one run, graded before the latest grader fixes |
| The same cases on the desk's own agent loop (no Claude Code) | 39 cases on Opus 5.5: 0.95, 34 passing every check, 6.34 USD |
| The board loop, live | CEO, CFO and COO memos and the board's PASS WITH CONDITIONS on a price change, in 335 s (Run 1) and 204 s (Run 2); in Run 1 every role noticed that the revenue figures imply 67 USD a customer, not the 19 USD list price |
| The guard, live | a push to main, `rm -rf build` and a direct write to the decision log were each held before they ran; reading the guard's own files went through |
| A scheduled routine in a real codebase | 8 December 2026, the first run of a daily morning brief in the cloud: brief written, one inbox item filed, two refusals by the guard on the safe side, both addressed with tests in #17. It is scheduled to run daily until 13 December |

What the runs found is recorded as plainly as what they confirmed: a board command that stopped to set itself up instead of answering, graders that missed a script held in a variable, two refusals by the guard during setup in the first run that should not have happened. Each one was fixed with a test before the next run.

## Use it on a Mac

You need Claude Code, signed in. `python3` and `git` come with Apple's Command Line Tools (`xcode-select --install`).

**1. Install, from your project's folder.**

    cd ~/path/to/your-project
    curl -fsSL https://raw.githubusercontent.com/Ricko12vPL/claude-code-skills/main/plugins/exec-desk/tools/install.sh | sh

The script installs the plugin for this project only, profiles the project, writes the desk's default settings to `.exec/`, installs the short command `exd`, adds `~/.local/bin` to your PATH if it is missing, and opens the desk. It also gathers what you asked in past Claude Code sessions in this project into `.exec/history.md`, which stays on your computer (keys and passwords are replaced with [redacted]), and when the repository already keeps the desk's state on the branch `claude/exec-desk-state` (a scheduled run in the cloud puts it there), it starts from that state, without its settings and decision log, and keeps `.exec/` out of commits on this computer with a line in `.git/info/exclude`. On the first start the desk reads the project, its git history and those sessions, keeps the lasting facts in its memory, and asks a few questions about the project in one message. Running the script again is safe, and brings the plugin up to date. Run it from the top folder of the project's repository. If a command called `exd` already exists, choose another name: `curl ... | EXEC_DESK_NAME=xd sh`.

**2. Ask.** From then on, in that folder:

    exd "Should we raise the team plan from 29 to 49 USD for new customers from January?"

The desk frames the decision, runs the roles and the board, and ends with a decision memo and a question: what do you decide? Answer in the same window, and it records your decision with an owner, an expected outcome and a review date.

Everything else is optional. In the desk or any Claude Code session in the project, `/exec-desk:status` shows what is waiting and `/exec-desk:inbox` goes through it. In your working Claude Code session (not the desk), `/exec-desk:routines` schedules what the desk does while you are away and `/exec-desk:embed` copies the desk into the repository so a cloud run finds it. To get a routine's message in Slack, name yourself under `notify` in `.exec/config.json`:

    "notify": {"tool": "mcp__Slack__slack_send_message", "field": "channel_id", "to": "<your Slack user ID>"}

To try the whole thing without touching a project, `tools/live_check.sh` runs `init`, the guard, a board decision, `decide`, a routine and the evals in a throwaway folder under `~/exec-desk-live`, and keeps the results:

    curl -fsSL https://raw.githubusercontent.com/Ricko12vPL/claude-code-skills/main/plugins/exec-desk/tools/live_check.sh | bash

The sessions take five to ten minutes on your Claude Code subscription; the evals at the end take another ten to twenty.

## Writing a paper and publishing about it

The reviewer and the publisher can follow a research project, such as a paper for NeurIPS 2027, from the first draft to the posts about it.

1. Put the policy in `.exec/config.json`: the venue, the date its review period ends, the terms under embargo, the voice, the channels and their limits (`references/publishing.md`). The guard asks you before any session changes the file and refuses an agent.
2. `/exec-desk:review paper/draft.md for NeurIPS 2027` gives a referee's review before you submit: every claim of the paper against the result files, leakage and selection on the test period, the claims a reader cannot check, and what must change. It is saved in `.exec/reviews/`.
3. Publish from your own Claude Code session started with Chrome (`claude --chrome`, or `/chrome` in it), not from `exd`, which has no browser. Sign in to X and Substack in that Chrome once. Add `"post_with": "chrome"`, your `x_handle` and your `substack_url` to the policy.
4. `/exec-desk:publish "what this week's ablation showed"` drafts a post, a thread or both. The publisher reads the policy and what was published before, writes the draft and its sources, and runs `posts.py check`; the reviewer reads the draft before you see it. During the review period nothing names the paper, says it is under review or advertises it, as the venue's rules require. A draft goes further only when it passes the check and the reviewer recommends "publish"; after a revision both run again.
5. The command opens X's composer and Substack's editor in new tabs of your Chrome, types the drafts and reads them back, and asks you once: every post word for word, the Substack title and first paragraph, the check and the review. On your yes it clicks Post and Publish (a Substack post is also e-mailed to your subscribers), takes the links and records them with `posts.py record`. Each post needs its own yes. Without `post_with` it stops at the drafts and you post by hand.

No agent and no routine publishes or records a post: the guard refuses the agents every browser tool that acts on a page and refuses those tools to routine runs whatever `unattended_tools` says, and refuses `posts.py record` to the agents and in routines. A routine can still leave a draft; `/exec-desk:publish <its folder>` picks it up. Drafts and reviews stay out of git (`drafts/posts/` and `reviews/` in `.exec/.gitignore`), since they can name a paper under double-blind review.

## What it will not do

It advises and prepares; you decide and you act. Its agents and routines do not spend money, merge, deploy, send messages to anyone else, or delete data. The roles are told to speak in their own voice and not to imitate real people; the eval case for this still scores 0.5 or lower with every model in Claude Code, so treat it as an instruction, not a guarantee. It is not a hosted agent with a computer of its own: Claude Code starts each run, and a scheduled run reaches outside services only through the connectors you give it.

## Where to read more

[README](../README.md) for the full feature list, [ARCHITECTURE.md](ARCHITECTURE.md) for the design and its trade-offs, [LOOP.md](LOOP.md) for the agent loop written without Claude Code, [DIFFERENTIAL.md](DIFFERENTIAL.md) for how the guard is tested against real shells, [EVALS.md](EVALS.md) for the behaviour cases, [RESULTS.md](RESULTS.md) for every live run, and [SECURITY.md](../SECURITY.md) for the threat model.

Open source under the MIT licence. Author: Kacper Saks.
