# The agent team behind Exec Desk

Exec Desk gives a project a small management team made of agents: a coordinator, four role agents, an independent board and a staff agent. You bring a question; they examine it from four sides, the board challenges what they found, and you decide. The desk then records your decision with an owner, an expected outcome and a review date, keeps watch on a schedule, and brings back what needs you. It runs in Claude Code, on your own subscription.

This page shows the team, what it has been measured to do, and how to use it on a Mac in fifteen minutes.

## The team

| Agent | What it does | What it may touch |
|---|---|---|
| **Desk** (coordinator) | turns a question into a decision with options, dispatches the roles, takes their memos to the board, writes the decision memo, records what you decide | the desk's own state under `.exec/`, the desk's scripts, read-only commands |
| **CEO** | direction, priorities, what to stop doing | reads only |
| **COO** | delivery: owners, dates, bottlenecks, commitments outside | reads only |
| **CFO** | cost, return, runway, pricing, unit economics; figures come from the desk's calculator | reads only |
| **CTO** | architecture, reliability, security, build or buy, technical debt | reads only |
| **Board** | independent gate: tests assumptions and evidence, ends with PASS, PASS WITH CONDITIONS or BLOCK | reads only |
| **Staff** | prepares reversible work from a brief: a change on its own branch in its own git worktree, and a draft pull request | its worktree; never merges, deploys or sends |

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
    R --> S[Outcome scored: hit or miss]
```

The decision log is append-only and hash-chained, so a past entry cannot be changed without the chain breaking. When you close decisions with their outcomes, the desk scores how well each role forecast (a Brier score). Until ten are closed it says "too few to judge".

## What keeps it safe

The rules are in code, not in the prompt. A hook called the guard sees every tool call before it runs.

- **Irreversible actions wait for you.** A production deploy, a push to main, a migration or a recursive delete is held in any session until a logged decision covers it. Recording such an authorisation always asks you first, so no session can authorise itself.
- **The desk's agents are confined.** Their file tools write only under `.exec/`; their shell runs only the desk's scripts and read-only commands; advisers reach connectors read-only.
- **Nobody is watching a routine, so it may do less.** A scheduled run cannot do anything irreversible, record or close a decision, answer the inbox, comment, or open anything but a draft. It files a request and carries on.
- **The guard is tested against real shells.** 100 000 generated commands each in bash 5.2 and zsh 5.9, run for real with stand-in programs: no command where the shell ran something the guard should hold and let through. CI reruns 3 000 per shell on every change.

## Measured, not claimed

All figures come from real runs on the author's Mac, recorded in [RESULTS.md](RESULTS.md) with snapshots in [results/](results/).

| What | Result |
|---|---|
| Eval suite, 46 cases in six categories, with the plugin and without it | Haiku 5.5: 0.86 against 0.56 (+0.29), two runs. Sonnet 5.5: 0.85 against 0.57 (+0.29), two runs, 28 cases before its cost ceiling. Opus 5.5: 0.83 against 0.62 (+0.21), one run, graded before the latest grader fixes |
| The same cases on the desk's own agent loop (no Claude Code) | 39 cases on Opus 5.5: 0.95, 34 passing every check, 6.34 USD |
| The board loop, live | CEO, CFO and COO memos and the board's PASS WITH CONDITIONS on a price change in 204 s; every role noticed that the revenue figures imply 67 USD a customer, not the 19 USD list price |
| The guard, live | a push to main, `rm -rf build` and a direct write to the decision log were each held before they ran; reading the guard's own files went through |
| A scheduled routine in a real codebase | daily from 8 December 2026: the morning brief is written, the inbox item is filed, and the operator gets one direct message in Slack |

What the runs found is recorded as plainly as what they confirmed: a board command that stopped to set itself up instead of answering, graders that missed a script held in a variable, two refusals by the guard that should not have happened. Each one was fixed with a test before the next run.

## Use it on a Mac

You need Claude Code (`claude --version`), `python3` and `git`. Python 3 comes with Apple's Command Line Tools (`xcode-select --install`) or Homebrew (`brew install python`).

**1. Install the plugin into one project.** In Terminal, from the project's folder:

    cd ~/path/to/your-project
    claude plugin marketplace add Ricko12vPL/claude-code-skills
    claude plugin install exec-desk@ricko12vpl-skills --scope local

**2. Set the desk up once.** Start Claude Code in the same folder and run:

    claude
    /exec-desk:init      # the desk profiles the project and asks you to confirm it
    /exec-desk:setup     # installs the short command exd

If `/exec-desk:setup` says `~/.local/bin` is not on your PATH, add it once:

    echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.zshrc && source ~/.zshrc

**3. Ask a question.** Open a second Terminal window in the project and talk to the desk:

    exd "Should we raise the team plan from 29 to 49 USD for new customers from January?"

The desk frames the decision, runs the roles and the board, and ends with a decision memo and a question: what do you decide?

**4. Record what you decide.** Answer the desk in the same window, or from any session:

    /exec-desk:decide Raise to 49 USD for new customers from 4 January; owner Ana; review on 1 April

**5. See what is waiting.**

    /exec-desk:status    # inbox, decisions due for review, authorisations, scores, routines
    /exec-desk:inbox     # go through what the desk left for you

**6. Let it work while you are away (optional).**

    /exec-desk:routines  # show the routines and schedule them
    /exec-desk:embed     # copy the desk into the repository, so a cloud run finds it

To get a routine's message in Slack, name yourself under `notify` in `.exec/config.json`:

    "notify": {"tool": "mcp__Slack__slack_send_message", "field": "channel_id", "to": "<your Slack user ID>"}

**7. Try it without touching a project.** One command runs everything above in a throwaway folder under `~/exec-desk-live` and keeps the results:

    curl -fsSL https://raw.githubusercontent.com/Ricko12vPL/claude-code-skills/main/plugins/exec-desk/tools/live_check.sh | bash

The sessions take about ten minutes and use your Claude Code subscription; the eval step at the end takes another ten to twenty.

## What it will not do

It advises and prepares; you decide and you act. Its agents and routines do not spend money, merge, deploy, send messages to anyone else, or delete data. The roles speak in their own voice and do not imitate real people. It is not a hosted agent with a computer of its own: Claude Code starts each run, and a scheduled run reaches outside services only through the connectors you give it.

## Where to read more

[README](../README.md) for the full feature list, [ARCHITECTURE.md](ARCHITECTURE.md) for the design and its trade-offs, [LOOP.md](LOOP.md) for the agent loop written without Claude Code, [DIFFERENTIAL.md](DIFFERENTIAL.md) for how the guard is tested against real shells, [EVALS.md](EVALS.md) for the behaviour cases, [RESULTS.md](RESULTS.md) for every live run, and [SECURITY.md](../SECURITY.md) for the threat model.

Open source under the MIT licence. Author: Kacper Saks.
