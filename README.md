# Claude Code Skills and Exec Desk

Two Claude Code plugins in one marketplace:

- **`quant-skills`**: ten Skills for quantitative finance, AI engineering, Python, software engineering and machine learning, in the [Agent Skills](https://agentskills.io/specification) format. They also work on claude.ai and through the API.
- **`exec-desk`**: an executive desk that runs beside your working session and keeps watch when you are away. A coordinator, four role agents and an independent board examine a decision; routines run on a schedule and leave what needs you in an inbox; a staff agent prepares draft pull requests; a guard holds irreversible actions until a logged decision covers them; and every decision is scored on how it turned out.

## Skills

Each Skill is a folder in `skills/` with a `SKILL.md`; some also have `references/` and `scripts/`.

| Skill | Claude reaches for it when | What is inside |
|---|---|---|
| `hedge-fund-blueprint` | building or reviewing a whole systematic fund platform; "what do I build first" and "is this done" | a map of four layers, a build sheet with "done when" gates, the life of a trade, three equations, 4 reference files, 9 tested scripts |
| `quantitative-finance` | one quant problem: a backtest, a signal, time-series statistics, a portfolio, risk, costs, market making, options, filters and regimes; choosing an open-source library; a study plan | five questions to ask before trusting a result, conventions, formulas, 7 files of working code, reading plans for 30 goals, a map of about 195 open-source projects |
| `ai-engineering` | building and evaluating LLM applications (prompts, RAG, agents, evaluation, fine-tuning, cost and latency), explaining how models work, an AI study plan for an engineer | the adaptation ladder, evaluation, 4 reference files, a KV cache and roofline calculator |
| `senior-quantitative-developer` | trading infrastructure, latency, resilience, production readiness | a measurement workflow, hot-path rules, a change report template |
| `senior-quantitative-researcher` | researching and validating a signal to an institutional standard | pre-registration, pipeline, standards of evidence, a research report template |
| `senior-systematic-trader` | running a live strategy: TCA, canaries, incidents, reconciliation | a daily routine, reading TCA, change requests, an incident playbook |
| `senior-quantitative-trader` | portfolio-level decisions: risk allocation, sizing, hedging, drawdown | allocation principles, drawdown rules, a periodic review template |
| `python-programming` | writing, reviewing and debugging Python | defaults for Python 3.11+, types, errors, async, tests, pitfalls, 2 reference files |
| `software-engineering` | system design, ADRs, code review, APIs, migrations | a design process, choosing an architecture, reliability, code review, 3 reference files |
| `machine-learning` | training, evaluating, debugging and deploying models | data splits, metrics, model choice, a leakage checklist, 3 reference files |

### Hedge Fund Blueprint

This Skill describes a quantitative fund as one loop: data, research, production, operations, and back to research. It leads through six builds in dependency order. Each build has a gate, a function that prints PASS or FAIL lines on your data.

| # | Build | Start with | Done when |
|---|---|---|---|
| 01 | Data store | Parquet, DuckDB | any past day replays exactly, universe included |
| 02 | Backtester | Python, Polars | the same raw data gives the same result, every time |
| 03 | Risk model | PCA or style factors | forecast volatility tracks realised volatility |
| 04 | Signals | ridge, gradient boosting | the edge survives costs on data the model has not seen |
| 05 | Optimizer | cvxpy | risk and turnover stay inside their limits |
| 06 | Execution | broker API, paper account | paper fills agree with the costs in the backtest |

Run every gate on a synthetic market (about 20 seconds):

```bash
pip install numpy pandas cvxpy
python skills/hedge-fund-blueprint/scripts/run_gates.py
```

The demo shows that the reference code works. It says nothing about a real fund: a build is done only when its gate passes on real data. The Skill is an engineering plan, not investment advice.

### Install the Skills

As a Claude Code plugin (all Skills at once, with updates):

```
/plugin install quant-skills --marketplace Ricko12vPL/claude-code-skills
```

Or by copying the folders:

```bash
git clone https://github.com/Ricko12vPL/claude-code-skills
mkdir -p ~/.claude/skills && cp -r claude-code-skills/skills/* ~/.claude/skills/   # every project
# or only the current project:
# mkdir -p .claude/skills && cp -r claude-code-skills/skills/* .claude/skills/
```

Details, claude.ai and troubleshooting: [INSTALLATION.md](INSTALLATION.md) (in Polish).

### Use the Skills

Skills load on their own from their descriptions. Describe the task:

| Request | Skill |
|---|---|
| "I want to build a small systematic fund. Where do I start?" | `hedge-fund-blueprint` |
| "My backtest shows a Sharpe of 4. Is that real?" | `quantitative-finance` |
| "Cut the P99 latency of the feed handler" | `senior-quantitative-developer` |
| "Validate this momentum signal walk-forward, with costs" | `senior-quantitative-researcher` |
| "Slippage went up. Write a TCA report" | `senior-systematic-trader` |
| "We are in a drawdown. Cut the position or hold?" | `senior-quantitative-trader` |
| "Add type hints and tests to this module" | `python-programming` |
| "Review this pull request" | `software-engineering` |
| "The model is great in validation and poor in production" | `machine-learning` |
| "RAG or fine-tuning? How do I evaluate it?" | `ai-engineering` |
| "What should I read to build a market-making bot?" | `quantitative-finance` |

A Skill can also be called by name, for example `/hedge-fund-blueprint` (after a plugin install: `/quant-skills:hedge-fund-blueprint`). More examples: [EXAMPLES.md](EXAMPLES.md) (in Polish), [PROMPTS.md](PROMPTS.md), [PROMPTS_PL.md](PROMPTS_PL.md).

## Exec Desk

An executive desk for any project. It runs in its own terminal beside the session where you build the product. A coordinator takes your question, four role agents (CEO, COO, CFO, CTO) write independent position memos, an independent board challenges them, and you decide. Every decision goes into a log with an owner, an expected outcome and a review date, so the desk and each role can be scored later on how things turned out. Between conversations it runs routines on a schedule, under your own Claude subscription, and can prepare reversible work as a draft. The desk adapts to the project it is enabled in.

Install it into one project, from that project's directory:

```bash
claude plugin marketplace add Ricko12vPL/claude-code-skills
claude plugin install exec-desk@ricko12vpl-skills --scope local
```

Then, once, in a Claude Code session in that project:

```
/exec-desk:init      # profile the project and confirm it; creates .exec/
/exec-desk:setup     # install the three-letter launcher, exd
/exec-desk:embed     # optional: copy the whole desk into the repository
/exec-desk:routines  # optional: schedule what the desk does on its own
```

From then on, open a second terminal in the project and type `exd`. `exd -r` also makes that session reachable from the Claude app.

What it does beyond giving advice:

- **Holds irreversible actions.** In a project with a `.exec/` directory, a guard recognises common irreversible commands by pattern: production deploys, pushes to main, migrations run with Supabase, Prisma or Alembic, recursive deletes. In its default mode, `ask`, it stops such a command for your confirmation unless an open decision in the log covers it. The other modes are `note` (remark on it and let it through), `block` (refuse it) and `off`. Recording an authorisation asks you first, except when the guard is off.
- **Has limits you should know.** A command the patterns do not recognise is not held: a project's own deploy script, or `python manage.py migrate`, passes until you add a rule for it in `.exec/config.json`. A session that was already open when the plugin was installed has no guard until it runs `/reload-plugins` or restarts. See "Limits worth knowing" in the [architecture notes](plugins/exec-desk/docs/ARCHITECTURE.md).
- **Works while you are away.** Routines are scheduled tasks of Claude Code, in the cloud or on your computer: decisions due for review, a morning brief, a weekly operating review, a monthly finance review, and routines you write yourself. A run writes a brief, files what needs you in an inbox and ends with a short message that reaches you as a notification. In an unattended run the guard refuses, rather than asks about, anything irreversible, any entry in the decision log and any answer to an inbox item.
- **Prepares, never ships.** Ask for a change and the staff agent makes it in its own git worktree, on its own branch, and opens a draft pull request. It cannot touch your checkout, the default branch, or files that run by themselves. Merging, deploying and sending stay with you.
- **Travels with the repository.** `/exec-desk:embed` copies the desk into `.claude/skills/exec-desk/`, so teammates and scheduled runs on a fresh clone get the same team at the same version. Turned on for your Claude account, the same plugin also loads in the Claude app.
- **Confines its own agents.** The advisers' file tools write only under `.exec/` and the agent-memory directories of the project and the user, and their shell runs only the desk's scripts and read-only commands. A hook enforces this, not a prompt.
- **Checks its own output.** Every memo must keep a fixed format with a confidence and a source on each reason; a memo that breaks it is sent back once.
- **Keeps score.** The decision log is append-only and hash-chained. When you close a decision with its outcome, the log computes a Brier score for the log and for each role.

What it is not: a hosted agent with a computer and accounts of its own. No process stays awake: Claude Code starts each routine, at most once an hour in the cloud, and a run cannot drive a browser or sign in anywhere. It reaches outside services only through the connectors you include in a scheduled task. Scheduled runs in the cloud and in the desktop app have not been verified end to end in this release; see the changelog. It needs `python3` (3.9 or newer) on the PATH.

Details: [plugins/exec-desk/README.md](plugins/exec-desk/README.md). Design: [plugins/exec-desk/docs/ARCHITECTURE.md](plugins/exec-desk/docs/ARCHITECTURE.md). Threat model: [plugins/exec-desk/SECURITY.md](plugins/exec-desk/SECURITY.md). Exec Desk is released under the MIT licence.

## Repository layout

```
skills/
  hedge-fund-blueprint/     SKILL.md, references/, scripts/, evals/
  quantitative-finance/     SKILL.md, references/
  ai-engineering/           SKILL.md, references/, scripts/
  senior-quantitative-developer/
  senior-quantitative-researcher/
  senior-systematic-trader/
  senior-quantitative-trader/
  python-programming/       SKILL.md, references/
  software-engineering/     SKILL.md, references/
  machine-learning/         SKILL.md, references/
plugins/exec-desk/          the Exec Desk plugin: agents, commands, hooks, scripts, evals, tests
scripts/validate_skills.py  format validator for the Skills
.claude-plugin/             plugin manifest and marketplace
```

A `SKILL.md` is short (about 90 to 180 lines) and says how to work. Code and detail live in `references/` and load only when needed.

## Verification

```bash
pip install pyyaml
python scripts/validate_skills.py          # the Skills: format, links, script syntax, no emoji
make -C plugins/exec-desk test             # Exec Desk: unit tests, generated agents in sync
```

The validator checks frontmatter, that each name matches its folder, length limits, that every file a `SKILL.md` points to exists, script syntax, and the absence of emoji. CI runs both commands on every pull request. What has been checked and what has not: [VERIFICATION.md](VERIFICATION.md) (in Polish) for the Skills, and the "Limits worth knowing" section of the Exec Desk architecture notes.

## Further reading

- [Agent Skills specification](https://agentskills.io/specification)
- [Skills in Claude Code](https://code.claude.com/docs/en/skills)
- [Plugins and marketplaces](https://code.claude.com/docs/en/plugin-marketplaces)
