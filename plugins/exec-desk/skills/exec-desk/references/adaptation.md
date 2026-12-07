# Adapting to the project

The desk reads `.exec/profile.json`. The profiler infers a project type and stage from file names and dependency manifests; a person confirms or corrects them under `human`. Confirmed values always win.

## Project types and what each role concentrates on

| Type | Signals the profiler uses | CEO | COO | CFO | CTO | Board |
|---|---|---|---|---|---|---|
| saas-product | payments dependency, web framework with a database client, deployment configuration | customer, positioning, one metric | delivery cadence, support, onboarding | runway, unit economics, pricing | reliability, security, build versus buy | moat, market size, burn versus learning |
| research | preregistration or paper folders, LaTeX, several notebooks | thesis, contribution, who changes a decision | phases, gates, deadlines | hours, compute and token budget | reproducibility, provenance, tooling | novelty, falsifiability, collision with prior work |
| trading-research | backtesting or trading dependencies, strategy folders | which edge and why it exists | research pipeline, review cadence | capital at risk, costs, capacity | data integrity, backtest correctness, execution | overfitting, look-ahead, sample size |
| library | package manifest without deployment or payments, plugin layout | who the user is, what job it does | releases, issue triage | maintenance hours | API stability, tests, compatibility | adoption evidence, alternatives |
| internal-tool | scripts or automation folders | which process it replaces | rollout, training, ownership | hours saved versus spent | integration, access, upkeep | should the process exist |
| content-site | content folders, static site generator | audience and promise | publishing cadence | cost per piece, revenue per visitor | performance, search, hosting cost | distribution, differentiation |
| unknown | nothing decisive | what it is for | who does what by when | what it costs | what it is built on | why this, why now |

## Stages

| Stage | Signals | What changes |
|---|---|---|
| idea | few files, no tests | roles refuse to plan scale; the only question is whether the problem is real |
| build | tests with a pipeline, or deployment configuration | focus, cadence, burn |
| live | payments, monitoring and deployment configuration together | one metric, unit economics, alerts with owners |

## Data sources

`data_sources` maps roles to services found in the dependency manifests. A role checks whether a connector for that service is available in the session and reads from it. If none is available, the role reports the gap; it does not estimate.

| Service found | Role | What the role reads |
|---|---|---|
| stripe | CFO | revenue, churn, failed payments |
| sentry | CTO | error rates, unresolved issues |
| vercel, railway, fly, cloudflare, render, netlify | CTO | deployments, failures, usage |
| supabase, database | CTO | schema, advisories, slow queries |
| posthog | CEO | activation and retention |
| email, messaging | COO | delivery volumes and failures |

Task trackers and documents (for example Notion or a calendar) cannot be detected from a repository. The COO checks the session's tools for them directly.

## When the profiler is wrong

Edit `human.project_type` and `human.stage` and set `human.confirmed` to true. `role_focus` follows the confirmed type on the next run. Re-running the profiler never overwrites anything under `human`.
