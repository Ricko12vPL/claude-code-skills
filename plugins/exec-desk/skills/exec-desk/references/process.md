# Operating rhythm and autonomy

## Rhythm

| When | What | Who runs it | Output |
|---|---|---|---|
| Any time | ask the desk (`exd`), or `/exec-desk:board <question>`, for a decision | operator | decision memo |
| After deciding | tell the desk, or `/exec-desk:decide` | operator | entry in the decision log |
| Every day | routine `review-due`: decisions whose review date has arrived, with the evidence found | the desk, unattended | inbox items proposing a verdict |
| Working days | routine `morning-brief`: what changed and what needs a decision | the desk, unattended | a brief and inbox items |
| Weekly | routine `weekly-review`: the week against its commitments, from the template; `/exec-desk:status` | the desk, unattended | exceptions, commitments, calibration |
| Monthly | routine `finance-review`: runway, unit economics, budget against actual | the desk, unattended | one page with sources |
| When it suits | `/exec-desk:inbox`, or open the desk (`exd`): it shows the inbox first | operator | answers; decisions closed |
| Monthly | profile refresh: `/exec-desk:init` again | operator | updated profile; confirmed fields kept |
| Quarterly | objectives; calibration from `decisions.py score` | CEO role and operator | new objectives, lessons from scored decisions |

## Routines

`.exec/routines.json` lists what the desk does on its own. `/exec-desk:routines` shows it, changes it and brings the operator's scheduled tasks in line with it; the schedule itself is kept and run by Claude Code.

```json
{
  "version": 1,
  "timezone": "Europe/Warsaw",
  "routines": [
    {"id": "review-due", "title": "Decisions due for review", "cron": "23 7 * * *", "playbook": "review-due", "where": "cloud", "enabled": true},
    {"id": "churn-watch", "title": "Churn watch", "cron": "17 8 * * 1", "prompt": "List customers who cancelled last week and what they said.", "where": "cloud", "enabled": true}
  ]
}
```

- A routine has either a `playbook` (one of the four that ship with the desk) or a `prompt` (the operator's own task, up to 4000 characters). Add, change and remove them freely.
- `where`: `cloud` runs on Anthropic's infrastructure on a fresh clone, whether or not the computer is on; `desktop` is a local scheduled task of the desktop app, with access to local files, and runs only while the app is open; `session` is `/loop` inside one session.
- `cron` is five fields in the file's `timezone`. Cloud and desktop routines run at most once an hour, so the minute field is one number. Avoid minute 0 and 30: runs scheduled on the hour start late.
- Every run uses the operator's subscription usage, like an interactive session.

A run reads, calculates, writes a brief under `.exec/briefs/`, files inbox items and may prepare a draft on a `claude/` branch. In a cloud run it saves `.exec/` on the branch `claude/exec-desk-state` and keeps one draft pull request open for it; merging that pull request is how the state reaches the default branch. The rules a run follows are in `references/routines/_shared.md`.

## The inbox

`.exec/inbox.jsonl` is append-only, like the decision log. Kinds: `approval`, `review`, `draft`, `brief`, `note`. Routines and the desk's agents add items with `inbox.py add`; the operator resolves them (`/exec-desk:inbox`, or by telling the desk). The session band shows how many are open. Resolving an item records an answer and nothing more: an irreversible action still needs a logged decision that covers it, or the operator performing it.

## Autonomy levels

The levels describe how much the operator delegates to their own working session, the one that builds the product. They are guidance written in `.exec/company.md`, starting at level 0; they are not permissions of the desk. The desk's own agents and its routines stay at the equivalent of level 1 at every level: they advise and prepare drafts, and the guard refuses them irreversible actions whatever the level says.

| Level | The working session may | It may not |
|---|---|---|
| 0 Advise | read, calculate, write memos | change anything |
| 1 Draft | also create drafts: documents, branches, pull requests not merged | merge, deploy, send |
| 2 Act on reversible | also carry out reversible actions that a logged decision names | anything irreversible |
| 3 Act on covered | also carry out an irreversible action that an open logged decision covers and that has not expired | anything not covered |

At every level: no payments, no hiring or firing, no contracts, no messages to people outside the session without the operator sending them.

## Who does what

| Step | Operator | Roles | Board |
|---|---|---|---|
| Ask the question | does | | |
| Position memos | reads | write | |
| Challenge | reads | | writes |
| Decide | does | | |
| Record | approves the entry | draft the entry | |
| Carry out | does or delegates within the level | assist | |
| Review the outcome | judges hit, partial or miss | supply evidence | |

## Guard configuration

`.exec/config.json` in the project root:

```json
{
  "guard": "ask",
  "unattended": "deny",
  "agent_commands": [],
  "staff_commands": [],
  "unattended_tools": [],
  "agent_tools": [],
  "extra_rules": [
    {"kind": "deploy-prod", "tool": "^mcp__Vercel__(create_deployment|request_promote)$"},
    {"kind": "deploy-prod", "tool": "^mcp__Railway__(create-deployment|redeploy|accept-deploy)$"},
    {"kind": "db-migrate", "tool": "^mcp__Supabase__(apply_migration|merge_branch)$"},
    {"kind": "db-migrate", "tool": "^mcp__Supabase__execute_sql$", "pattern": "(?i)\\b(drop|truncate|alter)\\b"}
  ]
}
```

- `guard`: `ask` (confirm an irreversible action that no open decision covers; the default), `note` (remark on it and let it through), `block` (refuse it), `off`.
- `unattended`: what happens in a routine run when it reaches for something that is the operator's: `deny` (refuse it and let the run file an inbox item; the default) or `ask` (put a permission prompt in the run's session for each of those same things, an action a logged decision covers included, and leave it waiting until someone answers).
- `agent_commands`: command prefixes the desk's agents may run besides the desk's scripts and read-only commands, for example `["gh pr list", "npm ls"]`. Leave it empty unless a role needs one.
- `notify`: where a routine run sends its final message, for example `{"tool": "mcp__Slack__slack_send_message", "field": "channel_id", "to": "U0123ABCD"}` for a direct message to yourself in Slack. The guard lets a routine run call exactly that tool with exactly that recipient under that field and only text besides it (`message` or `text`); any other recipient, a thread, a broadcast or another tool is refused. Without it, a routine run sends nothing and the scheduled task's own notification is the only one. Point it at yourself: what is waiting is answered in the desk, not in the channel. The guard limits the recipient, the tool and the input, not how many messages a run sends; the routine rules send one. A connector that posts as you writes the message as you, and Slack does not alert you to your own messages: check once whether yours does; if not, the message is still there to read, but it will not alert you. A `field` of `message` or `text` allows nothing.
- `unattended_tools`: regular expressions on connector tool names that a routine run may call although they do not look like reads, for example `["^mcp__Supabase__execute_sql$"]`. Without an entry, an unattended run may only call connector tools whose names say they read (get, list, search, read, fetch, query and the like).
- `agent_tools`: regular expressions on connector tool names that the four advisers (CEO, COO, CFO and CTO; the board has no connectors) may call although the guard does not take them for reads, for example `["^mcp__warehouse__run_query$"]`. Without an entry, an adviser may call only connector tools whose names read as reads and that are handed no SQL: a statement can write even as a `SELECT` (`SELECT ... INTO`, a function with side effects), so a connector given one is not taken for a read by its name. The guard looks for one in every string of the input when the tool's name, server included, contains sql, query, queries or statement (`mcp__mysql__get_rows`, `run_query`), and otherwise in strings at or below a key containing `sql` or `statement`; SQL under another key of a tool not named that way (`{"query": ...}` to a `get_rows`) is not caught, so a connector that runs raw statements should not be connected to an adviser's session unless its name says so. A string counts as SQL when, past leading spaces, semicolons, parentheses and comments, its first word is one of the statement words the guard lists, about a hundred across the common dialects (select, update, call, set, show, if, while, bulk, repair and the rest), except that open, close, fetch, move, go, print and return, which start ordinary sentences as often as harmless T-SQL, count only when a word that starts another statement follows, a `SELECT` included (`PRINT 'x' DELETE FROM t`, `PRINT 'x' SELECT * INTO t2 FROM t`), or when a `GO` line is followed by more text, since the next batch may call a procedure by its bare name; where the guard looks, a plain-text search that happens to start with such a word and goes on (`update on Q3`) is refused too, and `agent_tools` allows the tool; a single word on its own counts only when it is a complete statement by itself (`vacuum`, `commit`, `rollback` and a few more). A string with a semicolon followed by more text, a `/*` anywhere, or a leading `{` (an ODBC escape) also counts as SQL. What remains: a statement led by a word the list lacks, and a SQL Server procedure called by its bare name as the first statement (`purge_old_rows 30`) cannot be told apart from plain text. The guard judges names and text, not what a database will do, so give any SQL connector an adviser can reach read-only database credentials as well. Names are judged by their words: a read word and nothing that writes, where a word that is also a noun (commit, charge, record, run) counts as a write only before the first read word, and a name joins two actions, so it does not read, when `and` or `then` comes right after a read word (`fetch_and_archive`) or is followed by a write word anywhere (`get_issue_and_close`); `search_public_and_private` still reads. A verb the guard does not know (`get_data_then_email`) is the residual risk of judging by name. Resources read through `ReadMcpResourceTool` are not judged; a server whose resource reads have side effects should not be connected to an adviser's session. Besides connectors, an adviser keeps only the tools that read (Read, Grep, Glob and the like) and the shell the guard limits to reads; anything else it inherits from the session is refused.
- `staff_commands`: command prefixes the staff agent may also run while preparing work, for example `["npm test", "pytest"]`. They run with the operator's rights, so list only commands that are safe on a draft.
- `extra_rules`: project-specific actions to treat as irreversible. `kind` is one of the action kinds the decision log knows; `tool` is a regular expression on the tool name; the optional `pattern` is a regular expression on the tool's input as JSON. The rules above are examples for deployment and database connectors; keep the ones the project uses.

The built-in rules cover shell commands: pushing to main, force pushes, production deploys, publishing packages, applying infrastructure, database migrations and recursive deletion. An action passes without a prompt when an open decision lists its kind under `covers` and has not expired. Recording a decision that carries `covers`, creating or changing `.exec/config.json`, or touching the log directly asks the operator, in every session. Two exceptions: with `guard` set to `off` nothing asks, and the desk's own agents are refused outright rather than asked when they try to write those two files.

The hook sees every tool call except the few that only read (Read, Glob, Grep, LS, TodoWrite, ToolSearch and the output of a background command), which skip it so they do not pay its start-up cost of about 50 ms. Project rules match the tool name, so a rule can name any other tool; the built-in rules read Bash commands, the file-writing tools and connector (MCP) tools. PowerShell commands are not parsed: the desk's own agents never get PowerShell, and in the operator's session a PowerShell command passes without the desk's rules.

The desk's own agents are refused irreversible actions regardless. The advisers' file tools write only under `.exec/` and their memory directory, and their shell is an allowlist: the desk's scripts, read-only commands, and what `agent_commands` adds. For every desk agent a command is refused when a variable is set in front of it, when a desk script follows a `cd`, when git is given `-c`, and when a read-only command carries an option that writes a file or runs a program.

The staff agent prepares work and nothing else. It writes only inside a git worktree under `.exec/work/`, never to `.github`, `.claude`, `.exec`, `.git` or `.husky` inside it, and its shell adds exactly: `git worktree add .exec/work/<name> -b exec/<name>` (or `claude/<name>`), `git worktree list` and `remove`, `git -C <worktree> add`, `commit -m`, `fetch` and `push -u origin <that branch>` (only where `.exec/work/<name>` really is a linked worktree on such a branch, since in a plain directory git would act on your checkout), `mkdir -p` inside the worktree, `gh pr create --draft` with a title, body, head and base, the read-only `gh pr` commands, and what `staff_commands` adds. Each takes only the options it needs: nothing that reads a local file into a commit or a pull request, names another repository, opens a browser or skips git's hooks.

A routine run is recognised by the first line of its prompt, `[exec-desk routine: <id>]`, or by `routines.py begin`; setting `EXEC_DESK_UNATTENDED=1` in an environment marks every session there. The mark is a small file in `.exec/.runs/` with a second copy in the system's temporary directory; either one is enough and the more recent counts, each is replaced whole so a reader never sees half of one, a copy that exists but cannot be read still counts, ending a run does not remove it, and a routine prompt whose session cannot be marked at all is stopped before Claude sees it. A command that reaches either copy, wildcards and `cd` included, or that moves `.exec/` away, is refused in a marked session and asked about elsewhere. A run with a shell can still find a way no pattern sees, so for cloud routines the variable, set on a cloud environment used only for them, is the mark that cannot be removed from inside the run. In a marked session the guard refuses, rather than asks about, every irreversible action (covered or not), `decisions.py add` and `close`, `inbox.py resolve`, changes to the configuration, the logs or the run markers, any command that names `.exec/inbox.jsonl` instead of going through `inbox.py`, connector tools that do not look like reads, and `gh` comments, reviews, issues and pull requests that are not drafts. Everything else follows the session's normal permissions. With `guard` set to `off` none of this applies.

