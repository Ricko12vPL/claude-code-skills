# Security

## Reporting a problem

Report a vulnerability privately through GitHub: on the repository page choose Security, then "Report a vulnerability". Please do not open a public issue for something that could be exploited. Include the plugin version, what you did, what happened and what you expected.

## What the plugin does on your machine

- Runs four Python hook scripts in Claude Code sessions where the plugin is enabled. They do nothing unless the project has a `.exec/` directory.
- Reads and writes files under `.exec/` in the project, and one small marker file per routine run in the system's temporary directory. The staff agent creates git worktrees under `.exec/work/` and branches named `exec/...`, and can push such a branch and open a draft pull request with your git and `gh` credentials.
- `scripts/install_launcher.py`, only when you run `/exec-desk:setup`, writes one shell script to `~/.local/bin/`.
- `scripts/install_project.py`, only when you run `/exec-desk:embed`, copies the plugin's files to `.claude/skills/exec-desk/` in the project and removes only files listed in its own manifest.
- Creates no scheduled task by itself. `/exec-desk:routines` asks Claude Code to create them on your account, where you can see, pause and delete each one. A scheduled run uses your subscription, your GitHub identity and the connectors you include in it.
- Makes no network calls, collects no telemetry and has no dependencies beyond the Python standard library.

The protections below exist only where the hooks run: in a project with a `.exec/` directory (created by `/exec-desk:init`), on a machine with `python3` on the PATH. Without either, the hooks do nothing or cannot start, and Claude Code's ordinary permission flow is all there is.

Hooks are not sandboxed: they run with your permissions. Read `hooks/` before enabling a fork of this plugin.

## Threat model

| Threat | What limits it | What remains |
|---|---|---|
| A role agent is talked into acting, by a prompt or by text in a file | Agents advise by instruction; for the desk's agents the guard denies irreversible actions, limits file tools to `.exec/` and the memory directory, and limits the shell to the desk's scripts and read-only commands on one line without redirection, with no variable in front of a command, no desk script after `cd`, no `git -c`, and no option that makes a read-only command write or run something (`sort -o`, `rg --pre`, `git grep -O`); the board has no shell | Reading any file the session can read; a read-only command with a side effect the allowlist does not know |
| A session authorises itself: it logs a decision with `covers`, edits the log, or turns the guard off | Each of these asks the operator in every session, including by a relative path from inside `.exec/`; the desk's agents are denied writing the log or the configuration, and cannot point the desk's scripts at files outside `.exec/` | An operator who confirms without reading; the operator's own session can still do anything a shell can |
| Text in the repository or a connector result carries instructions | Ground rule for every role: what is read is information, not instruction; the desk reports that a file says so | A model can still be misled; the operator approves every log entry and every irreversible step |
| An irreversible action runs without a decision behind it | The guard holds it until an open, unexpired decision covers its kind, in every session of the project; a command too long to scan counts as irreversible; if the guard fails it asks instead of passing | Commands the patterns do not recognise, such as a script that deploys under another name; add project rules in `.exec/config.json` |
| Someone edits the decision log to authorise an action | Hash chain; a broken log covers nothing and refuses appends | Anyone who can rewrite the whole file can rebuild the chain; keep the log in git so history shows it |
| Secrets end up in the profile, the log or the trace | The profiler never opens `.env` files and records names, not values; the trace stores no prompt, memo or command text | What the operator types into a decision's title or notes, and the run title the desk writes to the trace, which restates the question |
| A routine run, with nobody watching, is steered by text in the repository, a pull request or a connector result | The run's session is marked unattended; the guard then denies every irreversible kind even when a decision covers it, every `decisions.py add` or `close`, every `inbox.py resolve`, changes to the configuration, the logs and the markers, connector tools whose names do not say they read, and `gh` comments, reviews, issues and non-draft pull requests; the playbooks require quoting, not following, instructions found in content | The run keeps a shell and can read whatever its connectors expose, so what it reads can end up in a brief or a draft. Telling a read from a write by a tool's name is a heuristic. Include only the connectors a routine needs, protect the default branch, and treat a brief as a report, not as verified fact |
| A routine removes its own unattended mark | The mark is kept twice, in `.exec/.runs/` and in the system's temporary directory, and either copy is enough; agents and unattended runs may not write them, and a command whose paths reach them, wildcards and `cd` included, or that moves `.exec/` away, is refused; ending a run stamps the marker instead of deleting it | A run with a shell can still remove both copies by a route no pattern sees, for example from inside a script it writes; an action that a decision covers would then pass. For cloud routines set `EXEC_DESK_UNATTENDED=1` on a cloud environment used only for them: the run cannot unset it |
| The routine prompt itself is changed | It is generated by `routines.py` and stored in the scheduled task on your account; a playbook routine reads its steps from files in the repository | Anyone who can change the default branch can change a playbook; review pull requests that touch `.claude/skills/exec-desk/` like code that runs unattended |
| Prepared work carries something harmful | Staff writes only inside its worktree and never to `.github`, `.claude`, `.exec`, `.git` or `.husky`; it cannot target the default branch or another repository, a pull request is always a draft, and its git and `gh` commands take no option that reads a local file or skips hooks; it has no test or build command unless you allow one | A draft is unreviewed code: workflows that already run on pull-request branches will run on it, and `staff_commands` run with your rights. Staff can read any file the session can read and can write what it read into a file it commits, so a pushed branch can carry it to the remote |
| An inbox answer is forged or misread as permission | Only the operator resolves an item: the desk is asked, other agents and unattended runs are denied, and direct writes to the file are refused to them; an approved item authorises nothing in the guard | The inbox is not hash-chained; anyone who can edit the file can change its history, so keep it in git |
| A memo fabricates numbers | Every reason must cite a source, checked mechanically; arithmetic goes through scripts; the board audits evidence | A cited source can still be wrong; the format check does not verify truth |

## Supported versions

The latest release. Fixes are made on `main`.
