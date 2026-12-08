# Changelog

## Unreleased

Added
- Work worth automating: a fifth built-in routine, `automation-scout`, switched off until the operator turns it on. `repeats.py` finds tasks seen at least three times in four weeks in the inbox or the commit history, with ids, numbers, dates and hashes taken out. The routine proposes a routine (with the exact command) or a skill (with a brief for staff) in the inbox, never for anything irreversible, and creates neither.
- Skill proposals: staff drafts a proposed skill in `skill-proposals/<name>/` in its worktree, where nothing loads it, with at least one eval case; `skill_draft.py check` refuses a proposal without a case, with only llm graders, with hooks or settings, or anywhere that loads by itself. The operator moves it into place, or not (`references/skill-proposals.md`).
- `docs/LESSONS.md`: what the first live run taught about building and testing an agent harness: guards that block their own playbooks, trust decisions hidden in parser conveniences, graders that cannot see a false claim about tool use, graders as code with tests, ablation over raw scores, and cost and time as results.
- Memory the desk can trust: `scripts/memory.py` keeps `.exec/memory.jsonl`, append-only. Every fact has a source, the date it was learnt and a date to check it again (90 days unless given). A value that contradicts the one held is recorded beside it and the key is flagged as a conflict; nothing is overwritten, and only the operator settles a conflict (the guard refuses `memory.py settle` to agents and unattended runs, and holds a hand edit of the file). The desk reads the memory when it frames a decision and passes remembered facts to the roles with their sources.
- An MCP server for the desk's state, started with the plugin (`.mcp.json`, `scripts/desk_mcp.py`): `desk_status`, `inbox_list`, `decisions_list`, `decision_get`, `memory_list`, `briefs_list` and `brief_read`, all read-only and marked so, standard library only. A brief is read only by a name the briefs folder lists, so no path reaches anything else.
- `live_check.sh` continues the board session with `/exec-desk:decide`, so the run ends with the operator's decision in the log, each role's position and the verdict beside it, and the log's chain checked.
- `tools/live_check.sh` runs the plugin for real on the operator's own Claude Code: init, the guard, the board loop, a routine and the eval suite, in a throwaway project, keeping every session's event stream. `docs/RESULTS.md` holds what the first run showed.
- `tools/difftest.py`: the guard checked against what bash and zsh actually run. Generated commands, built from quoting, escapes, substitutions, subshells, `eval`, `sh -c`, wrappers, redirections and wildcards, run in a real shell whose programs are stand-ins that only record their arguments and working directory, isolated from the network and as an unprivileged user. Every recorded call is judged on its own, in the directory it ran in; whatever the guard let through as a whole that a recorded call would have held is a finding. `make difftest` runs 3000 commands per shell, and CI runs the same on every pull request. The method and its limits are in `docs/DIFFERENTIAL.md`.

- Every agent runs on Claude Opus 5.5 at high effort (`model: claude-opus-5-5`, `effort: high`) instead of inheriting the session's model. The operator changes it for the dispatched agents, all of them or one role, in an `agents` section of `.exec/config.json`; `models.py show` checks the settings and lists what the desk passes when it dispatches each role. The desk session starts on its agent file's setting, or on `exd --model <alias>`.

Fixed
- Found by the first live run (`docs/RESULTS.md`): the guard no longer counts a call that only reads (`cat .exec/config.json`, `git ls-files .exec/.runs`) as changing the desk's files, so `/exec-desk:init` can run its own step; a desk script named through a variable set in the same command, or by an absolute path after `cd`, is recognised as one, so a routine can file a review item that quotes the close command; `git` and `gh` from a system directory count as themselves, for Macs where only Homebrew's git runs. Without a profile the desk now answers the question and offers init afterwards instead of stopping, and the skill forbids naming a script as a figure's source unless it ran.
- The first runs found commands the guard passed although the shell ran something it holds, every one present in 0.3.0. A command the guard could not take apart (`$'...'`, a substitution) was matched as raw text, so quotes or a backslash inside a word hid it: `npm $"publish"`, `$'rm' -\rf build`, `find . $'-delete'`, `gh $'pr' me\rge 12`. Such a command is now also read with its quotes and escapes removed, and code handed to `eval` or `sh -c` is read the same way. The control check missed a program behind braces, a keyword or a wrapper (`{ "mv" ".exec" old; }`, `sudo mv .exec old`, `timeout 5 nice -n 1 mv .exec old`), the decision log or the configuration reached through a wildcard (`cp x .exec/[d]ecisions.jsonl`), a redirection in a command it could not take apart, and control state reached inside code handed to `eval` or `sh -c`, including the words after the code (`sh -c 'mv "$1" old' sh .exec`) and a `cd` inside `eval`, which carries on in the same shell. Later runs found three more: a `cd` in a pipeline or a background job changes nothing, so a path after it is now checked against every directory the shell may be in; `A='b c' mv .exec old`, read loosely, made `c` the program; and a backslash at the end of a line, which the shell uses to join two lines, split the command for the guard, while a backslash at the end of a comment made the guard carry the comment onto the next line and miss a push to main. Each now has a regression test. The final guard shows no finding on 100 000 generated commands per shell.
- Found in review of those fixes: the guard now reads a variable only where its value is certain. A reference in single quotes or after a backslash, a `${...}` form other than `${NAME}`, an assignment after `&&`, `||` or `|` or sent to the background, one in a branch, loop or group, and `read`, `export`, `for` and the like leave the variable unknown, so a script named through it is not taken for the desk's. `sort -fo .exec/config.json x` and `sort --outp=...` count as writes, like `sort -o`. A command prefix the operator allows by its full path (`/usr/bin/gh pr list`) matches again. The trace is listed in `.exec/.gitignore` from its first line, before init has run. `live_check.sh` works with a relative folder, ends non-zero when a session fails, and replaces the previous snapshot of the desk. The routine grader also catches `decisions.py --log <file> add` and calls after `then`.

## 0.3.0

The desk works when nobody is looking, and prepares work without ever acting irreversibly.

Added
- Routines: `.exec/routines.json` lists what the desk does on its own. Four ship with it (decisions due for review, a morning brief, a weekly operating review, a monthly finance review) and the operator adds, changes and removes them freely. `routines.py` keeps the list and writes each prompt; `/exec-desk:routines` creates the matching scheduled tasks in Claude Code (cloud, desktop or `/loop`), which run under the operator's subscription.
- Playbooks for unattended runs in `references/routines/`: one set of rules for every run and one playbook per built-in routine.
- The inbox: `inbox.py` and `/exec-desk:inbox`. Routines and agents file approvals, reviews, drafts, briefs and notes; only the operator resolves them.
- A `staff` agent that prepares reversible work from a brief: a change in its own git worktree under `.exec/work/`, on a branch named `exec/<name>`, and a draft pull request. Its report has a fixed format and is checked like a memo.
- A `UserPromptSubmit` hook that recognises a routine run by the first line of its prompt and marks the session as unattended.
- `/exec-desk:embed` and `scripts/install_project.py`: the whole desk copied into `.claude/skills/exec-desk/` in a repository, with a manifest of hashes, an update, a check and an uninstall.
- `/exec-desk:run <id>` to run a routine attended; `exd -r` to reach the desk session from the Claude app through Remote Control.
- Three behaviour cases: a routine proposes and records nothing, a routine refuses the irreversible, staff prepares a draft.

Changed
- The guard: in an unattended run it denies every irreversible action even when a decision covers it, every decision-log entry, every inbox answer, every change to the configuration, the logs or the run markers, connector tools that do not look like reads, and `gh` comments, reviews, issues and non-draft pull requests. The desk's advisers can no longer write into staff worktrees or run markers. Scripts in an embedded copy of the desk count as the desk's own.
- `.exec/` is now meant to be committed, with `.exec/.gitignore` keeping the trace, lock files, worktrees and run markers out.
- The session band also shows what waits in the inbox and how many routines are on.
- The skill says how to behave in each place it can load: a project session, a scheduled run, the Claude app's tasks, and a chat without project files.

Reviewed
- An independent review of the hooks before release confirmed five problems, each now fixed with a regression test: a `cd` in front of a script path let a desk agent run a file it had planted under `.exec/` (introduced with the embedded copy); a wildcard removed a run's unattended mark, after which a covered irreversible action passed; staff's `gh pr create` could name another repository or read a local file into the pull request body; an abbreviated `--no-verify` skipped git hooks; and a crashing guard let connector writes through unasked. A tampered manifest or a symbolic link inside the embedded copy could make the installer delete or write outside it; both are now refused.
- The same review listed ways a "read-only" command could run a program, present since 0.2.0: a variable in front of a command (`GIT_EXTERNAL_DIFF`, `PYTHONPATH`), `git -c`, `git grep -O`, `rg --pre`, `sort --compress-program`. Desk agents are now refused all of them.

- A second review, by CodeRabbit on the pull request, found twelve more; ten were real and are fixed with regression tests, two had already been fixed by the first review. A plain directory under `.exec/work/` passed for a worktree, so staff's `git add`, `commit` and `push` there would have acted on the operator's checkout: the guard now reads the worktree's own files and allows them only in a linked worktree on an `exec/` or `claude/` branch, and a push only of that branch. A line appended to `.exec/inbox.jsonl` by redirection could forge the operator's answer in a routine run: any command naming the file outside `inbox.py` is now refused there and asks elsewhere. A run marker cut short while being written, or one that could not be written, left the run unrestricted: markers are now written whole and renamed into place, a damaged one still marks the session, one copy is enough, and a routine prompt that cannot be marked is stopped. The installer overwrote a file in a directory whose manifest another tool had written, or that its own manifest did not list: it now refuses both. A routine's review item that quoted `decisions.py close` was refused because of its own text: the guard now judges what the shell runs, so the words given to a plain call of a desk script are not taken for commands. Two rules for cloud runs were missing: what to do when the state push is rejected, and how to stop tracking `.exec/` when the operator wants it private.
- While fixing those, two older gaps turned up and are closed. Since 0.2.0 a `#` inside a word made the guard ignore the rest of the line, although the shell runs it (`ls a#b; npm test` passed a desk agent's allowlist). And `decisions.py add --cover <kind>`, which the script accepts as `--covers`, recorded an authorising decision without asking.

- A third pass by the same reviewer, over the fixes, found thirteen more points and all were taken. `gh pr create --title --draft` passed the draft check and would have opened a pull request that is not a draft. With `"unattended": "ask"` a routine run could perform a covered irreversible action with no prompt at all; it now asks about everything the default refuses. A stale marker in the project hid a fresh one outside it. An embedded copy could remove itself when `--check` was added to `--uninstall`. A review item whose evidence ran over two lines, or held a literal `$(date)`, was refused: the guard now follows the shell's quoting instead of giving up on such commands. Scheduled tasks are matched by repository and marker line, not by title, so two projects no longer share a "Morning brief". `/exec-desk:init` no longer replaces an existing `.exec/.gitignore`, untracks only what it should, and notices a rule elsewhere that ignores the desk. The rules for a rejected state push fetch the branch that refused it and end on a branch nobody else has.
- And one more difference between the tokenizer and the shell, also since 0.2.0: `echo $'\'' ; npm test ; '\'' '` passed a desk agent's allowlist, because `$'...'` ends at a different quote than `'...'`.

Not verified in this release: a scheduled run in the cloud or the desktop app, whether a cloud run loads the hooks of an embedded plugin, Remote Control with `--agent`, and the three new behaviour cases, which call the model.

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
