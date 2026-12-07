# What broke

Every entry below was a real defect in this plugin. Each was found by a review or by a test written for something else, and each now has a regression test in `tests/`. They are kept in one place because the pattern behind each will return in any system that lets a model call tools.

Four things found them: a second agent that reviewed the hooks without having seen them written, the automated review on each pull request, deliberate mutations of the checks (remove a line, see whether a test notices), and, since the fourth such entry below, a differential test that runs generated commands in a real bash and zsh and compares what ran with what the guard said (`docs/DIFFERENTIAL.md`).

## The checker and the shell read different programs

**A `#` ended the line for the checker and not for the shell.** `ls a#b; npm test` passed the agents' allowlist as `ls a`. Python's `shlex` drops everything after any `#`; a shell treats `#` as a comment only where a word starts, so it ran `npm test`. The gap was there for a whole release. The tokenizer no longer knows comments at all.

**Quotes inside a word hid the word.** `git pu"sh" origin main` did not match a rule written for `git push`. Rules now run on the words as the shell assembles them.

**A shortened option was a different option to the checker.** `decisions.py add --cover deploy-prod` recorded a decision that authorises production deploys without the confirmation that `--covers` triggers, because `argparse` accepts any unambiguous prefix. `git commit --no-verif` skipped hooks the same way. Options are now matched the way the receiving program matches them, and staff's git and `gh` commands take a short list of options and nothing else.

**`$'...'` was read as `'...'`.** In `echo $'\'' ; npm test ; '\'' '` the shell ends the first string after the escaped quote and runs `npm test`. `shlex` does not know that form, saw one long quoted string around the middle, and passed the line. The third difference of this kind; the guard now refuses the form outright.

**A flag passed as another option's value still looked like a flag.** `gh pr create --title --draft --body x` contains `--draft`, and creates a pull request that is not a draft, titled "--draft". The check now asks the same parse that consumes the values.

**The fourth time, a machine found it, and found a whole family.** The guard falls back to matching raw text when it cannot take a command apart, and in raw text quotes and backslashes split words: `npm $"publish"` and `$'rm' -\rf build` passed 0.3.0. The same differential run found the control check blind behind braces, keywords and wrappers (`{ "mv" ".exec" old; }`, `sudo mv .exec old`), through a wildcard on the decision log, and inside code handed to `eval` or `sh -c`, where a `cd` inside `eval` moves the rest of the line and the words after `sh -c` code are its arguments. On 1500 generated commands, 477 held a call that 0.3.0 let through. Every case is fixed with a regression test, and the same run now gates each pull request.

What this taught: a check that parses a command differently from the program that will run it is checking some other command. Where the two can differ, parse so that more text counts as code, and prefer a list of what is allowed to a list of what is not. And stop finding the differences by review: the program that will run the command is available, so ask it.

## Text taken for a command, and a command taken for text

A routine files a review item whose body quotes the command the operator would run, `decisions.py close --id D-0004 --outcome hit`. The guard matched that text, concluded the run was closing a decision, and refused. The routine that exists to file such items could file none. Earlier, quoted text in a decision being logged had been read as a command in the same way.

Ignoring quoted text would have been the wrong fix: `bash -c "decisions.py close ..."` is quoted and it runs. The rule that replaced the pattern is narrower. Only a plain call to one of the desk's own scripts has its arguments treated as words to record, and only when the script's path resolves to the real file and the shell has not changed directory first. Everything else is matched whole.

The first version of that rule gave up on any command with a newline or a `$(` anywhere in it, so a review item with two lines of evidence was refused again. The guard now follows the shell's quoting: a newline or `$(date)` inside single quotes is text, a newline between commands separates them, and `$(...)` inside double quotes is still live.

What this taught: whether bytes are data or code depends on what will interpret them, not on whether they sit in quotes.

## A label stood in for a fact

**A directory name passed for a git worktree.** Staff may commit inside `.exec/work/<name>`. The guard checked the path. A plain directory created there is not a worktree, so `git -C .exec/work/x commit -am draft` walked up, found the operator's repository and committed to whatever branch it was on. The guard now reads what `git worktree add` leaves behind: a `.git` file pointing into `worktrees/`, and a `HEAD` on an `exec/` or `claude/` branch.

**A command name passed for "read-only".** `git diff` reads. `GIT_EXTERNAL_DIFF=/tmp/x git diff`, `git -c core.fsmonitor=/tmp/x status`, `rg --pre sh`, `sort --compress-program=sh` and `git grep -O` each run a program of the caller's choice.

**A relative path meant something else after `cd`.** `cd .exec/y && python3 .claude/skills/exec-desk/.../inbox.py` ran a file planted under `.exec/y`, while the guard resolved the same string from the project root and saw the trusted script.

What this taught: check the property that makes the action safe, not the name that usually goes with it.

## The check itself failed, and failed open

- A guard that raised an exception let the call through.
- A configuration file that could not be parsed was treated as no configuration, which dropped the project's own rules.
- The marker that tells the guard "nobody is watching this run" was written in place. Read halfway through a write, or cut short, it parsed as nothing and the run lost every restriction. When it could not be written at all, the run started unrestricted.

Each now has a decided outcome. A crash asks about anything that looks irreversible and refuses the desk's agents. An unreadable configuration is no longer read as an empty one: every connector call asks, because the project's rules for those live in the file that cannot be read. Markers are written whole and renamed into place, a damaged one still counts, and a routine prompt whose session cannot be marked is stopped before the model sees it.

A setting meant to soften a refusal into a question removed the check instead: with `"unattended": "ask"` a routine run could perform an action a logged decision covered with no prompt at all. It now asks about exactly what the default refuses.

One case is still open and documented: if `python3` is missing, the hooks cannot start, the platform reports a non-blocking error and nothing is held.

What this taught: list every way the check can fail to run or fail to read its inputs, and choose the outcome for each on purpose.

## What is restricted could reach what restricts it

- An agent could record a decision that authorised its own next action, edit the guard's configuration, or create it.
- An unattended run could append a line to the inbox that reads as the operator's approval.
- A run could delete its own "unattended" marker with a wildcard the patterns did not expand, after which an action covered by a logged decision went through.

Changes to who is authorised now always put a confirmation in front of the operator and are refused to agents and unattended runs. The marker is kept in two places and paths are expanded before they are compared. That still leaves a run with a shell able to delete both copies from a script it writes, so the mark that counts for cloud routines is an environment variable set outside the run.

What this taught: state the agent can write is advice. The signal that carries authority has to live where the agent cannot reach.

## Smaller ones

- A role's opposition to a decision was scored as a forecast with a confidence the role never gave. Opposition is now counted, not scored.
- The installer believed its own manifest. One with `../` in a path, a symbolic link in the copy, or a manifest written by another tool made it delete or overwrite files outside what it had installed.
- Two cloud runs that overlapped lost the second one's output when its push was rejected. The rules now say what to do, and the procedure was run with real git against a remote on the same machine.

## Not broken yet, because not run yet

No entry above comes from a live session. The unit tests drive the hooks with the payloads the platform documents; the behaviour cases in `evals/` have not been run against a model; no routine has fired from a real schedule. The first live runs will add to this page.
