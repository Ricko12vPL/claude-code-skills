---
description: Show, change and schedule what the desk does on its own - review reminders, briefs, weekly and monthly reviews, and routines you add yourself
argument-hint: "[what to change]"
allowed-tools: Bash, Read
---

Manage the desk's routines for this project. What the operator asked for, if anything: $ARGUMENTS

The script is `python3 "${CLAUDE_PLUGIN_ROOT}/skills/exec-desk/scripts/routines.py"`; the steps name its arguments only.

1. If `.exec/routines.json` does not exist, ask the operator for their time zone as a name such as `Europe/Warsaw`, then run `init --timezone <zone>`. It writes five routines: decisions due for review (daily), a morning brief (working days), a weekly operating review, a monthly finance review, and work worth automating (weekly), which starts switched off because it proposes new routines and skills; offer to switch it on.
2. Run `list` and show a table: id, title, when it runs in plain words with the time zone, where it runs (`cloud`, `desktop` or `session`), on or off, and any `problem`.
3. Make the changes the operator asks for:
   - turn one on or off, or move it: `set --id <id> --enabled yes|no`, `--cron "<minute hour day month weekday>"`, `--where cloud|desktop|session`;
   - a routine of their own: ask what it should look at and when, then `add --id <id> --title "<title>" --cron "<...>" --prompt "<the task in their words>"`. Show them `prompt --id <id>` before scheduling it;
   - remove one: `remove --id <id>`; change the time zone: `timezone <zone>`.
   A cloud or desktop routine runs at most once an hour; pick a minute that is not 0 or 30, because runs scheduled on the hour start late. Each run uses the operator's subscription usage, so say that when they add frequent routines.
4. Run `plan`. Each row is one scheduled task: `name`, `cron` (it carries the time zone), `where`, and the `prompt`. Show any `warning` first. A cloud run sees only the repository, so if rows are not `embedded`, offer `/exec-desk:embed` before scheduling.
5. Bring the operator's scheduled tasks in line with the plan, using whatever this session offers for scheduling (the scheduling behind `/schedule` in the terminal; scheduled-task tools in the desktop app or a cloud session). For each row with `where` of `cloud`: an existing task is this row's task only if it runs on this repository and its prompt starts with the row's marker line, `[exec-desk routine: <id>]`. Match on those two, never on the name alone: another project has a routine with the same title, and a title can change. If such a task exists, update its name, schedule and prompt; otherwise create it with this repository, the `cron` line exactly as printed, the `prompt` exactly as printed and unchanged, a notification when the run finishes, and only the connectors the project's `data_sources` need. `desktop` rows are local scheduled tasks of the desktop app for this folder; `session` rows are `/loop` in the current session. Recommend, once, that cloud routines get a cloud environment of their own with the variable `EXEC_DESK_UNATTENDED=1` set on it: the guard then treats every session there as unattended, whatever happens to the marker files, and a run starts there even when no marker can be written.
6. For a task on this repository whose prompt starts with an `[exec-desk routine: ...]` line and whose id is no longer in the plan, ask before pausing or deleting it. Leave tasks of other repositories alone.
7. If this session cannot create scheduled tasks, do not pretend: print each row's name, schedule and prompt in a code block and tell the operator to create them at claude.ai/code/routines, or with `/schedule` in the terminal, pasting the prompt unchanged.

Finish with what is now scheduled and when each next runs, where the results arrive (a notification from the run, the brief under `.exec/briefs/`, the inbox shown by `/exec-desk:inbox` and at the start of every session), and how to switch a routine off.
