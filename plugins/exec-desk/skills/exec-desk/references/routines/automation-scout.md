# Routine: work worth automating

Finds work the operator keeps doing by hand and proposes how the desk could take it over: as a routine, or as a skill that staff drafts. It proposes; it never creates a routine, writes a skill or changes a schedule. It starts switched off, and the operator turns it on with `routines.py set --id automation-scout --enabled yes`. A desk set up before this routine existed does not have it yet; the operator adds it, already switched on, with `routines.py add --id automation-scout --title "Work worth automating" --cron "29 16 * * 5" --playbook automation-scout`.

1. Run `repeats.py scan --days 28`. It groups inbox items and commit subjects that describe the same task once ids, numbers, dates and hashes are taken out, and keeps those seen at least three times. If it finds nothing, finish with the one-line final message and write no brief.
2. For each pattern, read its examples where they are recorded: the inbox items with `inbox.py list --status all`, the commits with `git log --oneline --grep "<a word from the pattern>"`. Decide which of these it is:
   - something the desk can already do on a schedule (a check, a summary, a reminder): propose a routine, and give the operator the exact `routines.py add --id <id> --title "<title>" --cron "<schedule>" --prompt "<the task>"` command, with a schedule that fits the dates seen;
   - a procedure with steps that repeat (the same files, the same commands, the same checks): propose a skill, and write the brief staff would get, following `references/skill-proposals.md`;
   - neither, because each occurrence needs a judgment the operator makes, or because the work is irreversible: say so and propose nothing.
3. Never propose automating an irreversible action: a deploy, a payment, a message to someone outside the session, a deletion, a migration. At most, propose a checklist the operator runs.
4. File one `note` item for each proposal, unless an open item already names the same pattern: `inbox.py add --kind note --title "Worth automating: <pattern>" --body "<how often and when, two or three examples, the proposal, and the command or the staff brief>"`.
5. Write the brief: each pattern found with its count and dates, the proposal or the reason for none, and what was left out because it was irreversible.
