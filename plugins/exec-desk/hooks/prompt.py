#!/usr/bin/env python3
"""UserPromptSubmit hook: recognise a routine run by its opening line and mark the session as unattended.

A scheduled task created by /exec-desk:routines starts with `[exec-desk routine: <id>]`. When a prompt opens
with that line, this hook writes .exec/.runs/<session>.json and a second copy in the system's temporary
directory, which the guard reads: in a marked session an
irreversible action is refused instead of asked about, because nobody is there to answer. Typing the line
yourself only makes your own session stricter. Prints nothing for any other prompt, and nothing in a
project without a .exec/ directory. Standard library only.
"""
import datetime, json, os, re, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "skills", "exec-desk", "scripts"))
import routines  # noqa: E402

MARK = re.compile(r"\s*\[exec-desk routine: ([a-z][a-z0-9-]{1,39})\]")
SESSION = re.compile(r"[A-Za-z0-9_-]{1,80}")
NOTE = ("exec-desk: this session is an unattended routine run (%s). Irreversible actions, decision-log entries and inbox "
        "answers are refused here; file what needs the operator with inbox.py add.")


def handle(payload, project_dir, now=None):
    """Mark the session when the prompt opens a routine. Returns the note for Claude's context, or None."""
    if not isinstance(payload, dict) or not os.path.isdir(os.path.join(project_dir, ".exec")):
        return None
    match = MARK.match(payload["prompt"]) if isinstance(payload.get("prompt"), str) else None
    session = str(payload.get("session_id") or "")
    if not match or not SESSION.fullmatch(session):
        return None
    stamp = now or datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
    routines.write_marker(project_dir, {"routine": match.group(1), "session": session, "started": stamp, "by": "prompt"})
    return NOTE % match.group(1)


def main():
    try:
        payload = json.load(sys.stdin)
    except ValueError:
        return 0
    project_dir = os.environ.get("CLAUDE_PROJECT_DIR") or (payload.get("cwd") if isinstance(payload, dict) else None) or os.getcwd()
    try:
        note = handle(payload, str(project_dir))
    except Exception as err:   # a hook that fails must not take the prompt down with it
        print("exec-desk prompt hook error: %s" % err, file=sys.stderr)
        return 0
    if note:
        print(json.dumps({"hookSpecificOutput": {"hookEventName": "UserPromptSubmit", "additionalContext": note}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
