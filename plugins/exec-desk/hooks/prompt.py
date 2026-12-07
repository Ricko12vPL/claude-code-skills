#!/usr/bin/env python3
"""UserPromptSubmit hook: recognise a routine run by its opening line and mark the session as unattended.

A scheduled task created by /exec-desk:routines starts with `[exec-desk routine: <id>]`. When a prompt opens
with that line, this hook writes .exec/.runs/<session>.json and a second copy in the system's temporary
directory, which the guard reads: in a marked session an
irreversible action is refused instead of asked about, because nobody is there to answer. Typing the line
yourself only makes your own session stricter. If neither copy can be written the prompt is stopped (exit
code 2): a routine does not run without its restrictions. Prints nothing for any other prompt, and nothing
in a project without a .exec/ directory. Standard library only.
"""
import datetime, json, os, re, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "skills", "exec-desk", "scripts"))
import routines  # noqa: E402

MARK = re.compile(r"\s*\[exec-desk routine: ([a-z][a-z0-9-]{1,39})\]")
SESSION = re.compile(r"[A-Za-z0-9_-]{1,80}")
NOTE = ("exec-desk: this session is an unattended routine run (%s). Irreversible actions, decision-log entries and inbox "
        "answers are refused here; file what needs the operator with inbox.py add.")
STOPPED = ("exec-desk: this routine prompt (%s) was stopped because its session could not be marked as an unattended run (%s). "
           "A routine does not run without its restrictions. Make .exec/.runs or the system's temporary directory writable, "
           "or set EXEC_DESK_UNATTENDED=1 in the environment that runs routines.")


def routine_of(payload, project_dir):
    """The routine this prompt opens, in a project that has a desk; otherwise None."""
    if not isinstance(payload, dict) or not isinstance(payload.get("prompt"), str):
        return None
    if not os.path.isdir(os.path.join(project_dir, ".exec")):
        return None
    match = MARK.match(payload["prompt"])
    return match.group(1) if match else None


def handle(payload, project_dir, now=None):
    """Mark the session when the prompt opens a routine. Returns the note for Claude's context, or None; raises if it cannot mark."""
    routine = routine_of(payload, project_dir)
    if routine is None:
        return None
    session = str(payload.get("session_id") or "")
    if not SESSION.fullmatch(session):
        raise ValueError("the prompt came without a usable session id")
    stamp = now or datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
    routines.write_marker(project_dir, {"routine": routine, "session": session, "started": stamp, "by": "prompt"})
    return NOTE % routine


def respond(payload, project_dir, env=None):
    """(exit code, stdout, stderr) for this prompt. Exit code 2 stops the prompt before Claude sees it."""
    env = os.environ if env is None else env
    routine = routine_of(payload, project_dir)
    if routine is None:
        return 0, "", ""
    try:
        note = handle(payload, project_dir)
    except Exception as err:
        if env.get("EXEC_DESK_UNATTENDED") != "1":   # with the variable set the guard restricts the run without a marker
            return 2, "", STOPPED % (routine, err)
        note = NOTE % routine
    return 0, json.dumps({"hookSpecificOutput": {"hookEventName": "UserPromptSubmit", "additionalContext": note}}), ""


def main():
    try:
        payload = json.load(sys.stdin)
    except ValueError:
        return 0
    project_dir = os.environ.get("CLAUDE_PROJECT_DIR") or (payload.get("cwd") if isinstance(payload, dict) else None) or os.getcwd()
    try:
        code, out, err = respond(payload, str(project_dir))
    except Exception as error:   # nothing here says the prompt is a routine, so the prompt goes ahead
        print("exec-desk prompt hook error: %s" % error, file=sys.stderr)
        return 0
    if out:
        print(out)
    if err:
        print(err, file=sys.stderr)
    return code


if __name__ == "__main__":
    sys.exit(main())
