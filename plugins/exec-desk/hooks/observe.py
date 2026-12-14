#!/usr/bin/env python3
"""SubagentStart and SubagentStop hook: trace the desk's agents and hold them to the memo format.

When a role agent finishes, its memo is checked with memo.py. A memo that breaks the format is
sent back once with the list of problems (exit code 2 keeps the agent running); the second
attempt is accepted either way and recorded as invalid if it still breaks the format.
Active only in projects that have a .exec/ directory. Standard library only.
"""
import hashlib, json, os, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import guard  # noqa: E402  (also puts the skill's scripts directory on the path)
import memo, trace  # noqa: E402


def _marker(project_dir, agent_id):
    key = hashlib.sha256((os.path.realpath(project_dir) + "\0" + str(agent_id)).encode("utf-8")).hexdigest()[:24]
    return os.path.join(tempfile.gettempdir(), "exec-desk-bounce-" + key)


def forget(project_dir, agent_id):
    try:
        os.remove(_marker(project_dir, agent_id))
    except OSError:
        pass


def _record(path, event, **kwargs):
    """Append to the trace; report whether it worked instead of raising."""
    try:
        trace.append(path, event, **kwargs)
        return True
    except OSError:
        return False


def handle(payload, project_dir, now=None):
    """Return (exit code, message for standard error)."""
    if not os.path.isdir(os.path.join(project_dir, ".exec")):
        return 0, ""
    role = guard.role_of(payload.get("agent_type"))
    if not role:
        return 0, ""
    path = os.path.join(project_dir, ".exec", "trace.jsonl")
    agent_id, session, event = payload.get("agent_id"), payload.get("session_id"), payload.get("hook_event_name")
    if event == "SubagentStart":
        _record(path, "agent_start", agent=role, session=session, data={"agent_id": agent_id}, now=now)
        forget(project_dir, agent_id)
        return 0, ""
    if event != "SubagentStop":
        return 0, ""
    try:
        events = trace.load(path)
    except OSError:
        events = []
    known = isinstance(agent_id, str) and bool(agent_id)   # without an id, runs cannot be told apart
    mine = [e for e in events if known and (e.get("data") or {}).get("agent_id") == agent_id]
    kinds = {"board": "board", "staff": "staff", "reviewer": "review", "publisher": "post"}
    message = payload.get("last_assistant_message")
    errors = [] if role == "desk" else memo.validate(message, kind=kinds.get(role, "role"))
    if role == "reviewer" and isinstance(message, str) and message.lstrip().startswith("STOPPED: confidential"):
        errors = []   # the reviewer's required stop before reading someone else's submission is not a broken review
    starts = [i for i, e in enumerate(mine) if e["event"] == "agent_start"]
    this_run = mine[starts[-1]:] if starts else mine      # a resumed role keeps its id; each run gets one correction
    bounced = any(e["event"] == "memo_bounce" for e in this_run) or (known and os.path.exists(_marker(project_dir, agent_id)))
    if errors and known and not bounced:
        if not _record(path, "memo_bounce", agent=role, session=session, data={"agent_id": agent_id, "errors": errors}, now=now):
            try:   # the trace cannot be written: remember the correction elsewhere, or skip it rather than loop
                with open(_marker(project_dir, agent_id), "w", encoding="utf-8"):
                    pass
            except OSError:
                return 0, ""
        return 2, "Your memo does not keep the required format. Fix these and send the whole memo again:\n" + \
            "\n".join("- " + e for e in errors)
    data = {"agent_id": agent_id, "valid": not errors}
    started = [e for e in mine if e["event"] == "agent_start"]
    if started:
        data["ms"] = trace.ms_between(started[-1]["ts"], now or trace.now_iso())
    _record(path, "agent_stop", agent=role, session=session, data=data, now=now)
    forget(project_dir, agent_id)
    return 0, ""


def main():
    try:
        payload = json.load(sys.stdin)
    except ValueError:
        return 0
    if not isinstance(payload, dict):
        return 0
    project_dir = os.environ.get("CLAUDE_PROJECT_DIR") or payload.get("cwd") or os.getcwd()
    try:
        code, message = handle(payload, project_dir)
    except Exception as err:
        print("exec-desk observe hook error: %s" % err, file=sys.stderr)
        return 1
    if message:
        print(message, file=sys.stderr)
    return code


if __name__ == "__main__":
    sys.exit(main())
