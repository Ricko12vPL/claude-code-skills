#!/usr/bin/env python3
"""SubagentStart and SubagentStop hook: trace the desk's agents and hold them to the memo format.

When a role agent finishes, its memo is checked with memo.py. A memo that breaks the format is
sent back once with the list of problems (exit code 2 keeps the agent running); the second
attempt is accepted either way and recorded as invalid if it still breaks the format.
Active only in projects that have a .exec/ directory. Standard library only.
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import guard  # noqa: E402  (also puts the skill's scripts directory on the path)
import memo, trace  # noqa: E402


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
        trace.append(path, "agent_start", agent=role, session=session, data={"agent_id": agent_id}, now=now)
        return 0, ""
    if event != "SubagentStop":
        return 0, ""
    events = trace.load(path)
    known = isinstance(agent_id, str) and bool(agent_id)   # without an id, runs cannot be told apart
    mine = [e for e in events if known and (e.get("data") or {}).get("agent_id") == agent_id]
    errors = [] if role == "desk" else memo.validate(payload.get("last_assistant_message"),
                                                     kind="board" if role == "board" else "role")
    if errors and known and not any(e["event"] == "memo_bounce" for e in mine):
        trace.append(path, "memo_bounce", agent=role, session=session, data={"agent_id": agent_id, "errors": errors}, now=now)
        return 2, "Your memo does not keep the required format. Fix these and send the whole memo again:\n" + \
            "\n".join("- " + e for e in errors)
    data = {"agent_id": agent_id, "valid": not errors}
    started = [e for e in mine if e["event"] == "agent_start"]
    if started:
        data["ms"] = trace.ms_between(started[-1]["ts"], now or trace.now_iso())
    trace.append(path, "agent_stop", agent=role, session=session, data=data, now=now)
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
