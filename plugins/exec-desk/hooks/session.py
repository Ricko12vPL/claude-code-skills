#!/usr/bin/env python3
"""SessionStart hook: one line on the state of the desk, added to the session's context.

Prints nothing in a project without a .exec/ directory. Standard library only.
"""
import datetime, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import guard  # noqa: E402


def band_text(rows, today, log_ok=True):
    if not log_ok:
        return "exec-desk: the decision log failed verification; run /exec-desk:status"
    opened = [r for r in rows if r.get("status") == "open"]
    due = [r for r in opened if r.get("review") and r["review"] <= today]
    live = [r for r in opened if r.get("covers") and (not r.get("valid_until") or r["valid_until"] >= today)]
    parts = ["exec-desk: %d open decision%s" % (len(opened), "" if len(opened) == 1 else "s"),
             "%d due for review%s" % (len(due), " (%s)" % ", ".join(r["id"] for r in due) if due else "")]
    if live:
        parts.append("authorised: " + ", ".join(
            "%s %s%s" % (r["id"], "+".join(r["covers"]), " until " + r["valid_until"] if r.get("valid_until") else "")
            for r in live))
    return " | ".join(parts)


def main():
    project_dir = os.environ.get("CLAUDE_PROJECT_DIR") or os.getcwd()
    if not os.path.isdir(os.path.join(project_dir, ".exec")):
        return 0
    try:
        rows, log_ok = guard.read_log(project_dir)
        mode = guard.read_config(project_dir).get("guard", "ask")
        print("%s | guard: %s" % (band_text(rows, datetime.date.today().isoformat(), log_ok), mode))
    except Exception as err:
        print("exec-desk session hook error: %s" % err, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
