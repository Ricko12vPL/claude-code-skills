#!/usr/bin/env python3
"""SessionStart hook: one line on the state of the desk, added to the session's context: decisions, reviews
due, live authorisations, what waits in the inbox, how many routines are on, and the guard mode.

Prints nothing in a project without a .exec/ directory. Standard library only.
"""
import datetime, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import guard  # noqa: E402


def band_text(rows, today, log_ok=True, inbox=None, routines=None):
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
    if inbox and inbox.get("open"):
        approvals = (inbox.get("by_kind") or {}).get("approval", 0)
        parts.append("inbox: %d open%s" % (inbox["open"], " (%d approval%s)" % (approvals, "" if approvals == 1 else "s") if approvals else ""))
    if routines:
        parts.append("routines: %d on" % routines)
    return " | ".join(parts)


def waiting(project_dir):
    """Open inbox items and the number of enabled routines; None for whatever cannot be read."""
    box = on = None
    try:
        import inbox
        box = inbox.count(inbox.load(os.path.join(project_dir, ".exec", "inbox.jsonl")))
    except Exception:
        pass
    try:
        import routines
        path = os.path.join(project_dir, ".exec", "routines.json")
        on = sum(1 for r in routines.load(path)["routines"] if not routines.problem(r) and r.get("enabled", True)) if os.path.exists(path) else None
    except Exception:
        pass
    return box, on


def main():
    project_dir = os.environ.get("CLAUDE_PROJECT_DIR") or os.getcwd()
    if not os.path.isdir(os.path.join(project_dir, ".exec")):
        return 0
    try:
        rows, log_ok = guard.read_log(project_dir)
        mode = guard.read_config(project_dir).get("guard", "ask")
        box, on = waiting(project_dir)
        print("%s | guard: %s" % (band_text(rows, datetime.date.today().isoformat(), log_ok, box, on), mode))
    except Exception as err:
        print("exec-desk session hook error: %s" % err, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
