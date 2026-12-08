#!/usr/bin/env python3
"""Write .exec/history.md: what the operator asked in past Claude Code sessions in this project.

Claude Code keeps each session as JSON Lines under ~/.claude/projects/<the project's path, every
character but letters and digits as ->.
This reads those of the project folder and of folders whose path starts the same way (worktrees beside it,
such as ~/app-wt), and writes one section per session, newest first: the date, each request of the operator
(shortened) and the last answer (shortened), up to --max-kb. Tool calls, tool output, subagents and
reminders are left out. The file stays on this computer: .exec/.gitignore keeps it out of commits.

  python3 history.py                      the project in the current folder
  python3 history.py --root ~/app --max-kb 200
"""
import argparse, glob, json, os, re, sys

SKIP = ("<command-", "<local-command", "<system-reminder", "Caveat:", "[Request interrupted")
PER_SESSION = 25     # requests kept from one session
ASK_CHARS = 500
ANSWER_CHARS = 800


def project_key(root):
    return re.sub(r"[^A-Za-z0-9]", "-", os.path.realpath(root))


def transcripts(root, home):
    base = os.path.join(home, ".claude", "projects")
    dirs = sorted(set(glob.glob(os.path.join(glob.escape(base), glob.escape(project_key(root)) + "*"))))
    files = [f for d in dirs for f in glob.glob(os.path.join(glob.escape(d), "*.jsonl"))]
    return sorted(files, key=os.path.getmtime)


def text_of(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(p.get("text", "") for p in content
                         if isinstance(p, dict) and p.get("type") == "text" and isinstance(p.get("text"), str))
    return ""


def session(path):
    asks, last, start = [], "", ""
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            if not isinstance(entry, dict) or entry.get("isSidechain") or entry.get("isMeta"):
                continue
            message = entry.get("message")
            if not isinstance(message, dict):
                continue
            text = text_of(message.get("content")).strip()
            if not text:
                continue
            if entry.get("type") == "user" and not text.startswith(SKIP):
                stamp = entry.get("timestamp")
                start = start or (stamp[:10] if isinstance(stamp, str) else "")
                asks.append(" ".join(text.split())[:ASK_CHARS])
            elif entry.get("type") == "assistant":
                last = " ".join(text.split())
    return start, asks, last[:ANSWER_CHARS]


def build(root, home, max_kb):
    found = []
    for path in transcripts(root, home):
        try:
            start, asks, last = session(path)
        except OSError:
            continue
        if asks:
            found.append((start, os.path.basename(os.path.dirname(path)), asks, last))
    blocks, size = [], 0
    for start, where, asks, last in reversed(found):
        block = "## %s (%s)\n\n" % (start or "undated", where)
        block += "".join("- %s\n" % a for a in asks[:PER_SESSION])
        if len(asks) > PER_SESSION:
            block += "- (and %d more requests)\n" % (len(asks) - PER_SESSION)
        block += ("\nLast answer: %s\n\n" % last) if last else "\n"
        if size + len(block) > max_kb * 1024:
            break
        blocks.append(block)
        size += len(block)
    head = ("# Past Claude Code sessions in this project\n\n"
            "Newest first. One section per session: what the operator asked, and the last answer, both shortened. "
            "Written by history.py; it says what was asked and answered, not whether it was right.\n\n")
    return head + "".join(blocks), len(blocks), len(found)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", default=None, help="default: <root>/.exec/history.md")
    ap.add_argument("--max-kb", type=int, default=150)
    ap.add_argument("--home", default=os.path.expanduser("~"), help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.max_kb < 1:
        sys.exit("--max-kb must be at least 1")
    text, kept, total = build(a.root, a.home, a.max_kb)
    out = a.out or os.path.join(a.root, ".exec", "history.md")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(text)
    print(json.dumps({"file": out, "sessions": kept, "found": total, "kb": len(text.encode("utf-8")) // 1024}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
