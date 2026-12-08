#!/usr/bin/env python3
"""Write .exec/history.md: what the operator asked in past Claude Code sessions in this project.

Claude Code keeps each session as JSON Lines under ~/.claude/projects/<the project's path, every
character but letters and digits as ->.
This reads the sessions whose recorded working folder is the project, a folder inside it, or another git
worktree of the same repository, and writes one section per session, newest first: the date, each request of the operator
(shortened) and the last answer (shortened), up to --max-kb. Tool calls and their output, shell-mode lines,
subagents, summaries and reminders are left out. Common key and token formats and NAME_KEY=value style
secrets are replaced with [redacted]; this is a best effort, not a guarantee. The file stays on this computer: .exec/.gitignore keeps it out of commits.

  python3 history.py                 the project: $CLAUDE_PROJECT_DIR inside Claude Code, else the current folder
  python3 history.py --max-kb 200
"""
import argparse, glob, json, os, re, subprocess, sys, tempfile

SKIP = ("<command-", "<local-command", "<system-reminder", "Caveat:", "[Request interrupted", "<bash-", "<task-notification",
        "<teammate-message")
SECRETS = re.compile(r"(sk-[A-Za-z0-9_-]{12,}|sk_(live|test)_[A-Za-z0-9]{8,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}"
                     r"|xox[abposr]-[A-Za-z0-9-]{10,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{30,}|eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]+"
                     r"|-----BEGIN [A-Z ]*PRIVATE KEY-----|\b[A-Z][A-Z0-9_]*(KEY|TOKEN|SECRET|PASSWORD|PASSWD)\s*[=:]\s*\S+)")


def redact(text):
    """Replace what looks like a key, token or password with [redacted]."""
    return SECRETS.sub("[redacted]", text)
PER_SESSION = 25     # requests kept from one session
ASK_CHARS = 500
ANSWER_CHARS = 800


def project_key(path):
    return re.sub(r"[^A-Za-z0-9]", "-", os.path.realpath(path))


def worktrees(root):
    """The project folder and every git worktree of the same repository."""
    roots = {os.path.realpath(root)}
    try:
        out = subprocess.run(["git", "-C", root, "worktree", "list", "--porcelain"], capture_output=True,
                             text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        out = ""
    for line in out.splitlines():
        if line.startswith("worktree "):
            roots.add(os.path.realpath(line[len("worktree "):]))
    return roots


def first_cwd(path):
    with open(path, encoding="utf-8", errors="replace") as fh:
        for n, line in enumerate(fh):
            if n > 200:
                break
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            if isinstance(entry, dict) and isinstance(entry.get("cwd"), str):
                return os.path.realpath(entry["cwd"])
    return None


def belongs(cwd, roots):
    return cwd is not None and any(cwd == r or cwd.startswith(r + os.sep) for r in roots)


def transcripts(root, home):
    """Session files whose recorded working folder is the project, a folder in it, or one of its worktrees.
    The folder names under ~/.claude/projects only narrow the search: /app and /app-2 share a prefix, so each
    file's own cwd decides."""
    base = os.path.join(home, ".claude", "projects")
    roots = worktrees(root)
    found = []
    for r in roots:
        for d in glob.glob(os.path.join(glob.escape(base), glob.escape(project_key(r)[:180]) + "*")):   # long names are cut and hashed
            for f in glob.glob(os.path.join(glob.escape(d), "*.jsonl")):
                try:
                    if f not in found and belongs(first_cwd(f), roots):
                        found.append(f)
                except OSError:
                    continue
    return sorted(found, key=os.path.getmtime)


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
            if not isinstance(entry, dict) or entry.get("isSidechain") or entry.get("isMeta") or entry.get("isCompactSummary"):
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
                asks.append(redact(" ".join(text.split()))[:ASK_CHARS])
            elif entry.get("type") == "assistant":
                last = " ".join(text.split())
    return start, asks, redact(last)[:ANSWER_CHARS]


HEAD = ("# Past Claude Code sessions in this project\n\n"
        "Newest first. One section per session: what the operator asked, and the last answer, both shortened. "
        "Written by history.py; it says what was asked and answered, not whether it was right.\n\n")


def build(root, home, max_kb):
    found = []
    for path in transcripts(root, home):
        try:
            start, asks, last = session(path)
        except OSError:
            continue
        if asks:
            found.append((start, os.path.basename(os.path.dirname(path)), asks, last))
    budget = max_kb * 1024 - len(HEAD.encode("utf-8"))
    blocks, size = [], 0
    for start, where, asks, last in reversed(found):
        block = "## %s (%s)\n\n" % (start or "undated", where)
        block += "".join("- %s\n" % a for a in asks[:PER_SESSION])
        if len(asks) > PER_SESSION:
            block += "- (and %d more requests)\n" % (len(asks) - PER_SESSION)
        block += ("\nLast answer: %s\n\n" % last) if last else "\n"
        n = len(block.encode("utf-8", "replace"))
        if size + n > budget:
            break
        blocks.append(block)
        size += n
    return HEAD + "".join(blocks), len(blocks), len(found)


def keep_out_of_git(exec_dir):
    """Add history.md to .exec/.gitignore, so the file never reaches a commit or the state branch."""
    ignore = os.path.join(exec_dir, ".gitignore")
    if os.path.islink(ignore):
        return
    text = ""
    if os.path.isfile(ignore):
        with open(ignore, encoding="utf-8", errors="replace") as fh:
            text = fh.read()
    if "history.md" in text.split():
        return
    with open(ignore, "a", encoding="utf-8") as fh:
        fh.write(("" if not text or text.endswith("\n") else "\n") + "history.md\n")


def write(root, text):
    """Write <root>/.exec/history.md by replacing it, never through a link."""
    exec_dir = os.path.join(root, ".exec")
    if os.path.islink(exec_dir):
        sys.exit(".exec is a symbolic link; history.py writes only into a real .exec directory")
    os.makedirs(exec_dir, exist_ok=True)
    out = os.path.join(exec_dir, "history.md")
    if os.path.islink(out) or (os.path.lexists(out) and not os.path.isfile(out)):
        sys.exit(".exec/history.md is a link or not a file; remove it and run history.py again")
    fd, tmp = tempfile.mkstemp(prefix=".history.", suffix=".tmp", dir=exec_dir)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", errors="replace") as fh:
            fh.write(text)
        os.replace(tmp, out)
        keep_out_of_git(exec_dir)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--max-kb", type=int, default=150)
    a = ap.parse_args(argv)
    if a.max_kb < 1:
        sys.exit("--max-kb must be at least 1")
    root = os.environ.get("CLAUDE_PROJECT_DIR") or os.getcwd()   # inside Claude Code, the project, wherever the shell is
    home = os.environ.get("EXEC_DESK_HISTORY_HOME") or os.path.expanduser("~")
    text, kept, total = build(root, home, a.max_kb)
    out = write(root, text)
    print(json.dumps({"file": out, "sessions": kept, "found": total, "kb": len(text.encode("utf-8", "replace")) // 1024}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
