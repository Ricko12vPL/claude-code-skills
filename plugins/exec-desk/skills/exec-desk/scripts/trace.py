#!/usr/bin/env python3
"""Run trace for the desk: .exec/trace.jsonl

The hooks append what happened (a role started, a memo came back, the guard held an action).
The desk marks where a decision run starts and ends. Events carry metadata: no prompts, no memo
text, no command text. The exception is the run title, which the desk writes and which restates
the decision in a sentence.

  python3 trace.py mark --event run_start --title "Raise the team plan price"
  python3 trace.py mark --event run_end --run R-20261207-101500 --decision D-0004
  python3 trace.py stats
  python3 trace.py show --last 20
"""
import argparse, datetime, json, os, stat, sys

EVENTS = ("run_start", "run_end", "agent_start", "agent_stop", "memo_bounce", "guard", "routine_start", "routine_end")


def now_iso():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def read_small(path, limit=1 << 20, follow=True):
    """A small regular file's text. Refuses a pipe, a device or a folder (opened without blocking, so a pipe cannot
    hang the caller), anything over `limit` bytes, and, with follow=False, a link. `.exec/` travels with the
    repository, so a link in it could point at /dev/zero, and a read done in C would hold up the guard's deadline."""
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    fd = os.open(path, flags if follow else flags | getattr(os, "O_NOFOLLOW", 0))
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise OSError("not a regular file: %s" % path)
        if info.st_size > limit:   # refused by its size, without reading it
            raise ValueError("over %d bytes: %s" % (limit, path))
        chunks, size = [], 0
        while size <= limit:
            chunk = os.read(fd, limit + 1 - size)
            if not chunk:
                break
            chunks.append(chunk)
            size += len(chunk)
        if size > limit:
            raise ValueError("over %d bytes: %s" % (limit, path))
        return b"".join(chunks).decode("utf-8")
    finally:
        os.close(fd)


def open_to_append(path, create=True):
    """A regular file opened for appending, never through a link (the file's own or a linked `.exec/` folder) and
    never blocking on a pipe."""
    if os.path.islink(os.path.dirname(os.path.abspath(path))):
        raise OSError("linked folder: %s" % os.path.dirname(path))
    flags = os.O_WRONLY | os.O_APPEND | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    fd = os.open(path, flags | (os.O_CREAT if create else 0), 0o644)
    if not stat.S_ISREG(os.fstat(fd).st_mode) or os.path.islink(path):
        os.close(fd)
        raise OSError("not a regular file: %s" % path)
    return os.fdopen(fd, "a", encoding="utf-8")


IGNORED = ("trace.jsonl", "*.lock", "work/", ".runs/", "history.md", "drafts/posts/", "reviews/")   # what /exec-desk:init puts in .exec/.gitignore


def ignores_trace(text):
    """Does this .gitignore, read the way git reads it, leave trace.jsonl ignored? Comments do not count, and a
    later `!trace.jsonl` undoes an earlier rule, so the last rule that names the file decides."""
    ignored = False
    for line in text.splitlines():
        rule = line.strip()
        if not rule or rule.startswith("#"):
            continue
        negated = rule.startswith("!")
        if rule.lstrip("!").lstrip("/") in ("trace.jsonl", "*.jsonl", "*"):
            ignored = not negated
    return ignored


def keep_out_of_git(directory):
    """The trace names decisions, so it stays local even before init: in a .exec/ directory, make sure .gitignore
    lists trace.jsonl. A missing file gets init's lines; an existing one keeps its own and gains this one."""
    if os.path.basename(os.path.normpath(directory)) != ".exec":
        return
    ignore = os.path.join(directory, ".gitignore")
    try:
        text = read_small(ignore, follow=False)
    except FileNotFoundError:
        text = None
    except (OSError, ValueError):   # a link, a pipe, a huge or undecodable file: leave it to the operator
        return
    try:
        if text is None:
            with open_to_append(ignore) as fh:
                fh.write("\n".join(IGNORED) + "\n")
        elif not ignores_trace(text):
            with open_to_append(ignore, create=False) as fh:
                fh.write(("" if not text or text.endswith("\n") else "\n") + "trace.jsonl\n")
    except OSError:
        return


def append(path, event, agent=None, session=None, data=None, now=None):
    record = {"ts": now or now_iso(), "event": event}
    if agent:
        record["agent"] = agent
    if session:
        record["session"] = session
    record["data"] = data or {}
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    keep_out_of_git(os.path.dirname(path) or ".")
    with open_to_append(path) as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def load(path):
    """Read the trace. A line that does not parse is skipped: the trace is a diagnostic, not a ledger."""
    events = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    events.append(json.loads(line))
                except ValueError:
                    continue
    return [e for e in events if isinstance(e, dict) and "event" in e]


def ms_between(start, end):
    parse = lambda text: datetime.datetime.fromisoformat(text.replace("Z", "+00:00"))
    return int(round((parse(end) - parse(start)).total_seconds() * 1000))


def stats(events):
    agents, held, authorised, runs, decided = {}, {}, 0, 0, 0
    row = lambda name: agents.setdefault(name, {"memos": 0, "mean_ms": None, "bounced": 0, "invalid": 0, "_ms": []})
    for e in events:
        data = e.get("data") or {}
        if e["event"] == "run_start":
            runs += 1
        elif e["event"] == "run_end" and data.get("decision"):
            decided += 1
        elif e["event"] == "agent_stop":
            r = row(e.get("agent", "unknown"))
            r["memos"] += 1
            r["invalid"] += 0 if data.get("valid", True) else 1
            if isinstance(data.get("ms"), (int, float)):
                r["_ms"].append(data["ms"])
        elif e["event"] == "memo_bounce":
            row(e.get("agent", "unknown"))["bounced"] += 1
        elif e["event"] == "guard":
            if data.get("action") == "authorised":
                authorised += 1
            else:
                for kind in data.get("uncovered") or data.get("kinds") or []:
                    held[kind] = held.get(kind, 0) + 1
    for r in agents.values():
        ms = r.pop("_ms")
        r["mean_ms"] = int(round(sum(ms) / len(ms))) if ms else None
    return {"runs": runs, "runs_decided": decided, "agents": dict(sorted(agents.items())),
            "guard": {"held": dict(sorted(held.items())), "authorised": authorised}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--trace", default=".exec/trace.jsonl")
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("mark")
    m.add_argument("--event", choices=("run_start", "run_end"), required=True)
    m.add_argument("--run", help="run id; made for run_start, required for run_end")
    m.add_argument("--title", default="")
    m.add_argument("--decision", default="", help="decision id the run ended in, if the operator decided")
    sub.add_parser("stats")
    s = sub.add_parser("show")
    s.add_argument("--last", type=int, default=20)
    args = ap.parse_args(argv)
    if args.cmd == "mark":
        if args.event == "run_end" and not args.run:
            print("run_end needs --run", file=sys.stderr)
            return 2
        run = args.run or "R-" + datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d-%H%M%S")
        data = {"run": run}
        if args.title:
            data["title"] = args.title
        if args.decision:
            data["decision"] = args.decision
        append(args.trace, args.event, data=data)
        print(json.dumps({"run": run}))
        return 0
    events = load(args.trace)
    print(json.dumps(stats(events) if args.cmd == "stats" else events[-args.last:], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
