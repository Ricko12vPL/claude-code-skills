#!/usr/bin/env python3
"""Work that keeps coming back: candidates for a routine or a skill.

Reads what the desk and the repository already record, and groups entries that describe the same task once ids,
numbers, dates and hashes are taken out:
  - inbox items, with how many the operator resolved by hand;
  - commit subjects on the current branch.
Read-only. It proposes nothing itself; the automation-scout routine turns what it finds into inbox items.

  python3 repeats.py scan [--days 28] [--min 3] [--today YYYY-MM-DD]
"""
import argparse, datetime, json, os, re, subprocess, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import inbox  # noqa: E402

NOISE = [
    re.compile(r"\b[DIM]-\d{3,}\b", re.I),               # desk ids: decisions, inbox items, memory
    re.compile(r"\d{4}-\d{2}-\d{2}(t[\d:.+z-]*)?", re.I),  # dates and timestamps
    re.compile(r"#\d+"),                                   # issue and pull request numbers
    re.compile(r"\b[0-9a-f]{7,40}\b", re.I),               # commit hashes
    re.compile(r"\b\d+([.,]\d+)?\b"),                       # other numbers
]


def normalise(text):
    """The task a line describes, without what changes from one occurrence to the next."""
    text = str(text).lower()
    for pattern in NOISE:
        text = pattern.sub(" ", text)
    text = re.sub(r"\b(for|on|in|at|of)\s*$", " ", re.sub(r"[^\w\s]", " ", text).strip())
    words = text.split()
    while words and words[-1] in ("for", "on", "in", "at", "of", "the", "old", "new"):
        words.pop()
    return " ".join(words)


def inbox_entries(project):
    for item in inbox.load(os.path.join(project, ".exec", "inbox.jsonl")):
        if item.get("routine") or str(item.get("title", "")).startswith("Worth automating:"):
            continue   # filed by a routine, or a proposal of the scout's own: already automated, or already proposed
        when = item.get("ts") or item.get("date")   # inbox.py writes ts, an ISO timestamp
        if isinstance(item.get("title"), str) and isinstance(when, str) and len(when) >= 10:
            yield {"source": "inbox", "text": item["title"], "date": when[:10], "by_hand": item["status"] != "open"}


def git_entries(project, since):
    try:
        done = subprocess.run(["git", "-C", project, "log", "--since=%sT00:00:00" % since, "--format=%cs%x09%s"],
                              capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return
    if done.returncode != 0:
        return
    for line in done.stdout.splitlines():
        date, _, subject = line.partition("\t")
        if subject:
            yield {"source": "git", "text": subject, "date": date, "by_hand": False}


def scan(project, today, days, least):
    since = (datetime.date.fromisoformat(today) - datetime.timedelta(days=days)).isoformat()
    groups = {}
    for entry in list(inbox_entries(project)) + list(git_entries(project, since)):
        if not since <= entry["date"] <= today:
            continue
        key = normalise(entry["text"])
        if len(key.split()) < 2:   # one word says too little to call two entries the same task
            continue
        groups.setdefault(key, []).append(entry)
    found = []
    for key, entries in groups.items():
        if len(entries) < least:
            continue
        entries.sort(key=lambda e: e["date"])
        sources = {}
        for e in entries:
            sources[e["source"]] = sources.get(e["source"], 0) + 1
        found.append({"pattern": key, "count": len(entries), "sources": sources, "handled_by_hand": sum(e["by_hand"] for e in entries),
                      "first": entries[0]["date"], "last": entries[-1]["date"], "examples": [e["text"] for e in entries[:3]]})
    return sorted(found, key=lambda f: (-f["count"], f["pattern"]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan", allow_abbrev=False)
    s.add_argument("--days", type=int, default=28)
    s.add_argument("--min", type=int, default=3)
    s.add_argument("--today", default=datetime.date.today().isoformat())
    s.add_argument("--root", default=".")
    args = ap.parse_args(argv)
    try:
        today = datetime.date.fromisoformat(args.today).isoformat()
    except ValueError:
        sys.exit("not a date (YYYY-MM-DD): %r" % args.today)
    if args.days < 1 or args.min < 2:
        sys.exit("--days must be at least 1 and --min at least 2")
    print(json.dumps(scan(os.path.abspath(args.root), today, args.days, args.min), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
