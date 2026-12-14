#!/usr/bin/env python3
"""The desk's memory: .exec/memory.jsonl, facts it can trust and knows when to doubt.

Each fact has a key, a value, the source it came from, the date it was learnt and a date to check it again.
The file is append-only. A fact that contradicts the one held for its key is kept beside it and the key is
flagged as a conflict; nothing is overwritten. Only the operator settles a conflict, by naming the fact to keep.

  python3 memory.py add --key price.list --value "19 USD a month" --source src/pricing.ts
  python3 memory.py get --key price.list
  python3 memory.py list [--conflicts] [--due] [--key-prefix price.]
  python3 memory.py settle --key price.list --keep M-0002 --note "the pricing page is current"
"""
import argparse, contextlib, datetime, json, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import decisions  # noqa: E402

REVIEW_DAYS = 90
ID = re.compile(r"M-(\d{4,})")
ROLES = ("operator", "desk", "ceo", "coo", "cfo", "cto", "board", "staff", "reviewer", "publisher", "routine")


def parse_date(text):
    try:
        return datetime.date.fromisoformat(text).isoformat()
    except (TypeError, ValueError):
        sys.exit("not a date (YYYY-MM-DD): %r" % text)


def well_formed(event):
    """Has this event every field the memory reads, each of the right kind? One that has not is skipped whole."""
    if not isinstance(event, dict) or not isinstance(event.get("key"), str):
        return False
    if event.get("type") == "fact":
        return all(isinstance(event.get(f), str) for f in ("id", "value", "source", "date", "review")) and ID.fullmatch(event["id"])
    return event.get("type") == "settle" and isinstance(event.get("keep"), str)


def load(path):
    """The events in order. A line that does not parse is skipped: one bad line must not hide the rest."""
    events = []
    try:
        with (contextlib.nullcontext(path) if hasattr(path, "read") else open(path, encoding="utf-8")) as fh:
            for line in fh:
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if well_formed(event):
                    events.append(event)
    except FileNotFoundError:
        pass
    return events


def state(events):
    """For each key, the facts held now: one when they agree, several when they contradict each other."""
    held, facts = {}, {}
    for event in events:
        key = event["key"]
        if event["type"] == "fact":
            facts[event["id"]] = event
            current = held.get(key, [])
            if all(f["value"] == event["value"] for f in current):
                held[key] = [event]          # the same value again, from a newer source or date: it replaces the older
            else:
                held[key] = [f for f in current if f["value"] != event["value"]] + [event]
        elif event.get("keep") in facts and facts[event["keep"]]["key"] == key:
            held[key] = [facts[event["keep"]]]
    return held


def row(key, facts, today):
    values = {f["value"] for f in facts}
    return {"key": key, "status": "conflict" if len(values) > 1 else "ok",
            "due": any(f["review"] <= today for f in facts), "facts": facts}


def append(path, event):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a+b") as fh:
        fh.seek(0, os.SEEK_END)
        if fh.tell():   # a write cut short leaves no newline; end that line first, so the new event stands alone
            fh.seek(-1, os.SEEK_END)
            ended = fh.read(1) == b"\n"
            fh.seek(0, os.SEEK_END)
            if not ended:
                fh.write(b"\n")
        fh.write((json.dumps(event, ensure_ascii=False) + "\n").encode("utf-8"))
    return event


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    ap.add_argument("--file", default=".exec/memory.jsonl")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add", allow_abbrev=False)
    a.add_argument("--key", required=True, help="a short dotted name, such as price.list or customers.paying")
    a.add_argument("--value", required=True)
    a.add_argument("--source", required=True, help="where it came from: a file, a link, a person, a decision id")
    a.add_argument("--by", choices=ROLES, default="desk", help="who recorded it; the source says where it came from")
    a.add_argument("--date", default=datetime.date.today().isoformat(), help="when it was learnt")
    a.add_argument("--review", default=None, help="when to check it again; %d days after --date if left out" % REVIEW_DAYS)
    g = sub.add_parser("get", allow_abbrev=False)
    g.add_argument("--key", required=True)
    g.add_argument("--today", default=datetime.date.today().isoformat())
    li = sub.add_parser("list", allow_abbrev=False)
    li.add_argument("--conflicts", action="store_true")
    li.add_argument("--due", action="store_true")
    li.add_argument("--key-prefix", default="")
    li.add_argument("--today", default=datetime.date.today().isoformat())
    s = sub.add_parser("settle", allow_abbrev=False)
    s.add_argument("--key", required=True)
    s.add_argument("--keep", required=True, help="the id of the fact that holds")
    s.add_argument("--note", default="")
    s.add_argument("--date", default=datetime.date.today().isoformat())
    args = ap.parse_args(argv)
    if args.cmd in ("add", "settle"):
        # one writer at a time across reading, numbering and appending, as decisions.py and inbox.py do
        os.makedirs(os.path.dirname(args.file) or ".", exist_ok=True)
        with decisions.locked(args.file):
            return command(args)
    return command(args)


def command(args):
    events = load(args.file)
    held = state(events)
    if args.cmd == "add":
        date = parse_date(args.date)
        review = parse_date(args.review) if args.review else (datetime.date.fromisoformat(date) + datetime.timedelta(days=REVIEW_DAYS)).isoformat()
        if not args.key.strip() or not args.value.strip() or not args.source.strip():
            sys.exit("a fact needs a key, a value and a source")
        number = 1 + max([int(ID.fullmatch(e["id"]).group(1)) for e in events if e["type"] == "fact"] or [0])
        conflicts = [f["id"] for f in held.get(args.key, []) if f["value"] != args.value]
        event = {"type": "fact", "id": "M-%04d" % number, "key": args.key, "value": args.value, "source": args.source,
                 "by": args.by, "date": date, "review": review, "conflicts_with": conflicts}
        print(json.dumps(append(args.file, event), ensure_ascii=False))
        return 0
    if args.cmd == "settle":
        known = {e["id"]: e for e in events if e["type"] == "fact"}
        if args.key not in held:
            sys.exit("nothing is remembered under %s" % args.key)
        if args.keep not in known or known[args.keep]["key"] != args.key:
            sys.exit("%s is not a fact about %s" % (args.keep, args.key))
        event = {"type": "settle", "key": args.key, "keep": args.keep, "note": args.note, "date": parse_date(args.date)}
        print(json.dumps(append(args.file, event), ensure_ascii=False))
        return 0
    today = parse_date(args.today)
    if args.cmd == "get":
        if args.key not in held:
            sys.exit("nothing is remembered under %s" % args.key)
        print(json.dumps(row(args.key, held[args.key], today), ensure_ascii=False, indent=2))
        return 0
    rows = [row(key, facts, today) for key, facts in sorted(held.items()) if key.startswith(args.key_prefix)]
    rows = [r for r in rows if (not args.conflicts or r["status"] == "conflict") and (not args.due or r["due"])]
    print(json.dumps(rows, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
