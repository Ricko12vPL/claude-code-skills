#!/usr/bin/env python3
"""The operator's inbox: what the desk wants a person to look at. Kept in .exec/inbox.jsonl.

Routines and the desk's agents add items; only the operator resolves them. An approved item
authorises nothing by itself: an irreversible action still needs a logged decision that covers it.

  python3 inbox.py add --kind approval --title "Deploy v2 to production" --body "CI is green" --ref <url>
  python3 inbox.py list                      open items; --status all for everything
  python3 inbox.py resolve --id I-0003 --status approved --note "go ahead on Friday"
  python3 inbox.py count

Kinds: approval (an action only the operator may take), review (a decision is due, with evidence),
draft (a branch, pull request or document is ready to look at), brief (a brief was written), note.
Append-only: resolving adds a line. Standard library only.
"""
import argparse, contextlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import decisions, trace  # noqa: E402

KINDS = ("approval", "review", "draft", "brief", "note")
RESOLVED = ("approved", "rejected", "done")


def load(path):
    """Items in the order they were added. A line that does not parse is skipped, not fatal."""
    items = {}
    if hasattr(path, "read") or os.path.exists(path):
        with (contextlib.nullcontext(path) if hasattr(path, "read") else open(path, encoding="utf-8")) as fh:
            for line in fh:
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(event, dict) or not isinstance(event.get("id"), str):
                    continue
                if event.get("type") == "item":
                    items[event["id"]] = dict(event, status="open", note=None, resolved=None)
                elif event.get("type") == "resolve" and event["id"] in items and event.get("status") in RESOLVED:
                    items[event["id"]].update(status=event["status"], note=event.get("note"), resolved=event.get("ts"))
    for item in items.values():
        item.pop("type", None)
    return list(items.values())


def count(items):
    opened = [i for i in items if i["status"] == "open"]
    by_kind = {}
    for item in opened:
        by_kind[item.get("kind")] = by_kind.get(item.get("kind"), 0) + 1
    return {"open": len(opened), "by_kind": dict(sorted(by_kind.items(), key=lambda kv: str(kv[0])))}


def write(path, event):
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(event, ensure_ascii=False) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--inbox", default=".exec/inbox.jsonl")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add")
    a.add_argument("--kind", choices=KINDS, required=True)
    a.add_argument("--title", required=True)
    a.add_argument("--body", default="")
    a.add_argument("--routine", default=None, help="the routine that raised it, if one did")
    a.add_argument("--ref", default=None, help="a decision id, a file path or a link")
    sub.add_parser("list").add_argument("--status", choices=("open", "resolved", "all"), default="open")
    r = sub.add_parser("resolve")
    r.add_argument("--id", required=True)
    r.add_argument("--status", choices=RESOLVED, required=True)
    r.add_argument("--note", default="")
    sub.add_parser("count")
    args = ap.parse_args(argv)
    with decisions.locked(args.inbox):
        items = load(args.inbox)
        if args.cmd == "add":
            title = " ".join(args.title.split())
            if not title or len(title) > 200:
                print("inbox: the title must be one line of 1 to 200 characters", file=sys.stderr)
                return 2
            number = max([int(i["id"][2:]) for i in items if i["id"][2:].isdigit()] or [0]) + 1
            event = {"type": "item", "id": "I-%04d" % number, "ts": trace.now_iso(), "kind": args.kind, "title": title,
                     "body": args.body[:4000], "routine": args.routine, "ref": args.ref}
            write(args.inbox, event)
            out = {"id": event["id"], "kind": args.kind, "title": title}
        elif args.cmd == "resolve":
            match = [i for i in items if i["id"] == args.id and i["status"] == "open"]
            if not match:
                print("inbox: there is no open item %s" % args.id, file=sys.stderr)
                return 2
            write(args.inbox, {"type": "resolve", "id": args.id, "ts": trace.now_iso(), "status": args.status, "note": args.note})
            out = {"id": args.id, "status": args.status}
        elif args.cmd == "count":
            out = count(items)
        else:
            out = [i for i in items if args.status == "all" or (i["status"] == "open") == (args.status == "open")]
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
