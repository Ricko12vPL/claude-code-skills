#!/usr/bin/env python3
"""Append-only decision log with a hash chain: .exec/decisions.jsonl

Every decision names an owner, what is expected to happen and when to check.
Outcomes are appended later, so the log can be scored for calibration.
"""
import argparse, contextlib, datetime, errno, hashlib, json, os, sys

try:
    import fcntl
except ImportError:   # not available on Windows
    fcntl = None
try:
    import msvcrt     # Windows: a byte-range lock on the lock file
except ImportError:
    msvcrt = None

ROLES = ("ceo", "coo", "cfo", "cto", "board", "operator")
KINDS = ("deploy-prod", "publish-package", "push-main", "force-push", "delete-data",
         "infra-apply", "db-migrate", "spend", "external-message", "other")
OUTCOMES = {"hit": 1.0, "partial": 0.5, "miss": 0.0}
STANCES = ("for", "against", "none")
BOARD = ("pass", "conditions", "block")
GENESIS = "0" * 64


def digest(prev, body):
    payload = prev + json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load(path):
    """The events of a log, from its path or from a file already open (the MCP server opens it once, checked)."""
    if hasattr(path, "read"):
        return [json.loads(line) for line in path if line.strip()]
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def verify(events):
    prev = GENESIS
    for i, ev in enumerate(events):
        body = {k: v for k, v in ev.items() if k not in ("hash", "prev")}
        if ev.get("prev") != prev or ev.get("hash") != digest(prev, body):
            return i
        prev = ev["hash"]
    return None


def append(path, body):
    events = load(path)
    broken = verify(events)
    if broken is not None:
        raise SystemExit("log is broken at line %d; refusing to append" % (broken + 1))
    prev = events[-1]["hash"] if events else GENESIS
    record = {**body, "prev": prev, "hash": digest(prev, body)}
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def state(events):
    """Fold events into one row per decision."""
    rows = {}
    for ev in events:
        if ev["type"] == "decision":
            rows[ev["id"]] = {**ev, "status": "open", "outcome": None}
        elif ev["type"] == "outcome" and ev["id"] in rows:
            rows[ev["id"]].update(status="closed", outcome=ev["outcome"], outcome_note=ev.get("note"),
                                  closed=ev["date"])
    return list(rows.values())


def parse_date(text):
    return datetime.date.fromisoformat(text).isoformat()


def parse_position(text):
    """'cfo:for:0.9' -> what a role recommended and how sure it was. 'cto:none' records a role without a position."""
    parts = text.split(":")
    try:
        role, stance = parts[0], parts[1]
        if role not in ROLES or role == "operator" or stance not in STANCES or len(parts) > 3:
            raise ValueError
        if stance == "none" and (len(parts) == 2 or parts[2].lower() in ("", "n/a", "na", "none")):
            return {"role": role, "stance": stance, "confidence": None}
        confidence = float(parts[2])
        if not 0 <= confidence <= 1:
            raise ValueError
    except (IndexError, ValueError):
        sys.exit("bad --position %r: use role:stance:confidence, for example cfo:for:0.8 "
                 "(stance is for, against or none; none needs no confidence)" % text)
    return {"role": role, "stance": stance, "confidence": confidence}


def role_forecasts(closed):
    """Brier score of each role's forecast, over the decisions it backed.

    A role's confidence is the probability that the outcome it expects from its own recommendation occurs.
    That is the decision's expected outcome only when the role recommended what was decided, so only
    'for' positions are scored. Opposition is counted separately, in role_dissent."""
    by = {}
    for row in closed:
        for pos in row.get("positions") or []:
            if pos.get("stance") == "for" and isinstance(pos.get("confidence"), (int, float)):
                by.setdefault(pos["role"], []).append((pos["confidence"] - OUTCOMES[row["outcome"]]) ** 2)
    return {role: {"n": len(xs), "brier": round(sum(xs) / len(xs), 4)} for role, xs in sorted(by.items())}


def role_dissent(closed):
    """How often each role opposed a decision, and how often that decision then missed."""
    by = {}
    for row in closed:
        for pos in row.get("positions") or []:
            if pos.get("stance") == "against":
                entry = by.setdefault(pos["role"], {"n": 0, "vindicated": 0})
                entry["n"] += 1
                entry["vindicated"] += 1 if row["outcome"] == "miss" else 0
    return dict(sorted(by.items()))


@contextlib.contextmanager
def locked(path):
    """Hold an exclusive lock across read, id allocation and append, so two sessions cannot write the same id.
    flock on Linux and macOS; on Windows, msvcrt's lock on the first byte of the lock file, waited for as long as
    another writer holds it. On a platform with neither, writing is refused."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path + ".lock", "a+") as handle:
        if fcntl:
            fcntl.flock(handle, fcntl.LOCK_EX)
        elif msvcrt:
            handle.seek(0)
            while True:
                try:
                    msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)   # LK_LOCK itself retries for about 10 s
                    break
                except OSError as error:   # still held by another writer: wait again; anything else is a real error
                    if error.errno not in (errno.EDEADLK, errno.EACCES):
                        raise
        else:   # without a lock two writers could take the same id; refuse rather than risk it
            raise SystemExit("this platform has no file lock (neither fcntl nor msvcrt); the desk's files cannot be written safely")
        try:
            yield
        finally:
            if fcntl:
                fcntl.flock(handle, fcntl.LOCK_UN)
            elif msvcrt:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--log", default=".exec/decisions.jsonl")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add")
    a.add_argument("--title", required=True)
    a.add_argument("--decision", required=True)
    a.add_argument("--owner", required=True, help="person accountable for the outcome")
    a.add_argument("--proposed-by", choices=ROLES, default="operator")
    a.add_argument("--reversible", choices=("yes", "no"), required=True)
    a.add_argument("--expected", required=True, help="what should be observable if the decision was right")
    a.add_argument("--confidence", type=float, required=True, help="probability the expectation holds, 0 to 1")
    a.add_argument("--review", required=True, help="date to check the outcome, YYYY-MM-DD")
    a.add_argument("--covers", nargs="*", default=[], choices=KINDS, help="irreversible actions this decision authorises")
    a.add_argument("--valid-until", default=None, help="last day the authorisation applies, YYYY-MM-DD")
    a.add_argument("--dissent", action="append", default=[], help="role: objection; repeatable")
    a.add_argument("--position", action="append", default=[], help="role:stance:confidence from a role memo; repeatable")
    a.add_argument("--board", choices=BOARD, default=None, help="the board's verdict on this decision")
    a.add_argument("--override", default=None, help="why the operator overrules a board block")
    a.add_argument("--date", default=datetime.date.today().isoformat())
    c = sub.add_parser("close")
    c.add_argument("--id", required=True)
    c.add_argument("--outcome", choices=sorted(OUTCOMES), required=True)
    c.add_argument("--note", default="")
    c.add_argument("--date", default=datetime.date.today().isoformat())
    l = sub.add_parser("list")
    l.add_argument("--status", choices=("open", "closed", "all"), default="open")
    d = sub.add_parser("review-due")
    d.add_argument("--today", default=datetime.date.today().isoformat())
    sub.add_parser("verify")
    sub.add_parser("score")
    args = ap.parse_args(argv)
    if args.cmd in ("add", "close"):
        with locked(args.log):
            return run(args)
    return run(args)


def run(args):
    events = load(args.log)

    if args.cmd == "verify":
        broken = verify(events)
        print(json.dumps({"events": len(events), "ok": broken is None, "broken_line": None if broken is None else broken + 1}))
        return 0 if broken is None else 1
    if args.cmd == "add":
        if not 0 <= args.confidence <= 1:
            sys.exit("confidence must be between 0 and 1")
        if args.reversible == "no" and not args.covers:
            sys.exit("an irreversible decision must name what it covers (--covers)")
        positions = [parse_position(p) for p in args.position]
        if args.board == "block" and not args.override:
            sys.exit("the board blocked this decision; record why you overrule it with --override")
        number = 1 + sum(1 for ev in events if ev["type"] == "decision")
        body = {"type": "decision", "id": "D-%04d" % number, "date": parse_date(args.date), "title": args.title,
                "decision": args.decision, "owner": args.owner, "proposed_by": args.proposed_by,
                "reversible": args.reversible == "yes", "expected": args.expected,
                "confidence": args.confidence, "review": parse_date(args.review), "covers": sorted(set(args.covers)),
                "valid_until": parse_date(args.valid_until) if args.valid_until else None, "dissent": args.dissent}
        if positions:
            body["positions"] = positions
        if args.board:
            body["board"] = args.board
        if args.override:
            body["override"] = args.override
        print(json.dumps(append(args.log, body), ensure_ascii=False))
        return 0
    rows = state(events)
    if args.cmd == "close":
        match = [r for r in rows if r["id"] == args.id]
        if not match:
            sys.exit("no such decision: " + args.id)
        if match[0]["status"] == "closed":
            sys.exit(args.id + " is already closed")
        body = {"type": "outcome", "id": args.id, "date": parse_date(args.date), "outcome": args.outcome, "note": args.note}
        print(json.dumps(append(args.log, body), ensure_ascii=False))
        return 0
    if args.cmd == "list":
        keep = [r for r in rows if args.status == "all" or r["status"] == args.status]
        print(json.dumps([{k: r[k] for k in ("id", "date", "title", "owner", "reversible", "review", "status", "outcome", "covers", "valid_until")}
                          for r in keep], ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "review-due":
        due = [r for r in rows if r["status"] == "open" and r["review"] <= parse_date(args.today)]
        print(json.dumps([{k: r[k] for k in ("id", "title", "owner", "expected", "confidence", "review")} for r in due],
                         ensure_ascii=False, indent=2))
        return 0
    closed = [r for r in rows if r["status"] == "closed"]
    by = {}
    for r in closed:
        by.setdefault(r["proposed_by"], []).append((r["confidence"] - OUTCOMES[r["outcome"]]) ** 2)
    brier = lambda xs: round(sum(xs) / len(xs), 4)
    everything = [x for xs in by.values() for x in xs]
    print(json.dumps({"closed": len(closed), "open": len(rows) - len(closed),
                      "brier": brier(everything) if everything else None,
                      "by_role": {role: {"n": len(xs), "brier": brier(xs)} for role, xs in sorted(by.items())},
                      "role_forecasts": role_forecasts(closed), "role_dissent": role_dissent(closed)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
