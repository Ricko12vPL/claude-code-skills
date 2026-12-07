#!/usr/bin/env python3
"""Check a role memo or a board memo against the fixed format in references/roles/_shared.md.

  python3 memo.py validate memo.txt
  python3 memo.py validate --kind board -      (reads standard input)

Prints {"ok": ..., "errors": [...]} and exits 0 when the memo is well formed, 1 when it is not.
"""
import argparse, json, re, sys

LABELS = ("ROLE", "POSITION", "CONFIDENCE", "EXPECTED OUTCOME", "REVERSIBLE", "REASONS", "RISKS", "DATA MISSING",
          "WHAT WOULD CHANGE MY MIND")
LISTS = ("REASONS", "RISKS", "DATA MISSING", "WHAT WOULD CHANGE MY MIND")
VERDICTS = ("PASS", "PASS WITH CONDITIONS", "BLOCK")
_LABEL = re.compile(r"^\s*(%s):\s*(.*)$" % "|".join(re.escape(label) for label in LABELS))
_VERDICT = re.compile(r"^\s*VERDICT:\s*(.*?)\s*$")


def parse(text):
    """Split a memo into its sections. List sections become lists of items; the rest are strings."""
    fields, current, verdicts, after = {}, None, [], []
    for raw in str(text or "").splitlines():
        line = raw.strip()
        verdict = _VERDICT.match(line)
        if verdict:
            verdicts.append(verdict.group(1))
            current = "VERDICT"
            continue
        label = _LABEL.match(line)
        if label:
            current = label.group(1)
            fields[current] = [] if current in LISTS else label.group(2).strip()
        elif current == "VERDICT":
            if line and not line.startswith("```"):
                after.append(line)
        elif current in LISTS and line.startswith("- "):
            fields[current].append(line[2:].strip())
    fields["VERDICTS"], fields["AFTER VERDICT"] = verdicts, after
    return fields


STAFF_LABELS = ("BRIEF", "DONE", "BRANCH", "PULL REQUEST", "FILES", "CHECKS NOT RUN", "NOT DONE", "FOR THE OPERATOR")


def validate_report(text):
    """Problems in a staff report: every section present, and the ones that carry the result not left empty."""
    found = {}
    for raw in str(text or "").splitlines():
        for label in STAFF_LABELS:
            if raw.strip().startswith(label + ":") and label not in found:
                found[label] = raw.strip()[len(label) + 1:].strip()
    errors = ["missing section: " + label for label in STAFF_LABELS if label not in found]
    return errors + [label + " is empty" for label in ("BRIEF", "DONE", "CHECKS NOT RUN", "NOT DONE") if label in found and not found[label]]


def validate(text, kind="role"):
    """Return a list of problems; an empty list means the memo keeps the format."""
    if kind == "staff":
        return validate_report(text)
    if not str(text or "").strip():
        return ["empty memo"]
    f, errors = parse(text), []
    errors += ["missing section: " + label for label in LABELS if label not in f]
    for label in ("ROLE", "POSITION"):
        if label in f and not f[label]:
            errors.append(label + " is empty")
    if str(f.get("POSITION", "")).strip().rstrip(".").lower() == "none":
        if "DATA MISSING" in f and not f["DATA MISSING"]:
            errors.append("POSITION none needs at least one DATA MISSING item")
    else:
        if "CONFIDENCE" in f:
            try:
                in_range = 0 <= float(f["CONFIDENCE"]) <= 1
            except ValueError:
                in_range = False
            if not in_range:
                errors.append("CONFIDENCE must be a number from 0 to 1")
        if "REVERSIBLE" in f and not re.match(r"(?i)(yes|no)\b", f["REVERSIBLE"]):
            errors.append("REVERSIBLE must start with yes or no")
        if "REASONS" in f:
            if not f["REASONS"]:
                errors.append("at least one reason is required")
            errors += ["reason %d has no [source]" % i for i, reason in enumerate(f["REASONS"], 1)
                       if not re.search(r"\[[^\]]+\]", reason)]
        if "WHAT WOULD CHANGE MY MIND" in f and not f["WHAT WOULD CHANGE MY MIND"]:
            errors.append("WHAT WOULD CHANGE MY MIND needs at least one item")
    if len(f.get("REASONS", [])) > 5:
        errors.append("at most 5 reasons, found %d" % len(f["REASONS"]))
    if len(f.get("RISKS", [])) > 3:
        errors.append("at most 3 risks, found %d" % len(f["RISKS"]))
    if kind == "board":
        if not f["VERDICTS"]:
            errors.append("missing VERDICT line")
        elif len(f["VERDICTS"]) > 1:
            errors.append("more than one VERDICT line")
        elif f["VERDICTS"][0] not in VERDICTS:
            errors.append("VERDICT must be PASS, PASS WITH CONDITIONS or BLOCK")
        elif f["VERDICTS"][0] == "PASS WITH CONDITIONS" and not f["AFTER VERDICT"]:
            errors.append("PASS WITH CONDITIONS must list at least one condition")
        elif f["VERDICTS"][0] == "BLOCK" and not f["AFTER VERDICT"]:
            errors.append("BLOCK must say what evidence would lift it")
    return errors


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate")
    v.add_argument("--kind", choices=("role", "board", "staff"), default="role")
    v.add_argument("file", help="path to the memo, or - for standard input")
    args = ap.parse_args(argv)
    if args.file == "-":
        text = sys.stdin.read()
    else:
        with open(args.file, encoding="utf-8") as fh:
            text = fh.read()
    errors = validate(text, args.kind)
    print(json.dumps({"ok": not errors, "errors": errors}))
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
