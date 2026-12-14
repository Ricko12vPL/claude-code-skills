#!/usr/bin/env python3
"""Check a role memo or a board memo against the fixed format in references/roles/_shared.md, and the reports of
staff, the reviewer and the publisher against the formats in their playbooks.

  python3 memo.py validate memo.txt
  python3 memo.py validate --kind board -      (reads standard input)
  python3 memo.py validate --kind review review.txt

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


REVIEW_LABELS = ("REVIEW OF", "VENUE", "SUMMARY", "CLAIMS", "STRENGTHS", "WEAKNESSES", "QUESTIONS FOR THE AUTHORS",
                 "REQUIRED BEFORE SUBMISSION", "SCORES", "RECOMMENDATION")
REVIEW_LISTS = ("CLAIMS", "STRENGTHS", "WEAKNESSES", "QUESTIONS FOR THE AUTHORS", "REQUIRED BEFORE SUBMISSION")
CLAIM_VERDICTS = ("supported", "partly", "not supported", "not checkable")
RECOMMENDATIONS = ("accept", "weak accept", "borderline", "weak reject", "reject", "publish", "publish after changes",
                   "do not publish")
SCORE_RANGES = {"soundness": 4, "presentation": 4, "contribution": 4, "overall": 10, "confidence": 5}
POST_LABELS = ("POST", "CHANNELS", "IDEA", "SOURCES", "LEFT OUT", "CHECKS", "NOT DONE", "FOR THE OPERATOR")


def sections(text, labels, lists):
    """A report's sections: list sections become their items, the rest their text. Repeated labels count once."""
    found, current = {}, None
    head = re.compile(r"^\s*(%s):\s*(.*)$" % "|".join(re.escape(label) for label in labels))
    for raw in str(text or "").splitlines():
        line = raw.strip()
        match = head.match(line)
        if match and match.group(1) not in found:
            current = match.group(1)
            found[current] = [] if current in lists else match.group(2).strip()
            if current in lists and match.group(2).strip():
                found[current].append(match.group(2).strip())
        elif current in lists and line.startswith("- "):
            found[current].append(line[2:].strip())
    return found


def validate_review(text):
    """Problems in a reviewer's report: every section present, claims with a verdict, findings with a location,
    scores in range and a recommendation from the list."""
    f = sections(text, REVIEW_LABELS, REVIEW_LISTS)
    errors = ["missing section: " + label for label in REVIEW_LABELS if label not in f]
    for label in ("REVIEW OF", "SUMMARY"):
        if label in f and not f[label]:
            errors.append(label + " is empty")
    if "CLAIMS" in f:
        if not f["CLAIMS"]:
            errors.append("CLAIMS needs at least one claim")
        for i, claim in enumerate(f["CLAIMS"], 1):
            verdict = claim.rsplit("|", 1)[-1].strip().lower() if "|" in claim else ""
            if verdict not in CLAIM_VERDICTS:
                errors.append("claim %d must end with | supported, partly, not supported or not checkable" % i)
    for label in ("STRENGTHS", "WEAKNESSES"):
        errors += ["%s item %d has no [location]" % (label.lower(), i) for i, item in enumerate(f.get(label, []), 1)
                   if not re.search(r"\[[^\]]+\]", item)]
    if "WEAKNESSES" in f and not f["WEAKNESSES"]:
        errors.append("WEAKNESSES needs at least one item")
    recommendation = str(f.get("RECOMMENDATION", "")).strip().rstrip(".").lower()
    if "RECOMMENDATION" in f and recommendation not in RECOMMENDATIONS:
        errors.append("RECOMMENDATION must be one of: " + ", ".join(RECOMMENDATIONS))
    scores = str(f.get("SCORES", ""))
    of_post = bool(re.search(r"drafts/posts/|\b(?:x|substack)\.md\b|\bpost\b|\bthread\b", str(f.get("REVIEW OF", "")), re.I))
    if recommendation in ("publish", "publish after changes", "do not publish") and not of_post:
        errors.append("RECOMMENDATION: publish, publish after changes and do not publish are for a drafted post; "
                      "REVIEW OF names no post")
    if "SCORES" in f and not (of_post and "not applicable" in scores.lower()):
        # The venue's own scale is welcome (quality, clarity, significance...): overall and confidence are required,
        # and a score named here must fall in its range.
        found, scales = {}, {}
        for part in re.split(r"[,;]", scores):   # "overall 5", "overall rating: 5", "confidence 4 (12 of 40 checked)"
            # "soundness 8/10" states its own scale, as a venue that rescales a score does
            m = re.match(r"\s*([A-Za-z][\w-]*)(?:\s+[A-Za-z][\w-]*)?\s*[:=]?\s*(\d+(?:\.\d+)?)(?![\d.])(?:\s*/\s*(\d+))?", part)
            if m:
                found[m.group(1).lower()] = float(m.group(2))
                if m.group(3):   # a stated scale from 3 to 10, as review forms use; anything else is checked as unstated
                    if 3 <= int(m.group(3)) <= 10:
                        scales[m.group(1).lower()] = int(m.group(3))
        for name in ("overall", "confidence"):
            if name not in found:
                errors.append("SCORES has no %s" % name)
        for name, value in found.items():
            top = scales.get(name) or SCORE_RANGES.get(name, 10)
            if not 1 <= value <= top or value != int(value):
                errors.append("SCORES: %s must be a whole number from 1 to %d" % (name, top))
    return errors


def validate_post(text):
    """Problems in a publisher's report: every section present, the draft named, its sources listed and its check run."""
    f = sections(text, POST_LABELS, ("SOURCES",))
    errors = ["missing section: " + label for label in POST_LABELS if label not in f]
    for label in ("POST", "IDEA", "CHECKS", "FOR THE OPERATOR"):
        if label in f and not f[label]:
            errors.append(label + " is empty")
    if "SOURCES" in f and not f["SOURCES"]:
        errors.append("SOURCES needs at least one claim with its source")
    errors += ["source %d must be <claim> | <source>" % i for i, item in enumerate(f.get("SOURCES", []), 1) if "|" not in item]
    return errors


def validate(text, kind="role"):
    """Return a list of problems; an empty list means the memo keeps the format."""
    if kind == "staff":
        return validate_report(text)
    if kind == "review":
        return validate_review(text) if str(text or "").strip() else ["empty review"]
    if kind == "post":
        return validate_post(text) if str(text or "").strip() else ["empty report"]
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
    v.add_argument("--kind", choices=("role", "board", "staff", "review", "post"), default="role")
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
