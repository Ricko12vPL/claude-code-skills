#!/usr/bin/env python3
"""Check draft posts against the publishing policy, and keep the record of what was published.

  python3 posts.py check .exec/drafts/posts/2027-01-12-calibration   the drafts in one folder
  python3 posts.py list                                              what has been published, newest first
  python3 posts.py record --dir <folder> --channel x --url <link>    the operator's record of a published post

A folder holds `x.md` (one post, or a thread with posts separated by a line holding only ---), `substack.md`
(`# title`, `## subtitle`, body) and `sources.md` (what each claim rests on; never published). The policy is the
`publishing` section of .exec/config.json; references/publishing.md describes it.

`check` prints {"ok", "errors", "warnings", "x", "substack"} and exits 0 when there are no errors, 1 otherwise. It
counts X posts as X does, conservatively: a link counts 23, a character outside X's light ranges (most emoji,
East Asian scripts) counts 2. It cannot judge meaning: an embargoed result described in other words passes.
Exit codes: 0 fine, 1 the drafts fail the check, 2 bad input. Standard library only.
"""
import argparse, datetime, json, os, re, sys

DEFAULTS = {"x_max_chars": 280, "x_max_posts": 7, "emoji": False, "max_hashtags": 0, "banned_phrases": [],
            "embargo": [], "venue": "", "review_until": ""}
URL = re.compile(r"https?://\S+", re.I)
LIGHT = ((0, 4351), (8192, 8205), (8208, 8223), (8242, 8247))   # what X counts as one character
EMOJI = re.compile("[%s-%s%s-%s%s-%s%s]" % (chr(0x1F000), chr(0x1FAFF), chr(0x2600), chr(0x27BF), chr(0x2B00), chr(0x2BFF),
                                             chr(0xFE0F)))   # most emoji, written as code points
HASHTAG = re.compile(r"(?<![\w&/])#[^\s#.,;:!?()]+")
ANNOUNCE = (r"\bunder\s+(?:double[- ]blind\s+)?review\b", r"\bour\s+submission\b")   # errors in the review period
HINTS = (r"\bsubmitted\s+to\b", r"\bcamera[- ]ready\b")   # warnings: "submitted to arXiv" is fine, "submitted to <venue>" is not
WORDS_PER_MINUTE = 230


class Bad(ValueError):
    pass


def project_root(start):
    if os.environ.get("CLAUDE_PROJECT_DIR"):
        return os.environ["CLAUDE_PROJECT_DIR"]
    probe = os.path.realpath(start)
    while True:
        if os.path.isdir(os.path.join(probe, ".exec")):
            return probe
        parent = os.path.dirname(probe)
        if parent == probe:
            return os.path.realpath(start)
        probe = parent


def policy(root):
    path = os.path.join(root, ".exec", "config.json")
    if not os.path.exists(path):
        return dict(DEFAULTS), False
    try:
        with open(path, encoding="utf-8") as fh:
            config = json.load(fh)
    except (OSError, ValueError) as exc:
        raise Bad(".exec/config.json cannot be read: %s" % exc)
    section = config.get("publishing") if isinstance(config, dict) else None
    if not isinstance(section, dict):
        return dict(DEFAULTS), False
    merged = dict(DEFAULTS)
    merged.update({k: v for k, v in section.items() if v is not None})
    return merged, True


def x_length(text):
    """The length X gives a post: a link is 23, a character outside the light ranges is 2."""
    total = 23 * len(URL.findall(text))
    rest = URL.sub("", text)
    for ch in rest:
        code = ord(ch)
        total += 1 if any(lo <= code <= hi for lo, hi in LIGHT) else 2
    return total


def split_thread(text):
    posts, current = [], []
    for line in text.splitlines():
        if line.strip() == "---":
            posts.append("\n".join(current).strip())
            current = []
        else:
            current.append(line)
    posts.append("\n".join(current).strip())
    return [p for p in posts if p]


def today():
    return os.environ.get("EXEC_DESK_TODAY") or datetime.date.today().isoformat()


def text_problems(name, text, rules, errors, warnings):
    """Emoji, hashtags, banned phrases, embargo terms and announcements of a submission, in one draft."""
    lower = text.lower()
    if not rules.get("emoji") and EMOJI.search(text):
        errors.append("%s: contains emoji, which the policy does not allow" % name)
    tags = HASHTAG.findall(text)
    if len(tags) > int(rules.get("max_hashtags") or 0):
        errors.append("%s: %d hashtags (%s), the policy allows %d" % (name, len(tags), " ".join(tags[:5]),
                                                                    int(rules.get("max_hashtags") or 0)))
    for phrase in rules.get("banned_phrases") or []:
        if isinstance(phrase, str) and phrase.strip() and phrase.lower() in lower:
            errors.append("%s: uses the banned phrase %r" % (name, phrase))
    now = today()
    for item in rules.get("embargo") or []:
        term = item.get("term") if isinstance(item, dict) else item
        until = item.get("until", "") if isinstance(item, dict) else ""
        if isinstance(term, str) and term.strip() and term.lower() in lower and (not until or now < str(until)):
            errors.append("%s: names the embargoed %r%s" % (name, term, (" before " + str(until)) if until else ""))
    until = str(rules.get("review_until") or "")
    venue = str(rules.get("venue") or "").strip()
    if until and now < until:
        patterns = list(ANNOUNCE)
        if venue:
            first = re.escape(venue.split()[0])
            patterns.append(r"\b%s\b[^.\n]{0,40}\b(paper|submission|submitted)\b" % first)
            patterns.append(r"\b(paper|submission)\b[^.\n]{0,40}\b%s\b" % first)
        for pattern in patterns:
            match = re.search(pattern, text, re.I)
            if match:
                errors.append("%s: %r announces a submission during the review period (until %s)" % (name, match.group(0), until))
                break
        for pattern in HINTS:
            match = re.search(pattern, text, re.I)
            if match:
                warnings.append("%s: %r may announce a submission during the review period; check what it names" % (name, match.group(0)))
    if "](" not in text and re.search(r"\[[^\]]*source[^\]]*\]", text, re.I):
        warnings.append("%s: a [source] note is left in the draft; sources belong in sources.md" % name)


def check(folder, root=None):
    if not os.path.isdir(folder):
        raise Bad("no such folder: %s" % folder)
    rules, has_policy = policy(root or project_root(folder))
    errors, warnings, report = [], [], {}
    if not has_policy:
        warnings.append("no publishing section in .exec/config.json: the defaults apply, and nothing is embargoed")
    files = {name: os.path.join(folder, name) for name in ("x.md", "substack.md", "sources.md")}
    if not any(os.path.isfile(files[n]) for n in ("x.md", "substack.md")):
        errors.append("no draft: write x.md, substack.md or both")
    if os.path.isfile(files["x.md"]):
        with open(files["x.md"], encoding="utf-8") as fh:
            text = fh.read()
        posts = split_thread(text)
        limit, most = int(rules.get("x_max_chars") or 280), int(rules.get("x_max_posts") or 7)
        lengths = [x_length(p) for p in posts]
        if not posts:
            errors.append("x.md is empty")
        if len(posts) > most:
            errors.append("x.md: %d posts, the policy allows %d" % (len(posts), most))
        errors += ["x.md post %d: %d characters as X counts them, the limit is %d" % (i, n, limit)
                   for i, n in enumerate(lengths, 1) if n > limit]
        text_problems("x.md", text, rules, errors, warnings)
        report["x"] = {"posts": len(posts), "lengths": lengths, "limit": limit}
    if os.path.isfile(files["substack.md"]):
        with open(files["substack.md"], encoding="utf-8") as fh:
            text = fh.read()
        lines = [l for l in text.splitlines() if l.strip()]
        title = lines[0][2:].strip() if lines and lines[0].startswith("# ") else ""
        subtitle = lines[1][3:].strip() if len(lines) > 1 and lines[1].startswith("## ") else ""
        if not title:
            errors.append("substack.md: the first line must be '# <title>'")
        elif len(title) > 60:
            warnings.append("substack.md: the title has %d characters; previews cut it near 60" % len(title))
        if not subtitle:
            warnings.append("substack.md: no '## <subtitle>' line after the title")
        words = len(re.findall(r"\b\w[\w'-]*\b", "\n".join(lines[2:] if subtitle else lines[1:])))
        if words and words < 300:
            warnings.append("substack.md: %d words is short for a Substack post" % words)
        text_problems("substack.md", text, rules, errors, warnings)
        report["substack"] = {"title": title, "words": words, "minutes": round(words / WORDS_PER_MINUTE, 1)}
    sources = ""
    if os.path.isfile(files["sources.md"]):
        with open(files["sources.md"], encoding="utf-8") as fh:
            sources = fh.read().strip()
    if not sources:
        errors.append("sources.md is missing or empty: list what each claim rests on")
    return {"ok": not errors, "errors": errors, "warnings": warnings, **report}


def log_path(root):
    return os.path.join(root, ".exec", "posts.jsonl")


def load(root):
    path, rows = log_path(root), []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if isinstance(row, dict):
                    rows.append(row)
    return rows


def record(root, folder, channel, url, title=None):
    if channel not in ("x", "substack", "other"):
        raise Bad("channel must be x, substack or other")
    if not re.match(r"https?://\S+$", url or ""):
        raise Bad("--url must be the link to the published post")
    rel = os.path.relpath(os.path.realpath(folder), os.path.realpath(root))
    if rel.startswith(".."):
        raise Bad("the folder must be inside the project")
    row = {"date": today(), "dir": rel, "channel": channel, "url": url}
    if title:
        row["title"] = title
    os.makedirs(os.path.join(root, ".exec"), exist_ok=True)
    with open(log_path(root), "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("folder")
    sub.add_parser("list")
    r = sub.add_parser("record")
    r.add_argument("--dir", required=True)
    r.add_argument("--channel", required=True)
    r.add_argument("--url", required=True)
    r.add_argument("--title")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "check":
            out = check(a.folder)
            print(json.dumps(out, ensure_ascii=False))
            return 0 if out["ok"] else 1
        root = project_root(os.getcwd())
        if a.cmd == "list":
            print(json.dumps({"published": list(reversed(load(root)))}, ensure_ascii=False))
            return 0
        print(json.dumps({"recorded": record(root, a.dir, a.channel, a.url, a.title)}, ensure_ascii=False))
        return 0
    except Bad as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 2


if __name__ == "__main__":
    sys.exit(main())
