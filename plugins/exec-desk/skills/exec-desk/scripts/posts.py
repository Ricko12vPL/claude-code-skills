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
            "embargo": [], "venue": "", "review_until": "", "post_with": "", "x_handle": "", "substack_url": ""}
URL = re.compile(r"https?://\S+?(?=[.,;:!?)\]'\"]*(?:\s|$))", re.I)   # trailing punctuation is text, as X counts it
LIGHT = ((0, 4351), (8192, 8205), (8208, 8223), (8242, 8247))   # what X counts as one character
# Characters shown as emoji by default, written as code points: the emoji planes, the symbols of 2600-26FF but the
# plain stars, the dingbats that render as emoji (not the check mark 2713), and the few emoji in other blocks.
_EMOJI_POINTS = [(0x1F000, 0x1FAFF), (0x2600, 0x2604), (0x2607, 0x26FF), (0x2B05, 0x2B07), (0x2B1B, 0x2B1C),
                 (0x2B50, 0x2B50), (0x2B55, 0x2B55), (0x231A, 0x231B), (0x23E9, 0x23F3), (0x23F8, 0x23FA),
                 (0x25AA, 0x25AB), (0x25B6, 0x25B6), (0x25C0, 0x25C0), (0x25FB, 0x25FE), (0x2702, 0x2702),
                 (0x2705, 0x2705), (0x2708, 0x270D), (0x270F, 0x270F), (0x2712, 0x2712), (0x2714, 0x2714),
                 (0x2716, 0x2716), (0x271D, 0x271D), (0x2721, 0x2721), (0x2728, 0x2728), (0x2733, 0x2734),
                 (0x2744, 0x2744), (0x2747, 0x2747), (0x274C, 0x274C), (0x274E, 0x274E), (0x2753, 0x2755),
                 (0x2757, 0x2757), (0x2763, 0x2764), (0x2795, 0x2797), (0x27A1, 0x27A1), (0x27B0, 0x27B0),
                 (0x27BF, 0x27BF), (0xFE0F, 0xFE0F)]
EMOJI = re.compile("[%s]" % "".join("%s-%s" % (chr(a), chr(b)) for a, b in _EMOJI_POINTS))
# A hashtag has a letter in it, as on X: "#1" and "PR #25" are not hashtags, nor is a markdown anchor "(#method)".
HASHTAG = re.compile(r"(?<![\w&/(])#(?=[^\s#.,;:!?()]*[^\W\d_])[^\s#.,;:!?()]+")
WORK = r"\b(?:paper|papers|submission|manuscript|preprint|work|results?)\b"
# errors in the review period: the work said to be under review or submission, or "our submission"
ANNOUNCE = (WORK + r"[^.\n]{0,40}\bunder\s+(?:double[- ]blind\s+)?(?:review|submission)\b",
            r"\bunder\s+submission\b", r"\bour\s+submission\b")
# warnings: "under review" and "submitted to" can be about other things ("submitted to arXiv" is fine)
HINTS = (r"\bunder\s+review\b", r"\bsubmitted\s+to\b", r"\bcamera[- ]ready\b")
VENUE_SKIP = {"the", "a", "an", "of", "on", "for", "and", "in", "conference", "workshop", "international", "annual",
              "proceedings", "journal", "track", "main"}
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
    for key in ("x_max_chars", "x_max_posts", "max_hashtags"):
        if isinstance(merged[key], bool) or not isinstance(merged[key], int) or merged[key] < 0:
            raise Bad("publishing.%s in .exec/config.json must be a whole number" % key)
    if not isinstance(merged["emoji"], bool):
        raise Bad("publishing.emoji in .exec/config.json must be true or false")
    if not isinstance(merged["banned_phrases"], list) or not all(isinstance(p, str) for p in merged["banned_phrases"]):
        raise Bad("publishing.banned_phrases in .exec/config.json must be a list of phrases")
    if not isinstance(merged["embargo"], list):
        raise Bad("publishing.embargo in .exec/config.json must be a list of {term, until}")
    for item in merged["embargo"]:
        until = item.get("until", "") if isinstance(item, dict) else ""
        if until and not re.match(r"\d{4}-\d{2}-\d{2}$", str(until)):
            raise Bad("publishing.embargo: until must be a date, YYYY-MM-DD")
    for key in ("venue", "review_until", "post_with", "x_handle", "substack_url"):
        if not isinstance(merged[key], str):
            raise Bad("publishing.%s in .exec/config.json must be text" % key)
    if merged["post_with"] not in ("", "chrome"):
        raise Bad('publishing.post_with must be "chrome" or left out')
    if merged["x_handle"] and not re.fullmatch(r"[A-Za-z0-9_]{1,15}", merged["x_handle"]):
        raise Bad("publishing.x_handle must be the X handle, without the @")
    merged["substack_url"] = merged["substack_url"].rstrip("/")
    if merged["substack_url"] and not re.fullmatch(r"https://[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+", merged["substack_url"]):
        raise Bad("publishing.substack_url must be the publication's address alone, such as https://name.substack.com")
    if merged["review_until"] and not re.match(r"\d{4}-\d{2}-\d{2}$", merged["review_until"]):
        raise Bad("publishing.review_until must be a date, YYYY-MM-DD")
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
    if len(tags) > rules["max_hashtags"]:
        errors.append("%s: %d hashtags (%s), the policy allows %d" % (name, len(tags), " ".join(tags[:5]), rules["max_hashtags"]))
    for phrase in rules.get("banned_phrases") or []:
        if isinstance(phrase, str) and phrase.strip() and phrase.lower() in lower:
            errors.append("%s: uses the banned phrase %r" % (name, phrase))
    now = today()
    for item in rules.get("embargo") or []:
        term = item.get("term") if isinstance(item, dict) else item
        until = item.get("until", "") if isinstance(item, dict) else ""
        if isinstance(term, str) and term.strip() and term.lower() in lower and (not until or now <= str(until)):
            errors.append("%s: names the embargoed %r%s" % (name, term, (" before " + str(until)) if until else ""))
    until = str(rules.get("review_until") or "")
    venue = str(rules.get("venue") or "").strip()
    if until and now <= until:
        patterns = list(ANNOUNCE)
        word = venue_word(venue)
        if word:
            v, year = re.escape(word), re.search(r"\b(?:19|20)\d{2}\b", venue)
            patterns.append(r"\b(?:submitted|submitting|submit|submission)\b[^.\n]{0,40}\b%s\b" % v)
            patterns.append(r"\b%s\b[^.\n]{0,40}\b(?:submission|submitted|under\s+review|reviews?|reviewers?|rebuttal)\b" % v)
            # "our NeurIPS paper", "my NeurIPS 2027 submission"; not "my NeurIPS 2025 paper" or "my favourite NeurIPS talk"
            patterns.append(r"\b(?:our|my)\s+(?:\w+\s+){0,2}?%s(?:\s+%s)?\s+(?:paper|submission|work|preprint)\b"
                            % (v, re.escape(year.group(0)) if year else r"(?!\d)"))
            patterns.append(r"\b%s\b\s+(?:\d{4}\s+)?(?:paper|submission)\b[^.\n]{0,40}\b(?:our|my|we)\b" % v)
        for pattern in patterns:
            match = re.search(pattern, text, re.I)
            if match:
                errors.append("%s: %r announces a submission during the review period (until %s)" % (name, match.group(0), until))
                break
        for pattern in HINTS:
            match = re.search(pattern, text, re.I)
            if match:
                warnings.append("%s: %r may announce a submission during the review period; check what it names" % (name, match.group(0)))
    if re.search(r"\[[^\]]*source[^\]]*\](?!\()", text, re.I):
        warnings.append("%s: a [source] note is left in the draft; sources belong in sources.md" % name)


def venue_word(venue):
    """The word of the venue's name that identifies it: NeurIPS in "NeurIPS 2027", Web in "The Web Conference"."""
    for word in re.findall(r"[^\W\d_][\w-]*", venue or ""):
        if word.lower() not in VENUE_SKIP and len(word) >= 3:
            return word
    return ""


def read_text(path):
    try:
        with open(path, encoding="utf-8") as fh:
            return fh.read()
    except UnicodeDecodeError:
        raise Bad("%s is not UTF-8 text" % path)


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
    if rules.get("post_with"):   # publishing in Chrome needs to know where each drafted channel lives
        if os.path.isfile(files["x.md"]) and not rules["x_handle"]:
            errors.append("x.md is drafted and post_with is set, but publishing.x_handle is missing")
        if os.path.isfile(files["substack.md"]) and not rules["substack_url"]:
            errors.append("substack.md is drafted and post_with is set, but publishing.substack_url is missing")
    if os.path.isfile(files["x.md"]):
        text = read_text(files["x.md"])
        posts = split_thread(text)
        limit, most = rules["x_max_chars"] or 280, rules["x_max_posts"] or 7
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
        text = read_text(files["substack.md"])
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
        sources = read_text(files["sources.md"]).strip()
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
    drafts = os.path.realpath(os.path.join(root, ".exec", "drafts", "posts"))
    real = os.path.realpath(folder)
    try:
        inside = os.path.commonpath([real, drafts]) == drafts and real != drafts
    except ValueError:   # another drive on Windows
        inside = False
    if not inside or not os.path.isdir(real):
        raise Bad("--dir must be a draft folder under .exec/drafts/posts/")
    rel = os.path.relpath(real, os.path.realpath(root)).replace(os.sep, "/")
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
