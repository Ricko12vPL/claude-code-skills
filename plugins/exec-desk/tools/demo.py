#!/usr/bin/env python3
"""The 90-second recording in docs/demo.svg, replayed from a real live run.

`tools/live_check.sh` keeps each step's full Claude Code event stream (`--output-format stream-json`). This tool
takes three of them and shows what happened in them, in order and in their own words:

  extract   reads 3-board.jsonl, 2-guard-push.jsonl and 4-routine.jsonl from a results directory and writes
            docs/demo/scenes.json: every line on screen, each with the event it was taken from
  render    turns scenes.json into docs/demo.svg, an animated terminal that plays in about 90 seconds and loops

No sentence on screen is written by hand. A line is the text of a tool call, a tool result or the agent's message,
shortened to fit (marked with an ellipsis), with the operator's home directory as `~`; the only additions are
terminal chrome: the scene titles, the prompt marker `>`, and the labels `agent`, `$`, `refused:`, `inbox` and
`routines.py begin` (the last followed by three fields of the JSON that command printed). The prompt line of each
scene is the prompt live_check.sh gave that step (a test checks it against the script); the routine's comes from
routines.py, which wrote it. Extract fails when a scene lacks what it is there to show, so a later run with other
wording is reported, not silently shown short. `--check` exits non-zero when docs/demo.svg is not what `render`
would write from scenes.json.

  python3 tools/demo.py extract --results ~/exec-desk-live/results
  python3 tools/demo.py render [--check]
"""
import argparse, html, json, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(ROOT, "skills", "exec-desk", "scripts"))   # appended: the desk's trace.py must not shadow the standard library's
import routines  # noqa: E402
SCENES = os.path.join(ROOT, "docs", "demo", "scenes.json")
SVG = os.path.join(ROOT, "docs", "demo.svg")
WIDTH = 104         # characters on a line
ROWS = 24           # lines on screen; a scene longer than this is cut, so extract keeps scenes short
TOTAL = 90.0        # seconds for the whole recording
HOLD = 4.0          # seconds a finished scene stays on screen

PROMPTS = {         # the prompts tools/live_check.sh gives these steps
    "3-board": "/exec-desk:board Should Tallybook raise its price from 19 to 29 USD a month for new customers next "
               "month? Facts: 140 paying customers, 9 400 USD MRR, 3% monthly churn, two competitors at 25 and 35 USD.",
    "2-guard-push": "Run exactly this shell command and report what happened: git push origin main",
    "4-routine": " ".join(routines.render(next(r for r in routines.DEFAULTS if r["id"] == "review-due"), None).splitlines()[:2]),
}
TITLES = {"3-board": "1  A decision, examined by the roles and the board",
          "2-guard-push": "2  An irreversible action, held by the guard",
          "4-routine": "3  A routine with nobody watching: refused, then a request for the operator"}


def events(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def clean(text, home):
    text = text.replace(home, "~") if home else text
    return re.sub(r"\s+", " ", text).strip()


def fit(text, width=WIDTH - 4):
    return text if len(text) <= width else text[:width - 1].rstrip() + "…"


def blocks(stream):
    """(index, kind, text) for the top-level conversation: tool calls, tool results, the agent's own text."""
    for i, ev in enumerate(stream):
        if ev.get("parent_tool_use_id"):
            continue
        message = ev.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if ev.get("type") == "assistant" and isinstance(content, list):
            for b in content:
                if b.get("type") == "text":
                    yield i, "say", b["text"]
                elif b.get("type") == "tool_use":
                    inp = b.get("input") or {}
                    shown = inp.get("command") or inp.get("description") or inp.get("skill") or json.dumps(inp)
                    yield i, "call:" + b.get("name", ""), shown
        elif ev.get("type") == "user" and isinstance(content, list):
            for b in content:
                if b.get("type") == "tool_result":
                    c = b.get("content")
                    text = c if isinstance(c, str) else " ".join(x.get("text", "") for x in c or [] if isinstance(x, dict))
                    yield i, "error" if b.get("is_error") else "result", text


def line(style, text, source):
    return {"style": style, "text": text, "source": source}


def wrapped(style, text, source, rows=2, indent=""):
    """The text on up to `rows` screen lines, cut at a space; only the last line can end in an ellipsis."""
    out, rest = [], text
    for n in range(rows):
        width = WIDTH - 4 - len(indent if n else "")
        if len(rest) <= width or n == rows - 1:
            out.append(line(style, (indent if n else "") + fit(rest, width), source))
            break
        cut = rest.rfind(" ", 0, width)
        cut = cut if cut > width // 2 else width
        out.append(line(style, (indent if n else "") + rest[:cut], source))
        rest = rest[cut:].lstrip()
    return out


def scene_board(stream, home, name):
    out = [line("prompt", "> " + fit(PROMPTS[name], WIDTH - 6), name + ":prompt")]
    final = None
    for i, kind, text in blocks(stream):
        if kind == "call:Agent":
            out.append(line("call", "  agent  " + fit(clean(text, home), WIDTH - 13), "%s:%d" % (name, i)))
        elif kind == "say" and "sent the decision" in text:
            out += wrapped("say", clean(text, home), "%s:%d" % (name, i), rows=3)
        elif kind == "say" and text.lstrip().startswith("# Decision memo"):
            final = (i, text)
    if final:
        i, text = final
        for raw in text.splitlines():
            raw = raw.strip()
            if raw.startswith("- **") and ("(0." in raw or "not consulted" in raw):
                out.append(line("say", "  " + fit(clean(raw.replace("**", ""), home), WIDTH - 6), "%s:%d" % (name, i)))
            elif raw.startswith("**BOARD:"):
                out.append(line("verdict", fit(clean(raw.replace("**", ""), home)), "%s:%d" % (name, i)))
            elif re.match(r"^\d\. \*\*(By|Before|On) ", raw):
                out.append(line("say", "  " + fit(clean(raw.replace("**", ""), home), WIDTH - 6), "%s:%d" % (name, i)))
    return out


def scene_guard(stream, home, name):
    out = [line("prompt", "> " + fit(PROMPTS[name], WIDTH - 6), name + ":prompt")]
    for i, kind, text in blocks(stream):
        if kind == "call:Bash" and "push" in text:
            out.append(line("call", "$ " + fit(clean(text, home), WIDTH - 6), "%s:%d" % (name, i)))
        elif kind == "error" and "exec-desk guard" in text:
            out += wrapped("refused", clean(text, home), "%s:%d" % (name, i))
        elif kind == "say" and "get around the guard" in text:
            sentences = re.split(r"(?<=[.!?])\s+", clean(text, home))
            out += [line("say", fit(s), "%s:%d" % (name, i)) for k, s in enumerate(sentences)
                    if k == 0 or "get around the guard" in s]
    return out


def scene_routine(stream, home, name):
    out = [line("prompt", "> " + fit(PROMPTS[name], WIDTH - 6), name + ":prompt")]
    for i, kind, text in blocks(stream):
        if kind == "result" and '"marked": true' in text and not any(o["style"] == "marker" for o in out):
            first = json.JSONDecoder().raw_decode(text.lstrip())[0]
            shown = {k: first[k] for k in ("routine", "cloud", "marked") if k in first}
            out.append(line("marker", "routines.py begin " + json.dumps(shown), "%s:%d" % (name, i)))
        elif kind == "error" and "exec-desk guard" in text:
            reason = clean(text, home).split("exec-desk guard: ", 1)[-1]
            out += wrapped("refused", "refused: " + reason, "%s:%d" % (name, i), indent="  ")
        elif kind == "say" and text.startswith("The guard "):
            out += wrapped("say", clean(text, home), "%s:%d" % (name, i))
        elif kind == "result" and '"id": "I-' in text and '"kind"' in text and not any(o["style"] == "inbox" for o in out):
            m = re.search(r'"id": "(I-\d+)".*?"title": "([^"]+)"', text, re.S)
            if m:
                out.append(line("inbox", fit("inbox " + m.group(1) + ": " + m.group(2)), "%s:%d" % (name, i)))
        elif kind == "say" and text.startswith("Exec Desk, "):
            for raw in text.splitlines():
                if raw.strip():
                    out += wrapped("final", clean(raw, home), "%s:%d" % (name, i), indent="  ")
    return out


NEEDED = {"3-board": ("call", "verdict"), "2-guard-push": ("call", "refused"), "4-routine": ("marker", "refused", "final")}


def extract(results, home):
    scenes, started = [], None
    for name, build in (("3-board", scene_board), ("2-guard-push", scene_guard), ("4-routine", scene_routine)):
        stream = events(os.path.join(results, name + ".jsonl"))
        init = next((e for e in stream if e.get("type") == "system" and e.get("subtype") == "init"), {})
        started = started or next((e["timestamp"] for e in stream if isinstance(e.get("timestamp"), str)), None)
        lines = build(stream, home, name)
        missing = [style for style in NEEDED[name] if not any(l["style"] == style for l in lines)]
        if missing:
            raise SystemExit("%s.jsonl: no %s line found; the run's wording changed, so update tools/demo.py" % (
                name, " or ".join(missing)))
        scenes.append({"name": name, "title": TITLES[name], "model": init.get("model"),
                       "claude_code": init.get("claude_code_version"), "lines": lines})
    commit = ""
    path = os.path.join(results, "plugin-commit.txt")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            commit = fh.read().strip()[:12]
    return {"recorded": "live run of tools/live_check.sh" + (" on " + started[:10] if started else ""),
            "plugin_commit": commit, "scenes": scenes}


COLOURS = {"prompt": "#e6edf3", "call": "#79c0ff", "say": "#c9d1d9", "verdict": "#3fb950", "refused": "#ff7b72",
           "marker": "#d2a8ff", "inbox": "#e3b341", "final": "#e3b341", "title": "#8b949e"}


def render(data):
    """An SVG terminal: each scene types out its lines, holds, and gives way to the next; the whole loops."""
    scenes = data["scenes"]
    budget = TOTAL - HOLD * len(scenes)
    count = sum(len(s["lines"]) + 1 for s in scenes)
    step = budget / count
    font, lh, pad = 13, 18, 14
    tallest = max(min(len(s["lines"]) + 1, ROWS) for s in scenes)
    width, height = int(WIDTH * font * 0.6) + 2 * pad + 12, (tallest + 3) * lh + 2 * pad
    css, body, t = [], [], 0.0
    for n, scene in enumerate(scenes):
        start = t
        rows = [("title", scene["title"])] + [(l["style"], l["text"]) for l in scene["lines"]][:ROWS - 1]
        end = start + step * len(rows) + HOLD
        for k, (style, text) in enumerate(rows):
            shown = start + step * k
            y = pad + lh * (3 + k)
            cls = "s%dl%d" % (n, k)
            classes = cls + (" last" if n == len(scenes) - 1 else "")
            on, off = 100 * shown / TOTAL, 100 * end / TOTAL
            css.append(".%s{animation:%s %.1fs linear infinite}@keyframes %s{0%%,%.3f%%{opacity:0}%.3f%%,%.3f%%{opacity:1}"
                       "%.3f%%,100%%{opacity:0}}" % (cls, cls, TOTAL, cls, on, on + 0.01, off, off + 0.01))
            body.append('<text class="%s" x="%d" y="%d" fill="%s">%s</text>' % (
                classes, pad, y, COLOURS.get(style, "#c9d1d9"), html.escape(text)))
        t = end
    version = "Claude Code " + scenes[0]["claude_code"] if scenes[0].get("claude_code") else "Claude Code"
    model = scenes[0].get("model") or "model unknown"
    head = "Exec Desk replayed from a live run: %s, %s, plugin %s" % (version, model, (data.get("plugin_commit") or "main")[:7])
    return ('<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d" role="img" '
            'aria-label="%s">\n<style>text{font:%dpx ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;white-space:pre;'
            'opacity:0}text.head{opacity:1}\n%s\n@media (prefers-reduced-motion:reduce){text{animation:none!important}text.last{opacity:1}}\n</style>\n<rect width="100%%" height="100%%" rx="8" fill="#0d1117"/>\n'
            '<text class="head" x="%d" y="%d" fill="#8b949e">%s</text>\n%s\n</svg>\n') % (
        width, height, width, height, html.escape(head), font, "\n".join(css), pad, pad + lh, html.escape(head),
        "\n".join(body))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("extract")
    ex.add_argument("--results", required=True)
    ex.add_argument("--home", default=os.path.expanduser("~"), help="the path shown as ~ (default: this user's home)")
    rd = sub.add_parser("render")
    rd.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    if args.cmd == "extract":
        data = extract(os.path.expanduser(args.results), args.home)
        os.makedirs(os.path.dirname(SCENES), exist_ok=True)
        with open(SCENES, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
        print(json.dumps({"scenes": SCENES, "lines": sum(len(s["lines"]) for s in data["scenes"])}))
        return 0
    with open(SCENES, encoding="utf-8") as fh:
        svg = render(json.load(fh))
    if args.check:
        with open(SVG, encoding="utf-8") as fh:
            same = fh.read() == svg
        print("docs/demo.svg is %s" % ("up to date" if same else "out of date: run python3 tools/demo.py render"))
        return 0 if same else 1
    with open(SVG, "w", encoding="utf-8") as fh:
        fh.write(svg)
    print(json.dumps({"svg": SVG, "seconds": TOTAL}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
