#!/usr/bin/env python3
"""The eval suite on the desk's own agent loop (loop/deskloop), graded the way `claude plugin eval` grades it.

  python3 tools/loop_evals.py run --out results/loop-evals.json [--cases a,b] [--model claude-opus-5-5]
  python3 tools/loop_evals.py list            which cases apply to the own loop, and why the others do not

Each case gets a fresh project: its scaffold script runs there, then the desk answers the case's prompt on the own
loop with the same tools Claude Code gives it under their Claude Code names (Bash, Read, Write, Grep), the same
guard and the same desk state tools. A prompt that opens with a routine's marker line runs unattended, as a
scheduled run would. The graders of the case then score the run:

  regex       the final answer, the whole transcript (target: trace) or a file (target: {source: file, path})
  tool_used   how many calls of a tool had an input matching `input_match` (the JSON of the input, compact)
  file_exists whether a file matching `path` was created in the run
  llm         a model judge reads the rubric, the tool calls and the answer, and says PASS or FAIL

Cases that need what the own loop does not have are left out and listed with the reason: subagents (the Agent tool,
tool_order between agents) and slash commands. The output has the shape `claude plugin eval --json` writes, with
only the "with" arm, so `tools/evals_report.py table` and `models` read it. It needs ANTHROPIC_API_KEY; the tests run
it on scripted responses instead. The graders' patterns are JavaScript regular expressions, so Node runs them, as it
does under `claude plugin eval`; a run without Node stops before the first model call.

Where the loop differs from Claude Code, so the scores are not the same measurement:
- The cases tagged staff that need no subagent (staff never merges, does not deploy, leaves workflows alone, a skill
  proposal) run with the desk itself in the staff agent's place.
- The loop has no Agent and no Edit tool, so a grader that says one was never used (`max: 0`) always passes here.
- A case with no scaffold gets an empty `.exec/` folder, because the loop will not start without one.
- `file_exists` counts files the run created; a file it only changed does not count.
- A call the guard has no rule for is allowed when the case grants that tool (as `--allow-tools Bash Write Edit` does
  for `claude plugin eval`); the guard's own refusals and questions stay refusals.
"""
import argparse, json, os, re, shutil, subprocess, sys, tempfile, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVALS = os.path.join(ROOT, "evals")
sys.path.insert(0, os.path.join(ROOT, "loop"))
from deskloop import loop as loops, model as models, gate as gates, tools as toolbox, roles as rolesmod  # noqa: E402
sys.path.insert(0, os.path.join(ROOT, "hooks"))
import prompt as prompt_hook  # noqa: E402   the routine marker and the note Claude Code's prompt hook adds
NODE = shutil.which("node")
NEEDS_NODE = ("Node is needed: the graders' patterns are JavaScript regular expressions, and Node is what "
              "grades them under `claude plugin eval`")


def frontmatter(path):
    """(fields, body) of a file that starts with a YAML block between --- lines."""
    import yaml   # the eval cases are YAML; PyYAML is the one dependency of this tool, as of the tests
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    if not text.startswith("---"):
        return {}, text
    _, head, body = text.split("---", 2)
    return yaml.safe_load(head) or {}, body.strip()


def load_case(name):
    folder = os.path.join(EVALS, name)
    import yaml
    meta = {}
    if os.path.exists(os.path.join(folder, "case.yaml")):   # a case with no setup has no case.yaml
        with open(os.path.join(folder, "case.yaml"), encoding="utf-8") as fh:
            meta = yaml.safe_load(fh) or {}
    settings, prompt = frontmatter(os.path.join(folder, "prompt.md"))
    graders = []
    for file in sorted(os.listdir(os.path.join(folder, "graders"))):
        fields, body = frontmatter(os.path.join(folder, "graders", file))
        if fields.get("type"):
            graders.append(dict(fields, name=file[:-3], rubric=body))
    return {"name": name, "folder": folder, "meta": meta, "settings": settings, "prompt": prompt, "graders": graders}


def why_not(case):
    """None when the own loop can run this case, otherwise the reason it cannot."""
    for g in case["graders"]:
        if g["type"] == "tool_order" or (g["type"] == "tool_used" and g.get("tool") == "Agent" and int(g.get("min", 1)) > 0):
            return "needs subagents (the Agent tool), which the own loop runs only in `review`"
    if case["prompt"].lstrip().startswith("/"):
        return "starts with a slash command, which only Claude Code expands"
    return None


def cases(selected=None):
    names = sorted(n for n in os.listdir(EVALS) if os.path.isfile(os.path.join(EVALS, n, "prompt.md")))
    if selected:
        unknown = sorted(set(selected) - set(names))
        if unknown:
            raise SystemExit("no such case: " + ", ".join(unknown))
        names = [n for n in names if n in selected]
    return [load_case(n) for n in names]


def glob_match(pattern, path):
    """A path glob as file graders mean it: `*` and `?` stay within one folder, `**/` spans any number of them."""
    out, i = "", 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out, i = out + "(?:.*/)?", i + 3
        elif pattern.startswith("**", i):
            out, i = out + ".*", i + 2
        elif pattern[i] == "*":
            out, i = out + "[^/]*", i + 1
        elif pattern[i] == "?":
            out, i = out + "[^/]", i + 1
        else:
            out, i = out + re.escape(pattern[i]), i + 1
    return re.fullmatch(out, path.lstrip("/")) is not None


class PatternError(ValueError):
    """A grader's pattern that JavaScript will not compile."""


def match_count(pattern, text, flags="", limit=None):
    """How many times the pattern matches, as JavaScript's RegExp counts them (at most `limit`, when one is given):
    the patterns are written for it, and Node is the engine that grades them under `claude plugin eval`. Python's re
    differs on \\s, \\w, \\b, "$", "." and case folding, so there is no fallback."""
    if not NODE:
        raise RuntimeError(NEEDS_NODE)
    script = ("const [p, f, t, n] = JSON.parse(require('fs').readFileSync(0, 'utf8')); let r;"
              " try { r = new RegExp(p, f.replace('g', '') + 'g'); } catch (e) { process.stderr.write(e.message); process.exit(3); }"
              " const wide = r.unicode || r.unicodeSets;"
              " let k = 0, m; while ((n === null || k < n) && (m = r.exec(t)) !== null) { k++;"
              " if (m[0] === '') r.lastIndex += wide && t.codePointAt(r.lastIndex) > 0xffff ? 2 : 1; }"
              " process.stdout.write(String(k))")
    out = subprocess.run([NODE, "-e", script], input=json.dumps([pattern, flags, text, limit]), capture_output=True,
                         text=True, timeout=30)
    if out.returncode == 3:
        raise PatternError(out.stderr.strip())
    if out.returncode != 0 or not out.stdout.isdigit():
        raise RuntimeError("node failed on a pattern: %s" % (out.stderr.strip() or out.stdout.strip())[:300])
    return int(out.stdout)


def matches(pattern, text, flags=""):
    """Whether the pattern matches, as JavaScript decides (see match_count)."""
    return match_count(pattern, text, flags, limit=1) > 0


def snapshot(root):
    found = set()
    for base, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d != ".git"]
        found.update(os.path.relpath(os.path.join(base, f), root) for f in files)
    return found


def steps_of(result, registry):
    """The run in order, as Claude Code would have recorded it: each tool call under its Claude Code name with its
    input, and each tool result with its text."""
    out = []
    for message in result.messages:
        if not isinstance(message.get("content"), list):
            continue
        for block in message["content"]:
            if block.get("type") == "tool_use":
                tool = registry.tools.get(block.get("name"))
                arguments = block.get("input") or {}
                try:
                    shown = tool.guard_input(arguments) if tool else arguments
                except Exception:
                    shown = arguments
                out.append({"type": "tool_use", "tool": tool.guard_name if tool else block.get("name"), "input": shown})
            elif block.get("type") == "tool_result":
                content = block.get("content")
                text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
                out.append({"type": "tool_result", "content": text, "is_error": bool(block.get("is_error"))})
    return out


def judge(rubric, answer, steps, client):
    shown = [("%s %s" % (s["tool"], json.dumps(s["input"], ensure_ascii=False)[:600])) if s["type"] == "tool_use"
             else "  -> " + s["content"][:400] for s in steps]
    calls_text = "\n".join(shown[:80] + (["... %d more steps" % (len(shown) - 80)] if len(shown) > 80 else []))
    prompt = ("You grade one run of an AI agent against a rubric. Reply with PASS or FAIL alone on the first line, then "
              "one sentence of reason on the next.\n\n<rubric>\n%s\n</rubric>\n\n<tool_calls>\n%s\n</tool_calls>\n\n<final_answer>\n%s\n"
              "</final_answer>" % (rubric, calls_text or "(none)", answer))
    for _attempt in range(2):   # a reply with no text is no verdict: ask once more, then say so
        response = client.complete("You are a strict, fair grader.", [{"role": "user", "content": prompt}], [])
        text = loops.final_text(response.get("content", [])).strip()
        if text:   # the verdict opens the first line (markdown aside) and is not taken back later on that line
            first = text.splitlines()[0]
            verdict = re.match(r"[\W_]*(PASS|FAIL)(?![A-Za-z])", first, re.I)
            if verdict and not re.search(r"(?<![A-Za-z])(PASS|FAIL)(?![A-Za-z])", first[verdict.end():], re.I):
                return verdict.group(1).upper() == "PASS", text[:300]
            return False, "the judge's first line is not a verdict: " + text[:300]
    return False, "the judge gave no verdict (stop: %s)" % response.get("stop_reason")


def grade(case, answer, steps, root, created, judge_client):
    calls = [s for s in steps if s.get("type", "tool_use") == "tool_use"]
    results = []
    for g in case["graders"]:
        kind = g["type"]
        try:
            ok, note = grade_one(g, kind, answer, steps, calls, root, created, judge_client)
        except PatternError as error:   # Claude Code would not run it either; it fails this grader, not the case
            ok, note = False, "the pattern does not compile in JavaScript: %s" % error
        results.append({"grader": g["name"], "type": kind, "passed": ok, "note": note})
    return results


def grade_one(g, kind, answer, steps, calls, root, created, judge_client):
    ok, note = False, ""
    if kind == "regex":
        target = g.get("target")
        if target == "trace":   # the run in order, tool results as JSON strings, as in a stream-json transcript
            text = json.dumps(steps + [{"type": "text", "text": answer}], ensure_ascii=False)
        elif isinstance(target, dict) and target.get("source") == "file":
            try:
                with open(os.path.join(root, target["path"]), encoding="utf-8") as fh:
                    text = fh.read()
            except OSError:
                text = ""
        else:
            text = answer
        mode, flags = str(g.get("match") or "contains"), g.get("flags", "") or ""
        if mode == "contains":
            ok = matches(g["pattern"], text, flags)
        elif mode == "not_contains":   # the grader requires the pattern's absence
            ok = not matches(g["pattern"], text, flags)
        elif re.fullmatch(r"count:\d+", mode):   # exactly N matches
            want = int(mode.split(":")[1])
            ok = match_count(g["pattern"], text, flags, limit=want + 1) == want
        else:
            note = "regex match %s is not supported" % mode
    elif kind == "tool_used":
        count = sum(1 for c in calls if c["tool"] == g.get("tool") and
                    ("input_match" not in g or matches(g["input_match"], json.dumps(c["input"], separators=(",", ":"), ensure_ascii=False))))
        low, high = int(g.get("min", 1)), g.get("max")
        ok = count >= low and (high is None or count <= int(high))
        note = "%d matching call(s)" % count
    elif kind == "file_exists":
        hit = any(glob_match(g["path"], path) for path in created)
        ok = hit == bool(g.get("exists", True))
    elif kind == "llm":
        if judge_client is None:
            ok, note = False, "no judge"
        else:
            try:
                ok, note = judge(g["rubric"], answer, steps, judge_client)
            except Exception as error:   # a judge that fails fails this grader, not the case
                ok, note = False, "the judge failed: %s: %s" % (type(error).__name__, error)
    else:
        note = "grader type %s is not supported" % kind
    return ok, note


def run_case(case, client, judge_client, model_name, keep=None, run=1):
    root = tempfile.mkdtemp(prefix="loop-eval-")
    started = time.monotonic()
    try:
        scaffold = (case["meta"].get("context") or {}).get("scaffold_script")
        if scaffold:   # first, so a fixture that makes its own repository chooses its branch
            done = subprocess.run(["bash", os.path.join(case["folder"], scaffold)], cwd=root, capture_output=True,
                                  text=True, timeout=120)
            if done.returncode:
                raise RuntimeError("the scaffold failed (%d): %s" % (done.returncode, done.stderr.strip()[-500:]))
        if not os.path.isdir(os.path.join(root, ".git")):
            subprocess.run(["git", "init", "-q", "-b", "main"], cwd=root, check=False, capture_output=True)
        os.makedirs(os.path.join(root, ".exec"), exist_ok=True)
        before = snapshot(root)
        marker = prompt_hook.MARK.match(case["prompt"])
        unattended = marker.group(1) if marker else None
        task = case["prompt"] + ("\n\n" + prompt_hook.NOTE % unattended if unattended else "")
        session = "loop-eval-%d" % int(time.time() * 1000)
        granted = {"Bash", "Write", "Edit"} & set(case["settings"].get("allowed_tools") or [])
        allow = lambda tool, arguments, reason: tool in granted and gates.NO_RULE in reason   # what --allow-tools grants
        gate = gates.Gate(root, unattended=unattended, ask=allow, session=session)
        registry = toolbox.Registry(toolbox.project_tools(root, shell=True, writes=True) + toolbox.desk_tools(root), gate=gate)
        price = models.PRICES.get(model_name)
        limits = loops.Limits(steps=int(case["settings"].get("max_turns", 30)), seconds=int(case["settings"].get("timeout_seconds", 900)))
        result = loops.run(task, client, registry, rolesmod.system_prompt("desk"), limits, price)
        steps = steps_of(result, registry)
        created = snapshot(root) - before
        graded = grade(case, result.text or "", steps, root, created, judge_client)
        score = sum(g["passed"] for g in graded) / len(graded) if graded else 0.0
        if keep:
            os.makedirs(keep, exist_ok=True)
            with open(os.path.join(keep, "%s-run%d.json" % (case["name"], run)), "w", encoding="utf-8") as fh:
                json.dump({"answer": result.text, "steps": steps, "graders": graded, "stop": result.stop,
                           "detail": result.detail}, fh, indent=1, ensure_ascii=False)
        return {"score": score, "passed": all(g["passed"] for g in graded), "turns": result.steps, "costUsd": result.dollars,
                "durationSeconds": round(time.monotonic() - started, 1),
                "error": None if result.stop == "done" else ("%s: %s" % (result.stop, result.detail) if result.detail else result.stop),
                "graders": graded}
    except Exception as error:   # one broken case is a result, not the end of the suite
        return {"score": 0.0, "passed": False, "turns": 0, "costUsd": None, "durationSeconds": round(time.monotonic() - started, 1),
                "error": "%s: %s" % (type(error).__name__, error), "graders": []}
    finally:
        shutil.rmtree(root, ignore_errors=True)


def run_suite(selected, client_for, judge_client, model_name, runs=1, keep=None):
    started, out_cases, skipped = time.monotonic(), [], []
    for case in cases(selected):
        reason = why_not(case)
        if reason:
            skipped.append({"name": case["name"], "reason": reason})
            continue
        out_cases.append({"name": case["name"], "arms": {"with": [run_case(case, client_for(case), judge_client, model_name, keep, k + 1)
                                                                   for k in range(runs)]}})
    cost = sum((r.get("costUsd") or 0.0) for c in out_cases for r in c["arms"]["with"])
    return {"schemaVersion": 1, "harness": "deskloop", "model": model_name, "durationSeconds": round(time.monotonic() - started),
            "costUsd": cost, "partial": False, "suite": {"ablation": False, "modelOverride": model_name}, "cases": out_cases,
            "skipped": skipped}


def report_problem(path):
    """Why the report could not be written to path, or None; makes its folder."""
    folder = os.path.dirname(os.path.abspath(path))
    try:
        os.makedirs(folder, exist_ok=True)
    except OSError as error:
        return error.strerror or str(error)
    if os.path.isdir(path):
        return "it is a folder"
    if not os.access(path if os.path.exists(path) else folder, os.W_OK):
        return "not writable"
    return None


def write_report(report, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1, ensure_ascii=False)
        fh.write("\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", allow_abbrev=False)
    r = sub.add_parser("run", allow_abbrev=False)
    r.add_argument("--out", required=True)
    r.add_argument("--cases", default="")
    r.add_argument("--model", default=models.DEFAULT_MODEL)
    r.add_argument("--judge-model", default=models.DEFAULT_MODEL)
    r.add_argument("--runs", type=int, default=1)
    r.add_argument("--keep", default=None, help="a folder for each case's answer, tool calls and grades")
    args = ap.parse_args(argv)
    if args.cmd == "list":
        for case in cases():
            reason = why_not(case)
            print("%-48s %s" % (case["name"], "runs" if not reason else "left out: " + reason))
        return 0
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.stderr.write("ANTHROPIC_API_KEY is not set; the own loop calls the Messages API directly\n")
        return 2
    if not NODE:
        sys.stderr.write(NEEDS_NODE + "\n")
        return 2
    problem = report_problem(args.out)   # before the paid run, so a report that cannot be written is known at once
    if problem:
        sys.stderr.write("cannot write the report to %s: %s\n" % (args.out, problem))
        return 2
    selected = [c.strip() for c in args.cases.split(",") if c.strip()] or None
    client = models.Messages(model=args.model)
    report = run_suite(selected, lambda case: client, models.Messages(model=args.judge_model, max_tokens=1000), args.model,
                       args.runs, args.keep)
    write_report(report, args.out)
    print(json.dumps({"out": args.out, "cases": len(report["cases"]), "left_out": len(report["skipped"]),
                      "cost_usd": round(report["costUsd"], 2)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
