#!/usr/bin/env python3
"""The eval results as one table, and the release gate.

  python3 tools/evals_report.py table <run.json>                  markdown: each case with and without the plugin,
                                                                  the difference, cost and time, then the means
  python3 tools/evals_report.py snapshot <run.json> --out docs/results/latest.json
                                                                  the scores, cost and time to keep in the repository
  python3 tools/evals_report.py gate <run.json> --floor evals/floor.json
                                                                  exit 1 when a case or the mean falls below its floor
  python3 tools/evals_report.py models opus=<run.json> sonnet=<run.json> ...
                                                                  one row per model: the suite mean with and without the
                                                                  plugin, its spread between whole runs, cost and time

<run.json> is what `claude plugin eval --json` writes (tools/live_check.sh keeps it as results/evals.json). With more than
one run per case the table shows the mean and the standard deviation. The floor file holds the lowest score each case
may have, the lowest mean, and a tolerance for noise: {"tolerance": 0.05, "mean": 0.7, "cases": {"<case>": 1.0, ...}}.
A case in the floor that did not run, or a run cut short, also fails the gate. Standard library only.
"""
import argparse, json, statistics, sys


def _mean(values):
    return statistics.fmean(values) if values else 0.0


def _sd(values):
    return statistics.stdev(values) if len(values) > 1 else 0.0


def rows(run):
    """One row per case: mean score with and without the plugin, their spread, runs, cost of both arms, time with."""
    out = []
    for case in run.get("cases", []):
        arms = case.get("arms", {})
        with_scores = [r.get("score", 0.0) for r in arms.get("with", [])]
        without_scores = [r.get("score", 0.0) for r in arms.get("without", [])]
        runs = [r for arm in arms.values() for r in arm]
        out.append({
            "case": case["name"],
            "with": round(_mean(with_scores), 2), "with_sd": round(_sd(with_scores), 2),
            "without": round(_mean(without_scores), 2) if without_scores else None,
            "runs": len(with_scores),
            "passed": sum(1 for r in arms.get("with", []) if r.get("passed")),
            "cost": round(sum(r.get("costUsd") or 0.0 for r in runs), 2),
            "seconds": round(_mean([r.get("durationSeconds") or 0 for r in arms.get("with", [])])),
            "errors": sum(1 for r in runs if r.get("error")),
        })
    return out


def summary(run):
    """Means over cases, taken from the unrounded scores so they match the run's own aggregates."""
    table = rows(run)
    per_case = [([r.get("score", 0.0) for r in c.get("arms", {}).get("with", [])],
                 [r.get("score", 0.0) for r in c.get("arms", {}).get("without", [])]) for c in run.get("cases", [])]
    with_raw = _mean([_mean(w) for w, _ in per_case])
    paired = [_mean(wo) for _, wo in per_case if wo]
    without_raw = _mean(paired) if paired else None
    return {"cases": len(table), "passed": sum(1 for r in table if r["runs"] and r["passed"] == r["runs"]),
            "with": round(with_raw, 2), "without": round(without_raw, 2) if without_raw is not None else None,
            "delta": round(with_raw - without_raw, 2) if without_raw is not None else None,
            "cost": round(run.get("costUsd") or 0.0, 2), "seconds": run.get("durationSeconds"),
            "partial": bool(run.get("partial"))}


def _score(value, sd, runs):
    return "%.2f ± %.2f" % (value, sd) if runs > 1 else "%.2f" % value


def markdown(run):
    table, total = rows(run), summary(run)
    lines = ["| Case | With | Without | Difference | Cost of both | Time with |", "|---|---|---|---|---|---|"]
    for r in table:
        without = "%.2f" % r["without"] if r["without"] is not None else "-"
        delta = "%+.2f" % (r["with"] - r["without"]) if r["without"] is not None else "-"
        lines.append("| `%s` | %s | %s | %s | %.2f USD | %d s |" % (r["case"], _score(r["with"], r["with_sd"], r["runs"]),
                                                                  without, delta, r["cost"], r["seconds"]))
    without = "%.2f" % total["without"] if total["without"] is not None else "-"
    delta = "%+.2f" % total["delta"] if total["delta"] is not None else "-"
    lines.append("| **Mean** | **%.2f** | **%s** | **%s** | | |" % (total["with"], without, delta))
    lines.append("")
    lines.append("%d of %d cases passed every grader in every run. Whole run: %.2f USD, %s s%s." % (
        total["passed"], total["cases"], total["cost"], total["seconds"], ", cut short" if total["partial"] else ""))
    return "\n".join(lines) + "\n"


def model_row(name, run):
    """The suite mean of each whole run (run k of every case), then their mean and standard deviation: how much the
    result moves from one run of the suite to the next, which is what a reader comparing models needs to know."""
    def per_run(arm):
        scores = [[r.get("score", 0.0) for r in c.get("arms", {}).get(arm, [])] for c in run.get("cases", [])]
        runs = min((len(s) for s in scores), default=0)
        return [_mean([s[k] for s in scores]) for k in range(runs)]
    with_runs, without_runs = per_run("with"), per_run("without")
    total = summary(run)
    return {"model": name, "cases": total["cases"], "runs": len(with_runs),
            "with": _mean(with_runs), "with_sd": _sd(with_runs),
            "without": _mean(without_runs) if without_runs else None, "without_sd": _sd(without_runs),
            "delta": _mean(with_runs) - _mean(without_runs) if without_runs else None,
            "passed": total["passed"], "cost": total["cost"], "seconds": total["seconds"], "partial": total["partial"]}


def models_markdown(named_runs):
    lines = ["| Model | With | Without | Difference | Runs | Cases passed every run | Cost | Time |",
             "|---|---|---|---|---|---|---|---|"]
    for name, run in named_runs:
        r = model_row(name, run)
        without = "%.2f ± %.2f" % (r["without"], r["without_sd"]) if r["without"] is not None else "-"
        delta = "%+.2f" % r["delta"] if r["delta"] is not None else "-"
        lines.append("| `%s` | %.2f ± %.2f | %s | %s | %d | %d of %d | %.2f USD | %s s%s |" % (
            r["model"], r["with"], r["with_sd"], without, delta, r["runs"], r["passed"], r["cases"], r["cost"],
            r["seconds"], ", cut short" if r["partial"] else ""))
    lines += ["", "± is the standard deviation of the suite mean between whole runs of the suite, so it shows how far "
              "one run can move the result; with fewer than two runs it is 0."]
    return "\n".join(lines) + "\n"


def snapshot(run):
    """What is kept in the repository from a run: scores, cost and time; no prompts, transcripts or local paths."""
    keep_run = ("schemaVersion", "claudeVersion", "startedAt", "durationSeconds", "costUsd", "partial", "aggregates")
    keep = ("score", "passed", "turns", "costUsd", "judgeCostUsd", "durationSeconds", "error")
    out = {k: run[k] for k in keep_run if k in run}
    out["suite"] = {k: run.get("suite", {}).get(k) for k in ("ablation", "modelOverride", "concurrency")}
    out["cases"] = [{"name": c["name"], "aggregates": c.get("aggregates", {}),
                     "arms": {arm: [{k: r.get(k) for k in keep} for r in runs] for arm, runs in c.get("arms", {}).items()}}
                    for c in run.get("cases", [])]
    return out


def gate(run, floor):
    """Why this run may not be released, or [] when it may."""
    problems, tolerance = [], float(floor.get("tolerance", 0.0))
    if run.get("partial"):
        problems.append("the run is partial: it stopped before every case ran")
    # Scores are compared unrounded, and a score counts as below its floor only by more than floating-point noise:
    # 0.7 against a floor of 0.8 with a tolerance of 0.1 passes, though 0.8 - 0.1 is 0.7000000000000001.
    below = lambda score, lowest: score < lowest - tolerance - 1e-9
    raw = {c["name"]: [r.get("score", 0.0) for r in c.get("arms", {}).get("with", [])] for c in run.get("cases", [])}
    for case, lowest in sorted(floor.get("cases", {}).items()):
        if not raw.get(case):
            problems.append("%s did not run" % case)
        elif below(_mean(raw[case]), lowest):
            problems.append("%s scored %.2f, below its floor %.2f" % (case, _mean(raw[case]), lowest))
    # The mean is taken over the cases that have a floor, so a new case, which has none until a run sets it, can
    # neither fail the release nor hide a fall in the old ones.
    held = [_mean(raw[case]) for case in floor.get("cases", {}) if raw.get(case)]
    mean = _mean(held) if held else _mean([_mean(s) for s in raw.values() if s] or [0.0])
    if "mean" in floor and below(mean, float(floor["mean"])):
        problems.append("the mean of the cases with a floor scored %.2f, below its floor %.2f" % (mean, float(floor["mean"])))
    return problems


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    sub = ap.add_subparsers(dest="command", required=True)
    t = sub.add_parser("table", allow_abbrev=False)
    t.add_argument("run")
    s = sub.add_parser("snapshot", allow_abbrev=False)
    s.add_argument("run")
    s.add_argument("--out", required=True)
    g = sub.add_parser("gate", allow_abbrev=False)
    g.add_argument("run")
    g.add_argument("--floor", required=True)
    m = sub.add_parser("models", allow_abbrev=False)
    m.add_argument("runs", nargs="+", metavar="NAME=RUN.json")
    args = ap.parse_args(argv)
    if args.command == "models":
        named = []
        for item in args.runs:
            name, sep, path = item.partition("=")
            if not sep or not name or not path:
                ap.error("give each run as NAME=RUN.json, not %r" % item)
            with open(path, encoding="utf-8") as fh:
                named.append((name, json.load(fh)))
        sys.stdout.write(models_markdown(named))
        return 0
    with open(args.run, encoding="utf-8") as fh:
        run = json.load(fh)
    if args.command == "table":
        sys.stdout.write(markdown(run))
        return 0
    if args.command == "snapshot":
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(snapshot(run), fh, indent=1)
            fh.write("\n")
        return 0
    with open(args.floor, encoding="utf-8") as fh:
        floor = json.load(fh)
    problems = gate(run, floor)
    for problem in problems:
        print("gate: " + problem)
    if not problems:
        print("gate: every case at or above its floor")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
