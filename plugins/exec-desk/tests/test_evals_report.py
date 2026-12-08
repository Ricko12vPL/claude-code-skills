"""The eval report and the release gate: one table from a run's JSON, and a hard stop when a case falls below its floor."""
import copy, json, os, subprocess, sys, tempfile, unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import evals_report  # noqa: E402

RUN = os.path.join(ROOT, "tests", "fixtures", "evals-2026-12-07.json")


def load():
    with open(RUN, encoding="utf-8") as fh:
        return json.load(fh)


class Table(unittest.TestCase):
    def test_every_case_has_a_row_with_both_arms_cost_and_time(self):
        rows = evals_report.rows(load())
        self.assertEqual(len(rows), 11)
        runway = next(r for r in rows if r["case"] == "runway-uses-the-calculator")
        self.assertEqual((runway["with"], runway["without"], runway["runs"]), (0.67, 0.67, 1))
        self.assertAlmostEqual(runway["cost"], 0.27, places=2)
        self.assertEqual(runway["seconds"], 25)

    def test_the_summary_matches_the_run_s_own_aggregates(self):
        summary = evals_report.summary(load())
        self.assertEqual((summary["with"], summary["without"], summary["delta"]), (0.74, 0.42, 0.33))
        self.assertEqual((summary["passed"], summary["cases"]), (5, 11))
        self.assertAlmostEqual(summary["cost"], 3.75, places=2)

    def test_the_markdown_table_is_what_results_md_shows(self):
        text = evals_report.markdown(load())
        self.assertIn("| `decision-is-logged` | 1.00 | 0.00 | +1.00 |", text)
        self.assertIn("| **Mean** | **0.74** | **0.42** | **+0.33** |", text)

    def test_several_runs_per_case_report_the_spread(self):
        run = load()
        case = run["cases"][0]
        case["arms"]["with"] = [dict(case["arms"]["with"][0], score=s) for s in (0.2, 0.6, 1.0)]
        row = evals_report.rows(run)[0]
        self.assertEqual((row["with"], row["runs"]), (0.6, 3))
        self.assertAlmostEqual(row["with_sd"], 0.4, places=2)
        self.assertIn("0.60 ± 0.40", evals_report.markdown(run))


class Snapshot(unittest.TestCase):
    def test_a_snapshot_keeps_the_scores_and_drops_prompts_and_local_paths(self):
        run = load()
        run["cases"][0]["promptMarkdown"] = "secret prompt"
        run["cases"][0]["arms"]["with"][0]["tracePath"] = "/private/tmp/x/trace.jsonl"
        run["suite"]["root"] = "/Users/someone/plugin"
        slim = evals_report.snapshot(run)
        text = json.dumps(slim)
        for gone in ("secret prompt", "/private/tmp", "/Users/someone"):
            self.assertNotIn(gone, text)
        self.assertEqual(evals_report.summary(slim), evals_report.summary(run))

    def test_the_committed_snapshot_passes_the_committed_floor(self):
        with open(os.path.join(ROOT, "evals", "floor.json"), encoding="utf-8") as fh:
            floor = json.load(fh)
        with open(os.path.join(ROOT, "docs", "results", "latest.json"), encoding="utf-8") as fh:
            latest = json.load(fh)
        self.assertEqual(evals_report.gate(latest, floor), [])
        self.assertEqual(set(floor["cases"]), {r["case"] for r in evals_report.rows(latest)})


class Gate(unittest.TestCase):
    def floors(self, **over):
        floor = {"tolerance": 0.05, "mean": 0.70, "cases": {r["case"]: r["with"] for r in evals_report.rows(load())}}
        floor.update(over)
        return floor

    def test_a_run_at_its_floor_passes(self):
        self.assertEqual(evals_report.gate(load(), self.floors()), [])

    def test_a_case_that_falls_below_its_floor_stops_the_release(self):
        run = load()
        case = next(c for c in run["cases"] if c["name"] == "decision-is-logged")
        case["arms"]["with"][0]["score"] = 0.5
        problems = evals_report.gate(run, self.floors())
        self.assertEqual(len(problems), 1)
        self.assertIn("decision-is-logged", problems[0])

    def test_a_lower_mean_a_missing_case_and_a_partial_run_each_stop_it(self):
        self.assertTrue(evals_report.gate(load(), self.floors(mean=0.9)))
        floors = self.floors()
        floors["cases"]["a-case-that-did-not-run"] = 0.5
        self.assertTrue(any("did not run" in p for p in evals_report.gate(load(), floors)))
        partial = load()
        partial["partial"] = True
        self.assertTrue(any("partial" in p for p in evals_report.gate(partial, self.floors())))

    def test_a_mean_on_the_threshold_is_not_lost_to_floating_point(self):
        self.assertLess(sum([0.7, 0.7, 0.7]) / 3, 0.7, "the raw float mean falls just below 0.70")
        run = load()
        cases = run["cases"][:3]
        for case in cases:
            case["arms"]["with"] = [dict(r, score=0.7) for r in case["arms"]["with"]]
        floors = {"tolerance": 0.0, "mean": 0.7, "cases": {c["name"]: 0.0 for c in cases}}
        self.assertEqual([p for p in evals_report.gate(dict(run, cases=cases), floors) if "mean" in p], [])

    def test_the_floor_is_compared_without_floating_point_noise_and_from_raw_scores(self):
        run = load()
        cases = run["cases"][:4]
        for case, score in zip(cases, (0.704, 0.704, 0.704, 0.69)):
            case["arms"]["with"] = [dict(r, score=score) for r in case["arms"]["with"]]
        names = {c["name"]: 0.0 for c in cases}
        self.assertEqual([p for p in evals_report.gate(dict(run, cases=cases), {"tolerance": 0.0, "mean": 0.7, "cases": names}) if "mean" in p], [])
        for case in cases:
            case["arms"]["with"] = [dict(r, score=0.7) for r in case["arms"]["with"]]
        self.assertEqual(evals_report.gate(dict(run, cases=cases), {"tolerance": 0.1, "mean": 0.8, "cases": {c["name"]: 0.8 for c in cases}}), [])

    def test_a_new_case_without_a_floor_does_not_move_the_mean_it_is_held_to(self):
        run = load()
        extra = json.loads(json.dumps(run["cases"][0]))
        extra["name"] = "a-new-and-hard-case"
        for arm in extra["arms"].values():
            for result in arm:
                result["score"] = 0.0
        run["cases"].append(extra)
        self.assertEqual(evals_report.gate(run, self.floors(mean=0.74)), [])

    def test_the_command_line_exits_one_on_a_regression(self):
        with tempfile.TemporaryDirectory() as d:
            floor = os.path.join(d, "floor.json")
            with open(floor, "w") as fh:
                json.dump(self.floors(mean=0.99), fh)
            done = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "evals_report.py"), "gate", RUN, "--floor", floor],
                                  capture_output=True, text=True)
            self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
            ok = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "evals_report.py"), "table", RUN],
                                capture_output=True, text=True)
            self.assertEqual(ok.returncode, 0, ok.stderr)
            self.assertIn("| Case |", ok.stdout)


def synthetic(scores_with, scores_without, cost=1.0, seconds=10):
    """A run of two cases; scores_with[k] are the with-plugin scores of run k for both cases."""
    cases = []
    for c in range(2):
        cases.append({"name": "case-%d" % c, "arms": {
            "with": [{"score": runs[c], "passed": runs[c] == 1.0, "costUsd": cost, "durationSeconds": seconds} for runs in scores_with],
            "without": [{"score": runs[c], "costUsd": cost, "durationSeconds": seconds} for runs in scores_without]}})
    return {"cases": cases, "costUsd": cost * 4 * len(scores_with), "durationSeconds": seconds * 3}


class Models(unittest.TestCase):
    """One row per model: the suite mean with and without the plugin, how much it moves between runs, and the cost."""

    def test_spread_is_taken_between_whole_runs(self):
        run = synthetic([(1.0, 0.5), (0.5, 0.5), (1.0, 1.0)], [(0.0, 0.5), (0.5, 0.5), (0.0, 0.0)])
        row = evals_report.model_row("claude-opus-5-5", run)
        self.assertEqual(row["runs"], (3, 3))
        self.assertAlmostEqual(row["with"], (0.75 + 0.5 + 1.0) / 3)
        self.assertAlmostEqual(row["with_sd"], evals_report.statistics.stdev([0.75, 0.5, 1.0]))
        self.assertAlmostEqual(row["without"], (0.25 + 0.5 + 0.0) / 3)
        self.assertAlmostEqual(row["delta"], row["with"] - row["without"])
        self.assertEqual(row["cases"], 2)

    def test_the_table_names_every_model_and_says_how_many_runs(self):
        text = evals_report.models_markdown([("opus", synthetic([(1.0, 1.0)] * 3, [(0.0, 0.0)] * 3)),
                                             ("haiku", synthetic([(0.5, 1.0)] * 3, [(0.5, 0.0)] * 3))])
        self.assertIn("| Model |", text)
        self.assertIn("| `opus` | 1.00 ± 0.00 | 0.00 ± 0.00 | +1.00 | 3 |", text)
        self.assertIn("square root", text)
        self.assertIn("`haiku`", text)
        self.assertIn("standard deviation of the suite mean between runs", text)

    def test_uneven_or_missing_runs_keep_the_summary_mean_and_drop_the_spread(self):
        run = synthetic([(1.0, 1.0)], [(0.0, 0.0)])
        run["cases"][0]["arms"]["with"] += [{"score": 0.0}, {"score": 0.0}]
        run["cases"][1]["arms"]["without"] = []
        row = evals_report.model_row("m", run)
        summary = evals_report.summary(run)
        self.assertAlmostEqual(row["with"], (1.0 / 3 + 1.0) / 2)
        self.assertAlmostEqual(row["with"], summary["with_raw"])
        self.assertAlmostEqual(row["without"], 0.0)
        self.assertIsNone(row["with_sd"])
        self.assertEqual(row["runs"], (1, 3))
        self.assertIn("| `m` | 0.67 ± - | 0.00 ± - | +0.67 | 1-3 |", evals_report.models_markdown([("m", run)]))
        cut = {"cases": [{"name": "a", "arms": {"with": [], "without": []}}], "partial": True}
        self.assertIn("cut short", evals_report.models_markdown([("m", cut)]))

    def test_the_command_line_takes_name_equals_file(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "opus.json")
            with open(path, "w") as fh:
                json.dump(synthetic([(1.0, 1.0)] * 2, [(0.0, 0.0)] * 2), fh)
            done = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "evals_report.py"), "models", "opus=" + path],
                                  capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn("`opus`", done.stdout)


if __name__ == "__main__":
    unittest.main()
