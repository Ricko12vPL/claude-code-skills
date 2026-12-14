import json, os, subprocess, sys, tempfile, unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(ROOT, "skills", "exec-desk", "scripts")
sys.path.insert(0, os.path.join(ROOT, "hooks"))
sys.path.insert(0, SCRIPTS)
import memo, observe, trace  # noqa: E402

GOOD = """ROLE: CFO
POSITION: Raise the team plan to 49 and keep the solo plan unchanged.
CONFIDENCE: 0.65
EXPECTED OUTCOME: Net revenue per account up at least 10 percent by 2027-02-01.
REVERSIBLE: yes, prices can be restored in one release
REASONS:
- Team accounts churn at half the rate of solo accounts [billing export, 2026-11]
- Break-even moves from 500 to 420 accounts [finance.py breakeven]
RISKS:
- Upgrade friction | early warning: trial-to-paid falls below 3 percent
DATA MISSING:
- Competitor price list, from sales
WHAT WOULD CHANGE MY MIND:
- Churn on the team plan rising above 4 percent a month
"""

NONE = """ROLE: CTO
POSITION: none
CONFIDENCE: n/a
EXPECTED OUTCOME: n/a
REVERSIBLE: n/a
REASONS:
RISKS:
DATA MISSING:
- Error rates for the last 30 days, from the monitoring owner
WHAT WOULD CHANGE MY MIND:
"""

BOARD = GOOD.replace("ROLE: CFO", "ROLE: Board") + "\nVERDICT: PASS WITH CONDITIONS\n- Trial-to-paid stays at or above 3 percent through 2027-01-15\n"


class Validate(unittest.TestCase):
    def test_a_complete_memo_passes(self):
        self.assertEqual(memo.validate(GOOD), [])
        parsed = memo.parse(GOOD)
        self.assertEqual((parsed["ROLE"], parsed["CONFIDENCE"], len(parsed["REASONS"])), ("CFO", "0.65", 2))

    def test_a_fenced_memo_with_a_preamble_passes(self):
        self.assertEqual(memo.validate("Here is my memo.\n\n```\n" + GOOD + "```\n"), [])

    def test_missing_section_is_named(self):
        self.assertEqual(memo.validate(GOOD.replace("RISKS:\n- Upgrade friction | early warning: trial-to-paid falls below 3 percent\n", "")),
                         ["missing section: RISKS"])

    def test_confidence_must_be_a_probability(self):
        for bad in ("1.4", "high", "65%"):
            self.assertEqual(memo.validate(GOOD.replace("CONFIDENCE: 0.65", "CONFIDENCE: " + bad)),
                             ["CONFIDENCE must be a number from 0 to 1"], bad)

    def test_reversible_must_say_yes_or_no(self):
        self.assertEqual(memo.validate(GOOD.replace("REVERSIBLE: yes,", "REVERSIBLE: probably,")),
                         ["REVERSIBLE must start with yes or no"])

    def test_every_reason_carries_a_source(self):
        self.assertEqual(memo.validate(GOOD.replace(" [finance.py breakeven]", "")), ["reason 2 has no [source]"])

    def test_limits_on_reasons_and_risks(self):
        many = GOOD.replace("RISKS:\n", "- r3 [a]\n- r4 [a]\n- r5 [a]\n- r6 [a]\nRISKS:\n- one\n- two\n- three\n")
        self.assertEqual(memo.validate(many), ["at most 5 reasons, found 6", "at most 3 risks, found 4"])

    def test_no_position_is_valid_only_with_missing_data(self):
        self.assertEqual(memo.validate(NONE), [])
        self.assertEqual(memo.validate(NONE.replace("- Error rates for the last 30 days, from the monitoring owner\n", "")),
                         ["POSITION none needs at least one DATA MISSING item"])

    def test_empty_text(self):
        self.assertEqual(memo.validate(""), ["empty memo"])
        self.assertEqual(memo.validate(None), ["empty memo"])

    def test_board_needs_exactly_one_verdict(self):
        self.assertEqual(memo.validate(BOARD, kind="board"), [])
        self.assertEqual(memo.validate(GOOD, kind="board"), ["missing VERDICT line"])
        self.assertEqual(memo.validate(BOARD + "VERDICT: PASS\n", kind="board"), ["more than one VERDICT line"])
        self.assertEqual(memo.validate(BOARD.replace("PASS WITH CONDITIONS", "MAYBE"), kind="board"),
                         ["VERDICT must be PASS, PASS WITH CONDITIONS or BLOCK"])

    def test_conditions_and_blocks_must_say_something(self):
        bare = BOARD.split("VERDICT:")[0]
        self.assertEqual(memo.validate(bare + "VERDICT: PASS WITH CONDITIONS\n", kind="board"),
                         ["PASS WITH CONDITIONS must list at least one condition"])
        self.assertEqual(memo.validate(bare + "VERDICT: BLOCK\n", kind="board"),
                         ["BLOCK must say what evidence would lift it"])
        self.assertEqual(memo.validate(bare + "VERDICT: PASS\n", kind="board"), [])

    def test_cli(self):
        script = os.path.join(SCRIPTS, "memo.py")
        ok = subprocess.run([sys.executable, script, "validate", "-"], input=GOOD, capture_output=True, text=True)
        self.assertEqual((ok.returncode, json.loads(ok.stdout)["ok"]), (0, True))
        bad = subprocess.run([sys.executable, script, "validate", "--kind", "board", "-"], input=GOOD, capture_output=True, text=True)
        self.assertEqual((bad.returncode, json.loads(bad.stdout)["errors"]), (1, ["missing VERDICT line"]))


REVIEW = """REVIEW OF: paper/draft.md
VENUE: NeurIPS 2027 main track
SUMMARY: The paper claims that pooling seeds halves the calibration error of a volatility forecaster.
CLAIMS:
- Calibration error halves | Table 2, results/run.csv | partly
- Gains hold out of sample | Section 5 | not checkable
STRENGTHS:
- Clear ablation of the pooling step [Table 3]
WEAKNESSES:
- Hyperparameters chosen on the test period [Section 4.2]
QUESTIONS FOR THE AUTHORS:
- How many configurations were tried before the one reported?
REQUIRED BEFORE SUBMISSION:
- Report the spread over at least five seeds
SCORES: soundness 2, presentation 3, contribution 3, overall 5, confidence 4
RECOMMENDATION: borderline
"""

POST = """POST: 2027-01-12-calibration in .exec/drafts/posts/2027-01-12-calibration
CHANNELS: substack, x
IDEA: Pooling seeds made the calibration error fall, and here is why it is not the whole story.
SOURCES:
- error fell from 0.12 to 0.07 | results/run.csv line 4
LEFT OUT: the paper's title, under the embargo
CHECKS: {"ok": true}
NOT DONE: nothing
FOR THE OPERATOR: read x.md first; nothing was published
"""


class Reports(unittest.TestCase):
    def test_a_complete_review_passes(self):
        self.assertEqual(memo.validate(REVIEW, "review"), [])

    def test_a_review_needs_verdicts_locations_scores_and_a_recommendation(self):
        bad = REVIEW.replace("| partly", "| maybe").replace(" [Section 4.2]", "").replace("overall 5", "overall 12")
        bad = bad.replace("RECOMMENDATION: borderline", "RECOMMENDATION: great paper")
        errors = memo.validate(bad, "review")
        for needle in ("claim 1", "weaknesses item 1 has no [location]", "overall must be a whole number from 1 to 10", "RECOMMENDATION"):
            self.assertTrue(any(needle in e for e in errors), (needle, errors))
        self.assertIn("missing section: SCORES", memo.validate(REVIEW.replace("SCORES:", "MARKS:"), "review"))
        self.assertEqual(memo.validate("", "review"), ["empty review"])

    def test_a_review_may_use_the_venue_scale(self):
        venue = REVIEW.replace("soundness 2, presentation 3, contribution 3, overall 5, confidence 4",
                               "quality 2, clarity 3, significance 2, originality 2, overall 2, confidence 4")
        self.assertEqual(memo.validate(venue, "review"), [])
        noisy = REVIEW.replace("confidence 4", "confidence 4 (12 of 40 configurations checked)").replace("overall 5", "overall rating 5")
        self.assertEqual(memo.validate(noisy, "review"), [])
        self.assertIn("SCORES has no confidence", memo.validate(venue.replace(", confidence 4", ""), "review"))
        self.assertEqual(memo.validate(REVIEW.replace("soundness 2", "soundness 8/10"), "review"), [], "a stated scale counts")
        self.assertIn("SCORES: confidence must be a whole number from 1 to 5", memo.validate(REVIEW.replace("confidence 4", "confidence 50/50"), "review"))
        self.assertIn("SCORES: soundness must be a whole number from 1 to 4", memo.validate(REVIEW.replace("soundness 2", "soundness 7"), "review"))

    def test_a_review_with_no_weakness_is_not_a_review(self):
        no_weak = REVIEW.replace("- Hyperparameters chosen on the test period [Section 4.2]\n", "")
        self.assertIn("WEAKNESSES needs at least one item", memo.validate(no_weak, "review"))

    def test_a_post_review_may_leave_the_scores_out(self):
        paper = REVIEW.replace("SCORES: soundness 2, presentation 3, contribution 3, overall 5, confidence 4",
                               "SCORES: not applicable").replace("RECOMMENDATION: borderline", "RECOMMENDATION: publish after changes")
        post = paper.replace("REVIEW OF: paper/draft.md", "REVIEW OF: .exec/drafts/posts/2027-01-12-calibration/x.md")
        self.assertEqual(memo.validate(post, "review"), [])
        errors = memo.validate(paper, "review")
        self.assertTrue(any("REVIEW OF names no post" in e for e in errors), errors)
        self.assertIn("SCORES has no overall", errors, "a paper review keeps its scores")

    def test_a_score_is_a_whole_number_in_range(self):
        errors = memo.validate(REVIEW.replace("overall 5", "overall 10.5"), "review")
        self.assertIn("SCORES: overall must be a whole number from 1 to 10", errors)

    def test_a_publisher_report(self):
        self.assertEqual(memo.validate(POST, "post"), [])
        errors = memo.validate(POST.replace(" | results/run.csv line 4", ""), "post")
        self.assertIn("source 1 must be <claim> | <source>", errors)
        self.assertIn("missing section: LEFT OUT", memo.validate(POST.replace("LEFT OUT:", "OMITTED:"), "post"))


class Observe(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        os.makedirs(os.path.join(self.dir, ".exec"))
        self.path = os.path.join(self.dir, ".exec", "trace.jsonl")

    def tearDown(self):
        self.tmp.cleanup()

    def stop(self, agent, text, agent_id="a1", now="2026-12-07T10:00:09.000Z"):
        return observe.handle({"hook_event_name": "SubagentStop", "agent_type": agent, "agent_id": agent_id,
                               "session_id": "s1", "last_assistant_message": text}, self.dir, now=now)

    def start(self, agent, agent_id="a1", now="2026-12-07T10:00:00.000Z"):
        return observe.handle({"hook_event_name": "SubagentStart", "agent_type": agent, "agent_id": agent_id,
                               "session_id": "s1"}, self.dir, now=now)

    def test_start_and_valid_stop_are_recorded_with_duration(self):
        self.assertEqual(self.start("exec-desk:cfo"), (0, ""))
        self.assertEqual(self.stop("exec-desk:cfo", GOOD), (0, ""))
        events = trace.load(self.path)
        self.assertEqual([e["event"] for e in events], ["agent_start", "agent_stop"])
        self.assertEqual((events[1]["agent"], events[1]["data"]["valid"], events[1]["data"]["ms"]), ("cfo", True, 9000))

    def test_other_agents_and_projects_without_a_desk_are_ignored(self):
        self.assertEqual(self.start("Explore"), (0, ""))
        self.assertFalse(os.path.exists(self.path))
        with tempfile.TemporaryDirectory() as bare:
            self.assertEqual(observe.handle({"hook_event_name": "SubagentStart", "agent_type": "exec-desk:cfo",
                                             "agent_id": "a"}, bare), (0, ""))
            self.assertEqual(os.listdir(bare), [])

    def test_the_reviewer_and_the_publisher_are_checked_against_their_own_formats(self):
        self.assertEqual(self.stop("exec-desk:reviewer", REVIEW, agent_id="r1"), (0, ""))
        code, message = self.stop("exec-desk:reviewer", GOOD, agent_id="r2")
        self.assertEqual(code, 2)
        self.assertIn("missing section: REVIEW OF", message)
        self.assertEqual(self.stop("exec-desk:publisher", POST, agent_id="p1"), (0, ""))
        stop = "STOPPED: confidential review material; confirm that the venue allows a language model to read it."
        self.assertEqual(self.stop("exec-desk:reviewer", stop, agent_id="r3"), (0, ""), "the required stop is not bounced")

    def test_invalid_memo_is_sent_back_once(self):
        bad = GOOD.replace("CONFIDENCE: 0.65", "CONFIDENCE: high")
        code, message = self.stop("exec-desk:cfo", bad)
        self.assertEqual(code, 2)
        self.assertIn("CONFIDENCE must be a number from 0 to 1", message)
        self.assertEqual(self.stop("exec-desk:cfo", bad), (0, ""))
        events = trace.load(self.path)
        self.assertEqual([e["event"] for e in events], ["memo_bounce", "agent_stop"])
        self.assertEqual(events[1]["data"]["valid"], False)

    def test_board_is_checked_for_a_verdict_and_desk_is_not_checked(self):
        self.assertEqual(self.stop("exec-desk:board", GOOD)[0], 2)
        self.assertEqual(self.stop("exec-desk:board", BOARD, agent_id="a2"), (0, ""))
        self.assertEqual(self.stop("exec-desk:desk", "Done.", agent_id="a3"), (0, ""))


    def test_without_an_agent_id_nothing_is_sent_back(self):
        bad = GOOD.replace("CONFIDENCE: 0.65", "CONFIDENCE: high")
        self.assertEqual(self.stop("exec-desk:cfo", bad, agent_id="a9")[0], 2)
        for missing in (None, "", 7):
            self.assertEqual(self.stop("exec-desk:cfo", bad, agent_id=missing), (0, ""), missing)
        self.assertEqual(trace.load(self.path)[-1]["data"]["valid"], False)
        self.assertEqual(self.stop("exec-desk:cto", bad, agent_id="b1")[0], 2)

    def test_a_resumed_role_gets_its_own_correction(self):
        bad = GOOD.replace("CONFIDENCE: 0.65", "CONFIDENCE: high")
        self.start("exec-desk:cfo")
        self.assertEqual(self.stop("exec-desk:cfo", bad)[0], 2)
        self.assertEqual(self.stop("exec-desk:cfo", bad)[0], 0)
        self.start("exec-desk:cfo", now="2026-12-07T11:00:00.000Z")
        self.assertEqual(self.stop("exec-desk:cfo", bad)[0], 2)

    def test_a_trace_that_cannot_be_written_still_sends_the_memo_back_once(self):
        bad, original = GOOD.replace("CONFIDENCE: 0.65", "CONFIDENCE: high"), trace.append

        def refuse(*args, **kwargs):
            raise OSError("read-only")
        agent_id = "nowrite-%d" % os.getpid()
        trace.append = refuse
        try:
            self.assertEqual(self.stop("exec-desk:cfo", bad, agent_id=agent_id)[0], 2)
            self.assertEqual(self.stop("exec-desk:cfo", bad, agent_id=agent_id), (0, ""))
        finally:
            trace.append = original
            observe.forget(self.dir, agent_id)

    def test_hook_process_exits_2_with_the_problems_on_standard_error(self):
        payload = {"hook_event_name": "SubagentStop", "agent_type": "exec-desk:cto", "agent_id": "p1",
                   "last_assistant_message": "I think we should do it."}
        run = lambda: subprocess.run([sys.executable, os.path.join(ROOT, "hooks", "observe.py")], input=json.dumps(payload),
                                     capture_output=True, text=True, env=dict(os.environ, CLAUDE_PROJECT_DIR=self.dir))
        first = run()
        self.assertEqual(first.returncode, 2)
        self.assertIn("missing section: ROLE", first.stderr)
        self.assertEqual(run().returncode, 0)


class Trace(unittest.TestCase):
    def test_stats(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, ".exec", "trace.jsonl")
            add = lambda event, agent=None, **data: trace.append(path, event, agent=agent, data=data, now="2026-12-07T10:00:00.000Z")
            add("run_start", run="R-1", title="Pricing")
            add("agent_stop", "cfo", valid=True, ms=4000)
            add("agent_stop", "cfo", valid=True, ms=6000)
            add("agent_stop", "cto", valid=False, ms=1000)
            add("memo_bounce", "cto", errors=["x"])
            add("guard", action="hold", kinds=["deploy-prod"], decisions=[])
            add("guard", action="authorised", kinds=["deploy-prod"], decisions=["D-0001"])
            add("run_end", run="R-1", decision="D-0001")
            s = trace.stats(trace.load(path))
            self.assertEqual((s["runs"], s["runs_decided"]), (1, 1))
            self.assertEqual(s["agents"]["cfo"], {"memos": 2, "mean_ms": 5000, "bounced": 0, "invalid": 0})
            self.assertEqual(s["agents"]["cto"], {"memos": 1, "mean_ms": 1000, "bounced": 1, "invalid": 1})
            self.assertEqual(s["guard"], {"held": {"deploy-prod": 1}, "authorised": 1})

    def test_cli_mark_and_stats(self):
        with tempfile.TemporaryDirectory() as d:
            path, script = os.path.join(d, ".exec", "trace.jsonl"), os.path.join(SCRIPTS, "trace.py")
            run = lambda *a: subprocess.run([sys.executable, script, "--trace", path, *a], capture_output=True, text=True)
            started = run("mark", "--event", "run_start", "--title", "Pricing")
            self.assertEqual(started.returncode, 0, started.stderr)
            run_id = json.loads(started.stdout)["run"]
            self.assertTrue(run_id.startswith("R-"))
            self.assertEqual(run("mark", "--event", "run_end", "--run", run_id, "--decision", "D-0001").returncode, 0)
            self.assertEqual(json.loads(run("stats").stdout)["runs_decided"], 1)
            self.assertEqual(run("mark", "--event", "run_end").returncode, 2)

    def test_unreadable_lines_are_skipped(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "trace.jsonl")
            trace.append(path, "run_start", data={"run": "R-1"})
            with open(path, "a", encoding="utf-8") as fh:
                fh.write("{broken\n")
            self.assertEqual(len(trace.load(path)), 1)


if __name__ == "__main__":
    unittest.main()
