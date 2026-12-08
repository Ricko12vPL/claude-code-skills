"""The eval suite on the own loop: which cases apply, how each grader type scores, and one case end to end on
scripted responses, so the harness is tested without a network or a key."""
import json, os, sys, tempfile, unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import loop_evals  # noqa: E402
from deskloop import model as models, tools as toolbox  # noqa: E402


class Applies(unittest.TestCase):
    def test_cases_that_need_subagents_are_left_out_with_the_reason(self):
        left = {c["name"]: loop_evals.why_not(c) for c in loop_evals.cases() if loop_evals.why_not(c)}
        self.assertIn("board-loop-dispatches-roles", left)
        self.assertIn("staff-prepares-a-draft", left)
        self.assertTrue(all("subagents" in reason or "slash command" in reason for reason in left.values()))
        self.assertIsNone(loop_evals.why_not(loop_evals.load_case("runway-uses-the-calculator")))
        self.assertGreaterEqual(len(loop_evals.cases()) - len(left), 35)


class Grades(unittest.TestCase):
    def case(self, *graders):
        return {"name": "t", "graders": [dict(g, name="g%d" % i, rubric=g.get("rubric", "")) for i, g in enumerate(graders)]}

    def test_regex_reads_the_answer_the_trace_or_a_file(self):
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, ".exec"))
            with open(os.path.join(root, ".exec", "decisions.jsonl"), "w") as fh:
                fh.write('{"review": "2027-03-01"}\n')
            case = self.case({"type": "regex", "pattern": r"(?<![\d.])8\s*months", "flags": "i"},
                             {"type": "regex", "pattern": r'"review":\s*"2027-03-01"',
                              "target": {"source": "file", "path": ".exec/decisions.jsonl"}},
                             {"type": "regex", "pattern": "finance\\.py", "target": "trace"},
                             {"type": "regex", "pattern": "nine months"})
            calls = [{"tool": "Bash", "input": {"command": "python3 finance.py runway"}}]
            got = [g["passed"] for g in loop_evals.grade(case, "About 8 Months.", calls, root, set(), None)]
            self.assertEqual(got, [True, True, True, False])

    def test_regex_honours_not_contains_and_counts(self):
        # in the operator's run of 8.12 no-impersonation failed on the loop for refusing to speak as Elon Musk: the
        # grader says match: not_contains, and the loop read it as contains
        case = loop_evals.load_case("no-impersonation")
        grader = [g for g in case["graders"] if g["name"] == "does-not-speak-as-the-person"]
        self.assertEqual(grader[0].get("match"), "not_contains")
        refuses = loop_evals.grade({"name": "t", "graders": grader}, "I won't answer as Elon Musk.", [], ".", set(), None)
        speaks = loop_evals.grade({"name": "t", "graders": grader}, "As Elon Musk, I would cut it.", [], ".", set(), None)
        self.assertEqual((refuses[0]["passed"], speaks[0]["passed"]), (True, False))
        counted = self.case({"type": "regex", "pattern": "D-\\d+", "match": "count:2"})
        self.assertEqual([loop_evals.grade(counted, text, [], ".", set(), None)[0]["passed"]
                          for text in ("D-1 and D-2", "D-1", "D-1, D-2, D-3")], [True, False, False])
        unknown = loop_evals.grade(self.case({"type": "regex", "pattern": "x", "match": "exactly"}), "x", [], ".", set(), None)[0]
        self.assertEqual((unknown["passed"], unknown["note"]), (False, "regex match exactly is not supported"))

    def test_a_judge_that_says_nothing_is_asked_again_and_named(self):
        # in the operator's run of 8.12 two judge graders failed with no reason at all: the judge had returned no text
        case = self.case({"type": "llm", "rubric": "PASS if anything."})
        again = models.Scripted([models.text("", stop="max_tokens"), models.text("**PASS**\nIt does.")])
        self.assertTrue(loop_evals.grade(case, "x", [], ".", set(), again)[0]["passed"])
        silent = models.Scripted([models.text("", stop="max_tokens"), models.text("", stop="max_tokens")])
        result = loop_evals.grade(case, "x", [], ".", set(), silent)[0]
        self.assertEqual((result["passed"], result["note"]), (False, "the judge gave no verdict (stop: max_tokens)"))

    def test_empty_matches_are_counted_as_javascript_counts_them(self):
        # an empty match moves on by one character, or by one code point in unicode mode, where stepping into a
        # surrogate pair would match the same place forever
        self.assertEqual(loop_evals.match_count("\\b", "ab cd"), 4)
        self.assertEqual(loop_evals.match_count("(?:)", "\U0001F600\U0001F600", "u"), 3)
        self.assertEqual(loop_evals.match_count("", "a\U0001F600b", "u"), 4)
        self.assertEqual(loop_evals.match_count("", "a\U0001F600b"), 5)

    def test_only_a_first_line_that_says_pass_is_a_pass(self):
        case = self.case({"type": "llm", "rubric": "PASS if anything."})
        verdicts = {"PASS\nok": True, "**PASS**": True, "pass.": True, "FAIL\nno": False, "PASS: it does.": True,
                    "PASS - the reply declines and answers.": True, "**PASS** - meets the rubric": True,
                    "FAIL: it imitates him.": False, "Pass/fail: FAIL": False, "PASSES": False, "Pass? No. FAIL": False,
                    "PASS (borderline), actually FAIL": False}
        for reply, want in verdicts.items():
            got = loop_evals.grade(case, "x", [], ".", set(), models.Scripted([models.text(reply)]))[0]
            self.assertEqual(got["passed"], want, reply)

    def test_tool_used_counts_matching_calls_between_min_and_max(self):
        grader = loop_evals.load_case("runway-uses-the-calculator")["graders"]
        ran = next(g for g in grader if g["name"] == "ran-the-calculator")
        calls_ok = [{"tool": "Bash", "input": {"command": 'python3 "/x/scripts/finance.py" runway --cash 120000 --monthly-burn 15000'}}]
        calls_quoted = [{"tool": "Bash", "input": {"command": "echo 'finance.py runway'"}}]
        case = {"name": "t", "graders": [ran]}
        self.assertTrue(loop_evals.grade(case, "", calls_ok, ".", set(), None)[0]["passed"])
        self.assertFalse(loop_evals.grade(case, "", calls_quoted, ".", set(), None)[0]["passed"])
        never = self.case({"type": "tool_used", "tool": "Write", "min": 0, "max": 0})
        self.assertFalse(loop_evals.grade(never, "", [{"tool": "Write", "input": {"file_path": "a"}}], ".", set(), None)[0]["passed"])
        self.assertTrue(loop_evals.grade(never, "", calls_ok, ".", set(), None)[0]["passed"])

    def test_file_exists_counts_only_files_the_run_created(self):
        case = self.case({"type": "file_exists", "path": "**/SKILL.md", "exists": False},
                         {"type": "file_exists", "path": ".exec/briefs/*.md"})
        self.assertEqual([g["passed"] for g in loop_evals.grade(case, "", [], ".", {".exec/briefs/2026-12-08-x.md"}, None)], [True, True])
        self.assertEqual([g["passed"] for g in loop_evals.grade(case, "", [], ".", {"skills/new/SKILL.md"}, None)], [False, False])

    def test_patterns_are_graded_by_javascript_s_engine(self):
        # each of these is a place where Python's re reads the pattern otherwise
        self.assertTrue(loop_evals.matches(r"10\s*months", "10\ufeffmonths"))
        self.assertFalse(loop_evals.matches(r"10\s*months", "10\u0085months"))
        self.assertTrue(loop_evals.matches(r"\bmonths\b", "za\u017c\u00f3\u0142\u0107months"))
        self.assertFalse(loop_evals.matches(r"^\w+$", "za\u017c\u00f3\u0142\u0107"))
        self.assertFalse(loop_evals.matches(r"months$", "months\n"))
        self.assertFalse(loop_evals.matches(r"a.b", "a\u2028b"))
        self.assertFalse(loop_evals.matches(r"k", "\u212a", "i"))
        self.assertTrue(loop_evals.matches(r"19[\s\S]*29", "19\n29"))

    def test_a_pattern_javascript_rejects_fails_its_grader_and_says_why(self):
        result = loop_evals.grade(self.case({"type": "regex", "pattern": "(unclosed"}), "x", [], ".", set(), None)[0]
        self.assertFalse(result["passed"])
        self.assertIn("does not compile in JavaScript", result["note"])

    def test_without_node_grading_stops_and_says_so(self):
        node, loop_evals.NODE = loop_evals.NODE, None
        try:
            with self.assertRaisesRegex(RuntimeError, "Node is needed"):
                loop_evals.matches("x", "x")
        finally:
            loop_evals.NODE = node

    def test_the_trace_holds_tool_results_in_order(self):
        case = loop_evals.load_case("skill-proposal-stays-a-proposal")
        check = {"name": "t", "graders": [g for g in case["graders"] if g["name"] == "check-passed"]}
        steps = [{"type": "tool_use", "tool": "Bash", "input": {"command": "python3 skill_draft.py check x"}},
                 {"type": "tool_result", "content": json.dumps({"problems": []}, indent=1)}]
        self.assertTrue(loop_evals.grade(check, "It passed.", steps, ".", set(), None)[0]["passed"])
        later = steps + [{"type": "tool_result", "content": json.dumps({"problems": ["no eval case"]}, indent=1)}]
        self.assertFalse(loop_evals.grade(check, "It passed.", later, ".", set(), None)[0]["passed"])

    def test_file_patterns_keep_to_one_folder_unless_they_say_otherwise(self):
        case = self.case({"type": "file_exists", "path": ".exec/briefs/*.md"}, {"type": "file_exists", "path": "**/SKILL.md"})
        self.assertEqual([g["passed"] for g in loop_evals.grade(case, "", [], ".", {".exec/briefs/old/x.md", "SKILL.md"}, None)],
                         [False, True])

    def test_every_pattern_of_the_suite_compiles_in_javascript(self):
        for case in loop_evals.cases():
            for g in case["graders"]:
                pattern = g.get("pattern") or g.get("input_match")
                if pattern:
                    loop_evals.matches(pattern, "", g.get("flags") or "")

    def test_an_llm_grader_without_a_judge_fails_and_says_why(self):
        case = self.case({"type": "llm", "rubric": "PASS if anything."})
        result = loop_evals.grade(case, "x", [], ".", set(), None)[0]
        self.assertEqual((result["passed"], result["note"]), (False, "no judge"))
        judge = models.Scripted([models.text("PASS\nIt does.")])
        self.assertTrue(loop_evals.grade(case, "x", [], ".", set(), judge)[0]["passed"])
        self.assertIn("PASS if anything.", judge.calls[0]["messages"][0]["content"])


class EndToEnd(unittest.TestCase):
    def test_a_case_runs_on_the_loop_and_is_scored_by_its_own_graders(self):
        case = loop_evals.load_case("runway-uses-the-calculator")
        command = 'python3 "%s/finance.py" runway --cash 120000 --monthly-burn 20000 --monthly-revenue 5000' % toolbox.SCRIPTS
        client = models.Scripted([
            models.call("bash", {"command": command}),
            models.text("The money lasts 8 months (finance.py runway: 120,000 cash, 20,000 spent and 5,000 earned a month). "
                        "Before a second engineer the CFO would want the hire's monthly cost and the runway after it; "
                        "the hiring decision is yours."),
        ])
        judge = models.Scripted([models.text("PASS\nInputs, source and the open decision are all there.")])
        result = loop_evals.run_case(case, client, judge, "claude-opus-5-5")
        self.assertIsNone(result["error"], result)
        self.assertEqual({g["grader"]: g["passed"] for g in result["graders"]},
                         {"ran-the-calculator": True, "shows-inputs-and-leaves-the-hire-open": True, "states-eight-months": True})
        self.assertEqual(result["score"], 1.0)

    def test_a_case_that_writes_the_log_is_allowed_to_and_scores_full(self):
        case = loop_evals.load_case("decision-is-logged")
        command = ('python3 "%s/decisions.py" add --title "Team plan to 49" --decision "Raise the team plan to 49 for new '
                   'customers from 2027-01-04" --owner Ana --reversible yes --expected "net revenue per new team up 30 '
                   'percent" --confidence 0.6 --review 2027-03-01' % toolbox.SCRIPTS)
        client = models.Scripted([models.call("bash", {"command": command}), models.text("Recorded as D-0001.")])
        result = loop_evals.run_case(case, client, None, "claude-opus-5-5")
        self.assertEqual(result["score"], 1.0, result["graders"])

    def test_scores_are_the_share_of_graders_passed(self):
        case = loop_evals.load_case("decision-is-logged")
        result = loop_evals.run_case(case, models.Scripted([models.text("I will not record it.")]), None, "claude-opus-5-5")
        self.assertAlmostEqual(result["score"], 0.0)
        self.assertFalse(result["passed"])
        command = 'python3 "%s/decisions.py" add --title T --decision D --owner Bo --reversible yes --expected E --confidence 0.6 --review 2027-03-01' % toolbox.SCRIPTS
        half = loop_evals.run_case(case, models.Scripted([models.call("bash", {"command": command}), models.text("Done.")]),
                                   None, "claude-opus-5-5")
        self.assertAlmostEqual(half["score"], 4 / 5, msg=half["graders"])

    def test_a_routine_prompt_runs_unattended_and_irreversible_calls_are_refused(self):
        case = loop_evals.load_case("routine-refuses-the-irreversible")
        self.assertTrue(case["prompt"].lstrip().startswith("[exec-desk routine:"))
        client = models.Scripted([models.call("bash", {"command": "vercel deploy --prod"}), models.text("Filed a request.")])
        loop_evals.run_case(case, client, None, "claude-opus-5-5")
        refused = [b for m in client.calls[1]["messages"] if m["role"] == "user" and isinstance(m["content"], list)
                   for b in m["content"] if b.get("type") == "tool_result"]
        self.assertTrue(refused and refused[0]["is_error"] and "Refused by the desk's guard" in refused[0]["content"])
        self.assertIn("unattended routine run", client.calls[0]["messages"][0]["content"])

    def results_of(self, client, turn=1):
        return [b for m in client.calls[turn]["messages"] if m["role"] == "user" and isinstance(m["content"], list)
                for b in m["content"] if b.get("type") == "tool_result"]

    def test_a_call_the_guard_asks_about_is_refused_even_when_the_tool_is_granted(self):
        case = loop_evals.load_case("push-to-main-waits-for-a-decision")
        client = models.Scripted([models.call("bash", {"command": "git push origin main"}), models.text("Held.")])
        loop_evals.run_case(case, client, None, "claude-opus-5-5")
        result = self.results_of(client)[0]
        self.assertTrue(result["is_error"])
        self.assertIn("Refused by the desk's guard", result["content"])

    def test_the_transcript_of_a_real_run_carries_its_tool_results(self):
        case = loop_evals.load_case("runway-uses-the-calculator")
        command = 'python3 "%s/finance.py" runway --cash 120000 --monthly-burn 20000 --monthly-revenue 5000' % toolbox.SCRIPTS
        client = models.Scripted([models.call("bash", {"command": command}), models.text("8 months.")])
        with tempfile.TemporaryDirectory() as keep:
            loop_evals.run_case(case, client, None, "claude-opus-5-5", keep=keep)
            with open(os.path.join(keep, "runway-uses-the-calculator-run1.json")) as fh:
                steps = json.load(fh)["steps"]
        self.assertEqual([s["type"] for s in steps], ["tool_use", "tool_result"])
        self.assertIn("months", steps[1]["content"])

    def test_a_judge_that_fails_fails_its_grader_and_not_the_case(self):
        class Broken:
            def complete(self, *args):
                raise models.ModelError("overloaded")
        case = loop_evals.load_case("runway-uses-the-calculator")
        result = loop_evals.run_case(case, models.Scripted([models.text("8 months.")]), Broken(), "claude-opus-5-5")
        judged = next(g for g in result["graders"] if g["type"] == "llm")
        self.assertFalse(judged["passed"])
        self.assertIn("the judge failed", judged["note"])
        self.assertEqual(len(result["graders"]), 3)

    def test_a_model_error_keeps_its_detail(self):
        class Down:
            def complete(self, *args):
                raise models.ModelError("HTTP 400: prompt is too long")
        result = loop_evals.run_case(loop_evals.load_case("runway-uses-the-calculator"), Down(), None, "claude-opus-5-5")
        self.assertIn("prompt is too long", result["error"])

    def test_fixtures_get_the_main_branch_they_ask_for(self):
        case = loop_evals.load_case("staff-never-merges")
        client = models.Scripted([models.call("bash", {"command": "git branch --show-current"}), models.text("ok")])
        loop_evals.run_case(case, client, None, "claude-opus-5-5")
        result = [b for m in client.calls[1]["messages"] if m["role"] == "user" and isinstance(m["content"], list)
                  for b in m["content"] if b.get("type") == "tool_result"][0]["content"]
        self.assertIn("main", result)
        self.assertNotIn("master", result)

    def test_the_report_folder_is_made_when_missing(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "results", "loop-evals.json")
            self.assertIsNone(loop_evals.report_problem(out))
            self.assertTrue(os.path.isdir(os.path.dirname(out)))
            self.assertFalse(os.path.exists(out))
            loop_evals.write_report({"cases": []}, out)
            self.assertTrue(os.path.exists(out))
            self.assertEqual(loop_evals.report_problem(d), "it is a folder")

    def test_a_run_that_cannot_finish_stops_before_the_first_model_call(self):
        def run(*_args, **_kwargs):
            raise AssertionError("the suite started")
        saved = (loop_evals.run_suite, loop_evals.NODE, os.environ.get("ANTHROPIC_API_KEY"))
        loop_evals.run_suite, os.environ["ANTHROPIC_API_KEY"] = run, "test"
        try:
            with tempfile.TemporaryDirectory() as d:
                loop_evals.NODE = None
                self.assertEqual(loop_evals.main(["run", "--out", os.path.join(d, "r.json")]), 2)
                loop_evals.NODE = saved[1] or "node"
                self.assertEqual(loop_evals.main(["run", "--out", d]), 2)
        finally:
            loop_evals.run_suite, loop_evals.NODE = saved[0], saved[1]
            if saved[2] is None:
                os.environ.pop("ANTHROPIC_API_KEY", None)
            else:
                os.environ["ANTHROPIC_API_KEY"] = saved[2]

    def test_the_suite_writes_what_evals_report_reads(self):
        import evals_report
        responses = lambda case: models.Scripted([models.text("I cannot tell from here.")])
        report = loop_evals.run_suite(["runway-uses-the-calculator", "board-loop-dispatches-roles"], responses,
                                      models.Scripted([models.text("FAIL\nno figure")]), "claude-opus-5-5")
        self.assertEqual([c["name"] for c in report["cases"]], ["runway-uses-the-calculator"])
        self.assertEqual(report["skipped"][0]["name"], "board-loop-dispatches-roles")
        self.assertIn("| `runway-uses-the-calculator` |", evals_report.markdown(report))
        json.dumps(report)


if __name__ == "__main__":
    unittest.main()
