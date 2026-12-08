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
