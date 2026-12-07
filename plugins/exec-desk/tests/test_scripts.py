import json, os, subprocess, sys, tempfile, unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = os.path.join(ROOT, "skills", "exec-desk", "scripts")
sys.path.insert(0, S)
import finance, profile_project, decisions  # noqa: E402


def run(script, *args):
    out = subprocess.run([sys.executable, os.path.join(S, script), *args], capture_output=True, text=True)
    return out.returncode, out.stdout.strip(), out.stderr.strip()


def touch(root, rel, text=""):
    path = os.path.join(root, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


class Finance(unittest.TestCase):
    def test_runway_flat(self):
        r = finance.runway(120000, 20000, 5000)
        self.assertEqual(r["months_flat"], 8.0)
        self.assertEqual(r["months_with_growth"], 8)

    def test_runway_growth_reaches_horizon(self):
        r = finance.runway(100000, 20000, 15000, 0.10)
        self.assertTrue(r["reaches_horizon"])
        self.assertIsNone(r["months_with_growth"])

    def test_runway_profitable_has_no_flat_figure(self):
        self.assertIsNone(finance.runway(1000, 100, 200)["months_flat"])

    def test_unit(self):
        u = finance.unit_economics(100, 0.8, 0.04, 600)
        self.assertEqual(u["ltv"], 2000.0)
        self.assertEqual(u["ltv_to_cac"], 3.33)
        self.assertEqual(u["payback_months"], 7.5)

    def test_dupont_identity(self):
        d = finance.dupont(50, 1000, 500, 250)
        self.assertAlmostEqual(d["return_on_equity"], 50 / 250, places=4)
        self.assertAlmostEqual(d["net_margin"] * d["asset_turnover"] * d["leverage"], 0.2, places=3)

    def test_breakeven(self):
        self.assertEqual(finance.breakeven(10000, 50, 30)["units"], 500.0)

    def test_bad_input_is_an_error_not_a_number(self):
        code, out, _ = run("finance.py", "unit", "--arpa", "100", "--gross-margin", "1.4", "--churn-monthly", "0.04", "--cac", "10")
        self.assertEqual(code, 2)
        self.assertIn("error", json.loads(out))


class Profile(unittest.TestCase):
    def test_saas(self):
        with tempfile.TemporaryDirectory() as d:
            touch(d, "package.json", json.dumps({"dependencies": {"next": "15", "react": "19", "stripe": "17",
                                                                  "@supabase/supabase-js": "2", "@sentry/nextjs": "8"}}))
            touch(d, "vercel.json", "{}")
            touch(d, "app/page.tsx", "export default function P(){return null}")
            touch(d, ".env", "SECRET=1")
            p = profile_project.build(d, "2026-12-07")
            self.assertEqual(p["inferred"]["project_type"], "saas-product")
            self.assertEqual(p["inferred"]["stage"], "live")
            self.assertIn("stripe", p["data_sources"]["cfo"])
            self.assertIn("sentry", p["data_sources"]["cto"])
            self.assertIn("vercel", p["data_sources"]["cto"])
            self.assertNotIn("SECRET", json.dumps(p))

    def test_research(self):
        with tempfile.TemporaryDirectory() as d:
            touch(d, "prereg/plan.md", "x")
            touch(d, "paper/main.tex", "x")
            touch(d, "requirements.txt", "numpyro\npandas\n")
            p = profile_project.build(d, "2026-12-07")
            self.assertEqual(p["inferred"]["project_type"], "research")
            self.assertIn("falsifiability", p["role_focus"]["board"])

    def test_trading(self):
        with tempfile.TemporaryDirectory() as d:
            touch(d, "requirements.txt", "vectorbt\ncvxpy\n")
            touch(d, "strategies/momentum.py", "x")
            self.assertEqual(profile_project.build(d, "2026-12-07")["inferred"]["project_type"], "trading-research")

    def test_unknown_when_empty(self):
        with tempfile.TemporaryDirectory() as d:
            touch(d, "notes.txt", "x")
            p = profile_project.build(d, "2026-12-07")
            self.assertEqual(p["inferred"]["project_type"], "unknown")
            self.assertEqual(p["inferred"]["stage"], "idea")

    def test_human_fields_survive_refresh(self):
        with tempfile.TemporaryDirectory() as d:
            touch(d, "requirements.txt", "vectorbt\n")
            run("profile_project.py", "--root", d, "--today", "2026-12-07")
            path = os.path.join(d, ".exec", "profile.json")
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
            data["human"].update(confirmed=True, project_type="research", one_line="A study")
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(data, fh)
            run("profile_project.py", "--root", d, "--today", "2026-12-08")
            with open(path, encoding="utf-8") as fh:
                again = json.load(fh)
            self.assertEqual(again["human"]["one_line"], "A study")
            self.assertEqual(again["generated"], "2026-12-08")
            self.assertIn("falsifiability", again["role_focus"]["board"])
            self.assertEqual(again["inferred"]["project_type"], "trading-research")


class Decisions(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.log = os.path.join(self.dir.name, ".exec", "decisions.jsonl")

    def tearDown(self):
        self.dir.cleanup()

    def add(self, *extra):
        return run("decisions.py", "--log", self.log, "add", "--title", "Ship pricing page", "--decision", "Launch tier B",
                   "--owner", "kacper", "--proposed-by", "cfo", "--expected", "Paid conversion above 3 percent by review",
                   "--confidence", "0.6", "--review", "2027-01-15", "--date", "2026-12-07", *extra)

    def test_add_list_close_score(self):
        code, out, err = self.add("--reversible", "yes", "--dissent", "board: sample too small")
        self.assertEqual(code, 0, err)
        self.assertEqual(json.loads(out)["id"], "D-0001")
        self.add("--reversible", "no", "--covers", "deploy-prod", "--valid-until", "2026-12-31")
        _, out, _ = run("decisions.py", "--log", self.log, "list")
        self.assertEqual([r["id"] for r in json.loads(out)], ["D-0001", "D-0002"])
        _, out, _ = run("decisions.py", "--log", self.log, "review-due", "--today", "2027-01-15")
        self.assertEqual(len(json.loads(out)), 2)
        _, out, _ = run("decisions.py", "--log", self.log, "review-due", "--today", "2027-01-14")
        self.assertEqual(json.loads(out), [])
        run("decisions.py", "--log", self.log, "close", "--id", "D-0001", "--outcome", "miss", "--date", "2027-01-15")
        _, out, _ = run("decisions.py", "--log", self.log, "score")
        score = json.loads(out)
        self.assertEqual(score["closed"], 1)
        self.assertAlmostEqual(score["brier"], 0.36)
        self.assertEqual(score["by_role"]["cfo"]["n"], 1)
        code, _, err = run("decisions.py", "--log", self.log, "close", "--id", "D-0001", "--outcome", "hit")
        self.assertNotEqual(code, 0)

    def test_irreversible_needs_cover(self):
        code, _, err = self.add("--reversible", "no")
        self.assertNotEqual(code, 0)
        self.assertIn("covers", err)

    def test_tampering_is_detected_and_blocks_appends(self):
        self.add("--reversible", "yes")
        self.add("--reversible", "yes")
        with open(self.log, encoding="utf-8") as fh:
            lines = fh.read().splitlines()
        first = json.loads(lines[0])
        first["confidence"] = 0.99
        lines[0] = json.dumps(first)
        with open(self.log, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
        code, out, _ = run("decisions.py", "--log", self.log, "verify")
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(out)["broken_line"], 1)
        code, _, err = self.add("--reversible", "yes")
        self.assertNotEqual(code, 0)
        self.assertIn("broken", err)


if __name__ == "__main__":
    unittest.main()
