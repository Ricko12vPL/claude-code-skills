import json, os, subprocess, sys, tempfile, unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = os.path.join(ROOT, "skills", "exec-desk", "scripts")
sys.path.insert(0, S)
import finance, profile_project, decisions, trace  # noqa: E402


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


class Trace(unittest.TestCase):
    def test_the_trace_is_kept_out_of_git_before_init(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, ".exec", "trace.jsonl")
            trace.append(path, "run_start", data={"title": "Raise the price"})
            with open(os.path.join(d, ".exec", ".gitignore")) as fh:
                self.assertEqual(fh.read().split(), ["trace.jsonl", "*.lock", "work/", ".runs/", "history.md", "drafts/posts/", "reviews/"])

    def test_an_existing_ignore_file_keeps_its_lines_and_gains_the_trace(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, ".exec"))
            ignore = os.path.join(d, ".exec", ".gitignore")
            with open(ignore, "w") as fh:
                fh.write("notes/")
            trace.append(os.path.join(d, ".exec", "trace.jsonl"), "run_start")
            trace.append(os.path.join(d, ".exec", "trace.jsonl"), "run_end")
            with open(ignore) as fh:
                self.assertEqual(fh.read().split(), ["notes/", "trace.jsonl"])

    def test_a_comment_or_a_later_negation_does_not_count_as_ignoring_the_trace(self):
        for existing, expected in (("# trace.jsonl\n", ["#", "trace.jsonl", "trace.jsonl"]),
                                   ("trace.jsonl\n!trace.jsonl\n", ["trace.jsonl", "!trace.jsonl", "trace.jsonl"]),
                                   ("*.jsonl\n", ["*.jsonl"])):
            with tempfile.TemporaryDirectory() as d:
                os.makedirs(os.path.join(d, ".exec"))
                ignore = os.path.join(d, ".exec", ".gitignore")
                with open(ignore, "w") as fh:
                    fh.write(existing)
                trace.append(os.path.join(d, ".exec", "trace.jsonl"), "run_start")
                with open(ignore) as fh:
                    self.assertEqual(fh.read().split(), expected, existing)

    def test_a_trace_outside_a_desk_leaves_the_folder_alone(self):
        with tempfile.TemporaryDirectory() as d:
            trace.append(os.path.join(d, "trace.jsonl"), "run_start")
            self.assertEqual(os.listdir(d), ["trace.jsonl"])


if __name__ == "__main__":
    unittest.main()


class Models(unittest.TestCase):
    """Which model and effort each agent runs on: Opus 5.5 at high effort unless .exec/config.json says otherwise."""

    def show(self, config=None, *args):
        with tempfile.TemporaryDirectory() as project:
            if config is not None:
                touch(project, ".exec/config.json", json.dumps(config))
            code, out, err = run("models.py", "show", "--dir", project, *args)
            return code, (json.loads(out) if code == 0 else None), err

    def test_without_settings_every_role_runs_on_the_default(self):
        code, roles, _ = self.show({"guard": "ask"})
        self.assertEqual(code, 0)
        self.assertEqual(set(roles), {"ceo", "coo", "cfo", "cto", "board", "staff", "reviewer", "publisher"},
                         "the desk is not dispatched")
        for role, row in roles.items():
            self.assertEqual((row["model"], row["effort"], row["pass"]), ("claude-opus-5-5", "high", {}), role)

    def test_the_operator_sets_a_default_and_a_role_overrides_it(self):
        code, roles, _ = self.show({"agents": {"effort": "max", "roles": {"cfo": {"model": "sonnet", "effort": "medium"}}}})
        self.assertEqual(code, 0)
        self.assertEqual(roles["ceo"], {"model": "claude-opus-5-5", "effort": "max", "pass": {"effort": "max"}})
        self.assertEqual(roles["cfo"], {"model": "sonnet", "effort": "medium", "pass": {"model": "sonnet", "effort": "medium"}})

    def test_one_role_can_be_shown(self):
        code, roles, _ = self.show({"agents": {"model": "opus"}}, "--role", "board")
        self.assertEqual((code, list(roles)), (0, ["board"]))
        self.assertEqual(roles["board"]["pass"], {"model": "opus"})

    def test_a_value_claude_code_would_not_accept_is_refused(self):
        for config in ({"agents": {"model": "gpt-5"}}, {"agents": {"effort": "extreme"}},
                       {"agents": {"roles": {"intern": {"model": "opus"}}}}, {"agents": "opus"},
                       {"agents": {"roles": {"cfo": {"roles": {"model": "sonnet"}}}}}):
            code, _, err = self.show(config)
            self.assertEqual(code, 2, config)
            self.assertTrue(err, config)

    def test_a_full_model_id_other_than_the_default_points_to_the_setting_that_can_carry_it(self):
        self.assertEqual(self.show({"agents": {"model": "claude-opus-5-5"}})[1]["ceo"]["pass"], {})
        code, _, err = self.show({"agents": {"roles": {"cto": {"model": "claude-sonnet-5-5"}}}})
        self.assertEqual(code, 2)
        self.assertIn("CLAUDE_CODE_SUBAGENT_MODEL", err)

    def test_a_missing_or_broken_configuration_is_reported_not_guessed(self):
        self.assertEqual(self.show()[0], 0)
        with tempfile.TemporaryDirectory() as project:
            touch(project, ".exec/config.json", "{not json")
            code, _, err = run("models.py", "show", "--dir", project)
            self.assertEqual(code, 2)
            self.assertIn("config.json", err)



    def test_the_desk_session_is_not_set_here(self):
        code, _, err = self.show({"agents": {"roles": {"desk": {"model": "sonnet"}}}})
        self.assertEqual(code, 2)
        self.assertIn("--model", err)

    def test_the_project_root_is_found_from_a_subdirectory(self):
        with tempfile.TemporaryDirectory() as project:
            touch(project, ".exec/config.json", json.dumps({"agents": {"model": "sonnet"}}))
            os.makedirs(os.path.join(project, "src", "deep"))
            env = dict(os.environ)
            env.pop("CLAUDE_PROJECT_DIR", None)
            out = subprocess.run([sys.executable, os.path.join(S, "models.py"), "show", "--role", "cfo"],
                                 cwd=os.path.join(project, "src", "deep"), capture_output=True, text=True, env=env)
            self.assertEqual(json.loads(out.stdout)["cfo"]["model"], "sonnet", out.stderr)
            env["CLAUDE_PROJECT_DIR"] = project
            out = subprocess.run([sys.executable, os.path.join(S, "models.py"), "show", "--role", "cfo"], cwd=tempfile.gettempdir(),
                                 capture_output=True, text=True, env=env)
            self.assertEqual(json.loads(out.stdout)["cfo"]["model"], "sonnet", out.stderr)

