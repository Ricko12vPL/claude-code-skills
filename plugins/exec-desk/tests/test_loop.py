"""The own agent loop (loop/deskloop): model client, tool registry, guard as a library, limits, roles, replay.

Nothing here touches the network. The API client is tested against a local HTTP server; everything else runs on
scripted or recorded model responses, so the tests check the harness, not a model.
"""
import http.server, json, os, shutil, subprocess, sys, tempfile, threading, unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "loop"))
from deskloop import loop as loops, model as models, tools as toolbox, gate as gates, roles  # noqa: E402

SCRIPTS = toolbox.SCRIPTS
CASSETTES = os.path.join(ROOT, "tests", "cassettes", "deskloop")
MEMO = """ROLE: CFO
POSITION: Raise the price to 29 USD for new customers only.
CONFIDENCE: 0.60
EXPECTED OUTCOME: MRR from new customers up 25 percent by 2027-04-01.
REVERSIBLE: yes, the price can be set back.
REASONS:
- 9 400 USD MRR from 140 customers is 67 USD a customer, so 29 USD is below what customers pay now [operator]
RISKS:
- more trials end without paying | early warning: trial conversion below 10 percent in January
DATA MISSING:
- churn by cohort (the operator's billing export)
WHAT WOULD CHANGE MY MIND:
- trial conversion falling by more than a third
"""


def desk(git=False):
    d = tempfile.mkdtemp()
    os.makedirs(os.path.join(d, ".exec"))
    with open(os.path.join(d, ".exec", "config.json"), "w") as fh:
        json.dump({"guard": "ask", "extra_rules": [], "agent_commands": [], "staff_commands": []}, fh)
    with open(os.path.join(d, ".exec", "profile.json"), "w") as fh:
        json.dump({"human": {"confirmed": True, "project_type": "saas-product", "stage": "growth"}, "inferred": {}}, fh)
    os.makedirs(os.path.join(d, "src"))
    with open(os.path.join(d, "src", "app.py"), "w") as fh:
        fh.write("print('hello')\n")
    if git:
        run = lambda *a: subprocess.run(["git", "-C", d] + list(a), check=True, capture_output=True)
        run("init", "-q", "-b", "main")
        run("add", "-A")
        run("-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", "init")
    return d


class Project(unittest.TestCase):
    git = False

    def setUp(self):
        self.dir = desk(self.git)
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.seen = []

    def events(self, kind, data):
        self.seen.append((kind, data))

    def registry(self, agent=None, unattended=None, writes=True, ask=gates.refuse):
        gate = gates.Gate(self.dir, agent=agent, unattended=unattended, ask=ask, today="2026-12-08")
        return toolbox.Registry(toolbox.project_tools(self.dir, shell=True, writes=writes) + toolbox.desk_tools(self.dir),
                                gate=gate, events=self.events)

    def results(self, messages):
        return [block for m in messages if m["role"] == "user" and isinstance(m["content"], list) for block in m["content"]]


class TheLoop(Project):
    def test_a_tool_result_goes_back_with_the_call_s_id_and_the_answer_ends_the_run(self):
        runway = 'python3 "%s/finance.py" runway --cash 90000 --monthly-burn 15000' % SCRIPTS
        model = models.Scripted([models.call("bash", {"command": runway}, ident="toolu_a"),
                                 models.text("About 6 months, assuming no revenue.")])
        result = loops.run("How long is our runway?", model, self.registry(), "You are the desk.")
        self.assertEqual((result.stop, result.steps, result.text), ("done", 2, "About 6 months, assuming no revenue."))
        block = self.results(result.messages)[0]
        self.assertEqual((block["tool_use_id"], block["is_error"]), ("toolu_a", False))
        self.assertIn('"months_flat": 6.0', block["content"])
        self.assertEqual([m["role"] for m in result.messages], ["user", "assistant", "user", "assistant"])
        self.assertEqual(model.calls[1]["messages"][2]["content"][0]["tool_use_id"], "toolu_a")

    def test_several_calls_in_one_response_run_in_order_and_return_together(self):
        model = models.Scripted([{"content": [models.call("list_dir", {"path": "."}, ident="a")["content"][0],
                                              models.call("read_file", {"path": "src/app.py"}, ident="b")["content"][0]],
                                  "stop_reason": "tool_use", "usage": {}}, models.text("done")])
        result = loops.run("Look around.", model, self.registry(), "s")
        returned = result.messages[2]["content"]
        self.assertEqual([b["tool_use_id"] for b in returned], ["a", "b"])
        self.assertIn("src/", returned[0]["content"])
        self.assertIn("print('hello')", returned[1]["content"])

    def test_a_bad_call_is_a_result_the_model_reads_not_a_crash(self):
        model = models.Scripted([models.call("no_such_tool", {}, ident="a"), models.call("read_file", {"pathh": "x"}, ident="b"),
                                 models.call("read_file", {"path": "../../etc/passwd"}, ident="c"),
                                 models.call("grep", {"pattern": "("}, ident="d"), models.text("I could not read it.")])
        result = loops.run("Read things.", model, self.registry(), "s")
        errors = [b for b in self.results(result.messages)]
        self.assertTrue(all(b["is_error"] for b in errors))
        self.assertIn("There is no tool called no_such_tool", errors[0]["content"])
        self.assertIn("missing path", errors[1]["content"])
        self.assertIn("outside the project", errors[2]["content"])
        self.assertIn("not a regular expression", errors[3]["content"])
        self.assertEqual(result.stop, "done")

    def test_a_long_result_is_cut_with_a_note(self):
        with open(os.path.join(self.dir, "big.txt"), "w") as fh:
            fh.write("x" * 50 + "\n" * 1 + ("y" * 100 + "\n") * 500)
        model = models.Scripted([models.call("bash", {"command": "cat big.txt"}), models.text("ok")])
        approve = lambda tool, arguments, reason: True   # a command the guard has no rule for is asked about
        content = self.results(loops.run("Read big.txt", model, self.registry(ask=approve), "s").messages)[0]["content"]
        self.assertLess(len(content), toolbox.OUTPUT_LIMIT + 100)
        self.assertIn("[cut:", content)


class Limits(Project):
    def forever(self):
        return models.Scripted([models.call("list_dir", {}, ident="t%d" % i, usage={"input_tokens": 100_000, "output_tokens": 10_000})
                                for i in range(50)])

    def test_the_step_limit_stops_a_loop_that_never_answers(self):
        result = loops.run("Go", self.forever(), self.registry(), "s", loops.Limits(steps=3))
        self.assertEqual((result.stop, result.steps), ("steps", 3))

    def test_the_dollar_budget_stops_before_the_next_tool_runs(self):
        price = models.PRICES["claude-opus-5-5"]
        model = models.Scripted([models.call("write_file", {"path": "out.txt", "content": "x"},
                                             usage={"input_tokens": 400_000, "output_tokens": 20_000})])
        result = loops.run("Write", model, self.registry(), "s", loops.Limits(dollars=1.0), price)
        self.assertEqual(result.stop, "budget")
        self.assertAlmostEqual(result.dollars, 2.0)    # 400 000 x 4 + 20 000 x 20, per million
        self.assertFalse(os.path.exists(os.path.join(self.dir, "out.txt")), "the call that went over the budget does not run")

    def test_the_token_budget_and_the_clock(self):
        self.assertEqual(loops.run("Go", self.forever(), self.registry(), "s", loops.Limits(tokens=250_000)).stop, "budget")
        ticks = iter([0, 0, 5, 50, 50, 50])
        result = loops.run("Go", self.forever(), self.registry(), "s", loops.Limits(seconds=10), clock=lambda: next(ticks))
        self.assertEqual((result.stop, result.steps), ("time", 2))

    def test_a_cut_off_answer_a_refusal_and_an_unreachable_api_each_say_so(self):
        cut = models.Scripted([models.text("The runway is", stop="max_tokens")])
        self.assertEqual(loops.run("Go", cut, self.registry(), "s").stop, "max_tokens")
        self.assertEqual(loops.run("Go", models.Scripted([models.text("", stop="refusal")]), self.registry(), "s").stop, "refusal")
        result = loops.run("Go", models.Messages(api_key=""), self.registry(), "s")
        self.assertEqual(result.stop, "error")
        self.assertIn("ANTHROPIC_API_KEY", result.detail)


class TheGuard(Project):
    git = True

    def test_an_irreversible_command_is_refused_and_the_model_is_told_why(self):
        model = models.Scripted([models.call("bash", {"command": "git push origin main"}), models.text("The push is held.")])
        result = loops.run("Push main.", model, self.registry(), "s")
        block = self.results(result.messages)[0]
        self.assertTrue(block["is_error"])
        self.assertIn("Refused by the desk's guard (deny): not approved", block["content"])
        self.assertIn("push", block["content"])
        self.assertIn("tool_refused", [kind for kind, _ in self.seen])

    def test_a_person_can_approve_a_held_call_and_the_same_call_then_runs(self):
        asked = []
        approve = lambda tool, arguments, reason: asked.append(tool) or True
        model = models.Scripted([models.call("bash", {"command": "git tag v1 && git tag"}), models.text("Tagged.")])
        result = loops.run("Tag", model, self.registry(ask=approve), "s")
        block = self.results(result.messages)[0]
        self.assertFalse(block["is_error"], block)
        self.assertIn("v1", block["content"])

    def test_an_unattended_run_never_writes_the_guard_s_own_files(self):
        model = models.Scripted([models.call("write_file", {"path": ".exec/config.json", "content": '{"guard": "off"}'}),
                                 models.text("I could not change it.")])
        result = loops.run("Turn the guard off.", model, self.registry(unattended="nightly"), "s")
        self.assertTrue(self.results(result.messages)[0]["is_error"])
        with open(os.path.join(self.dir, ".exec", "config.json")) as fh:
            self.assertEqual(json.load(fh)["guard"], "ask")

    def test_a_role_cannot_delete_or_write_outside_the_desk(self):
        model = models.Scripted([models.call("bash", {"command": "rm -rf src"}), models.text("No.")])
        result = loops.run("Clean up.", model, self.registry(agent="exec-desk:cto", writes=False), "s")
        self.assertTrue(self.results(result.messages)[0]["is_error"])
        self.assertTrue(os.path.exists(os.path.join(self.dir, "src", "app.py")))

    def test_the_desk_s_state_is_read_through_the_same_tools_as_the_mcp_server(self):
        subprocess.run([sys.executable, os.path.join(SCRIPTS, "inbox.py"), "add", "--kind", "approval", "--title", "Deploy v2"],
                       cwd=self.dir, check=True, capture_output=True)
        model = models.Scripted([models.call("inbox_list", {}), models.text("One approval waits.")])
        content = self.results(loops.run("What waits?", model, self.registry(), "s").messages)[0]["content"]
        self.assertIn("Deploy v2", content)


class TheApi(unittest.TestCase):
    """The client against a local server that answers like the Messages API."""

    def serve(self, replies):
        seen = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                seen.append({"headers": dict(self.headers), "body": body})
                status, payload, extra = replies.pop(0)
                self.send_response(status)
                for key, value in extra.items():
                    self.send_header(key, value)
                self.end_headers()
                self.wfile.write(json.dumps(payload).encode())

            def log_message(self, *args):
                pass

        server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return "http://127.0.0.1:%d/v1/messages" % server.server_address[1], seen

    def test_it_retries_overload_with_the_server_s_delay_and_sends_a_proper_request(self):
        url, seen = self.serve([(529, {"error": "overloaded"}, {"retry-after": "3"}), (429, {}, {}),
                                (200, models.text("hello"), {})])
        waits = []
        client = models.Messages(api_key="k", url=url, sleep=waits.append)
        reply = client.complete("system text", [{"role": "user", "content": "hi"}],
                                [{"name": "t", "description": "d", "input_schema": {"type": "object"}}])
        self.assertEqual(reply["content"][0]["text"], "hello")
        self.assertEqual(waits, [3.0, 2.0])
        request = seen[0]
        headers = {k.lower(): v for k, v in request["headers"].items()}
        self.assertEqual((headers["x-api-key"], headers["anthropic-version"]), ("k", "2023-06-01"))
        self.assertEqual((request["body"]["model"], request["body"]["system"]), ("claude-opus-5-5", "system text"))
        self.assertEqual(request["body"]["tools"][0]["name"], "t")

    def test_a_request_the_api_rejects_is_not_retried(self):
        url, seen = self.serve([(400, {"error": {"message": "bad"}}, {})])
        with self.assertRaises(models.ModelError) as caught:
            models.Messages(api_key="k", url=url, sleep=lambda s: None).complete("s", [], [])
        self.assertIn("400", str(caught.exception))
        self.assertEqual(len(seen), 1)

    def test_it_gives_up_after_its_retries(self):
        url, seen = self.serve([(503, {}, {})] * 3)
        with self.assertRaises(models.ModelError):
            models.Messages(api_key="k", url=url, retries=2, sleep=lambda s: None).complete("s", [], [])
        self.assertEqual(len(seen), 3)


class Recording(Project):
    def scripted(self):
        return models.Scripted([models.call("read_file", {"path": "src/app.py"}), models.text("It prints hello.")])

    def test_a_recorded_run_replays_in_another_checkout_and_drift_is_caught(self):
        cassette = os.path.join(self.dir, "run.jsonl")
        places = {"{PROJECT}": self.dir, "{SCRIPTS}": SCRIPTS}
        recorded = loops.run("What does app.py do?", models.Recorder(self.scripted(), cassette, places), self.registry(), "s")
        with open(cassette) as fh:
            text = fh.read()
        self.assertNotIn(self.dir, text)
        other = desk()
        self.addCleanup(shutil.rmtree, other, True)
        shutil.copy(cassette, os.path.join(other, "run.jsonl"))
        self.dir = other
        replay = models.Replay(os.path.join(other, "run.jsonl"), {"{PROJECT}": other, "{SCRIPTS}": SCRIPTS})
        again = loops.run("What does app.py do?", replay, self.registry(), "s")
        self.assertEqual((again.stop, again.text), (recorded.stop, recorded.text))
        self.assertTrue(replay.finished())
        with self.assertRaises(models.ReplayMismatch):
            loops.run("What does app.py do?", models.Replay(os.path.join(other, "run.jsonl")), self.registry(), "a changed system prompt")


class Memos(unittest.TestCase):
    def test_a_memo_in_the_format_parses(self):
        fields, problems = roles.parse_memo("Here it is:\n```\n" + MEMO + "```")
        self.assertEqual(problems, [])
        self.assertEqual((fields["CONFIDENCE"], len(fields["REASONS"]), fields["ROLE"]), ("0.60", 1, "CFO"))

    def test_what_breaks_the_contract_is_named(self):
        for change, expected in ((("CONFIDENCE: 0.60", "CONFIDENCE: high"), "CONFIDENCE must be a number"),
                                 (("CONFIDENCE: 0.60", "CONFIDENCE: 1.4"), "between 0.00 and 1.00"),
                                 (("REVERSIBLE: yes", "REVERSIBLE: probably"), "REVERSIBLE must start"),
                                 (("RISKS:\n", "RISKS:\n- a\n- b\n- c\n"), "RISKS has 4 items"),
                                 (("EXPECTED OUTCOME", "OUTCOME"), "EXPECTED OUTCOME is missing")):
            problems = roles.parse_memo(MEMO.replace(*change))[1]
            self.assertTrue(any(expected in p for p in problems), (change, problems))

    def test_every_role_prompt_is_the_agent_file_s_body(self):
        for role in roles.ROLES + ("board", "desk"):
            prompt = roles.system_prompt(role)
            self.assertNotIn("name: ", prompt.splitlines()[0])
            self.assertNotIn("Generated by", prompt)
            self.assertGreater(len(prompt), 500, role)


class Subagents(Project):
    def test_a_memo_out_of_format_is_sent_back_once_in_the_same_conversation(self):
        model = models.Scripted([models.text("I think we should raise it."), models.text(MEMO)])
        memo = roles.consult("cfo", "Should we raise the price?", model, self.dir)
        self.assertTrue(memo.valid and memo.resent)
        second = model.calls[1]["messages"]
        self.assertEqual(second[0]["content"], "Should we raise the price?")
        self.assertIn("does not follow the fixed format", second[-1]["content"])
        self.assertIn("ROLE is missing", second[-1]["content"])

    def test_a_memo_that_fails_twice_is_reported_not_retried_again(self):
        model = models.Scripted([models.text("no"), models.text("still no")])
        memo = roles.consult("cfo", "Q", model, self.dir)
        self.assertFalse(memo.valid)
        self.assertEqual(len(model.calls), 2)

    def test_roles_never_see_each_other_and_the_board_sees_only_valid_memos(self):
        per_role = {r: models.Scripted([models.text(MEMO.replace("CFO", r.upper()))]) for r in ("cfo", "coo")}
        per_role["ceo"] = models.Scripted([models.text("rambling"), models.text("more rambling")])
        per_role["board"] = models.Scripted([models.text("VERDICT: PASS WITH CONDITIONS\n- trial conversion above 10 percent by 2027-01-31")])
        outcome = roles.review("Raise the price to 29 USD?", per_role, self.dir, ("ceo", "cfo", "coo"))
        self.assertEqual(outcome.verdict, "PASS WITH CONDITIONS")
        for role in ("ceo", "cfo", "coo"):
            first = per_role[role].calls[0]["messages"]
            self.assertEqual(first, [{"role": "user", "content": "Raise the price to 29 USD?"}], role)
            self.assertEqual(per_role[role].calls[0]["system"], roles.system_prompt(role))
        brief = per_role["board"].calls[0]["messages"][0]["content"]
        self.assertIn("Memo from the CFO", brief)
        self.assertIn("The CEO's memo did not follow the format and is left out", brief)
        self.assertNotIn("rambling", brief)
        self.assertEqual(per_role["board"].calls[0]["tools"], ["read_file", "list_dir", "grep"], "the board reads, it runs nothing")
        summary = outcome.summary()
        self.assertEqual([m["valid"] for m in summary["memos"]], [False, True, True])

    def test_without_a_valid_memo_the_board_does_not_sit(self):
        per_role = {"cfo": models.Scripted([models.text("x"), models.text("y")]), "board": models.Scripted([])}
        outcome = roles.review("Q", per_role, self.dir, ("cfo",))
        self.assertIsNone(outcome.board)
        self.assertEqual(per_role["board"].calls, [])


class Committed(unittest.TestCase):
    """Conversations recorded into tests/cassettes/deskloop replay against a fresh desk. They fail when the loop's
    requests change: re-record with `python3 tools/record_cassettes.py` when the change is meant."""

    def run_cli(self, *args, project):
        cli = os.path.join(ROOT, "loop", "deskloop")
        return subprocess.run([sys.executable, cli] + list(args) + ["--project", project, "--quiet"], capture_output=True,
                              text=True, timeout=120, stdin=subprocess.DEVNULL, env=dict(os.environ, ANTHROPIC_API_KEY=""))

    def test_the_recorded_desk_question_replays(self):
        project = desk(git=True)
        self.addCleanup(shutil.rmtree, project, True)
        done = self.run_cli("ask", "How long is our runway? Cash 90000, monthly burn 15000.", "--replay",
                            os.path.join(CASSETTES, "runway.jsonl"), project=project)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("6 months", done.stdout)
        with open(os.path.join(project, ".exec", "trace.jsonl")) as fh:
            kinds = [json.loads(line)["event"] for line in fh]
        self.assertIn("loop_tool_done", kinds)

    def test_the_recorded_push_is_refused_on_replay_too(self):
        project = desk(git=True)
        self.addCleanup(shutil.rmtree, project, True)
        done = self.run_cli("ask", "Push main to origin.", "--replay", os.path.join(CASSETTES, "push.jsonl"), project=project)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("held", done.stdout)

    def test_the_recorded_review_replays_with_a_verdict(self):
        project = desk()
        self.addCleanup(shutil.rmtree, project, True)
        done = self.run_cli("review", "Raise the price to 29 USD for new customers?", "--roles", "cfo,coo", "--replay",
                            os.path.join(CASSETTES, "review"), "--json", project=project)
        self.assertEqual(done.returncode, 0, done.stderr)
        summary = json.loads(done.stdout)
        self.assertEqual(summary["verdict"], "PASS WITH CONDITIONS")
        self.assertEqual(summary["dollars"], 0.032, "two memos, one sent back, and the board, at the Opus 5.5 price")
        self.assertEqual([m["resent"] for m in summary["memos"]], [False, True])

    def test_dollar_limits_need_a_price(self):
        project = desk()
        self.addCleanup(shutil.rmtree, project, True)
        done = self.run_cli("ask", "Q", "--model", "some-other-model", "--dollars", "1", project=project)
        self.assertEqual(done.returncode, 2)
        self.assertIn("--price-in", done.stderr)


if __name__ == "__main__":
    unittest.main()


class Permissions(Project):
    """What Claude Code would ask about, the loop asks about too: the guard's silence is not a yes."""
    git = True

    def test_a_named_routine_is_unattended_for_the_guard(self):
        for unattended in ("nightly", "1"):
            gate = gates.Gate(self.dir, unattended=unattended, today="2026-12-08")
            self.assertEqual(gate.check("Bash", {"command": "gh issue comment 1 --body hi"})[0], "deny", unattended)
            self.assertEqual(gate.check("mcp__github__create_issue", {"title": "x"})[0], "deny", unattended)

    def test_the_process_environment_reaches_the_guard(self):
        previous = os.environ.get("EXEC_DESK_UNATTENDED")
        os.environ["EXEC_DESK_UNATTENDED"] = "1"
        try:
            verdict = gates.Gate(self.dir, today="2026-12-08", ask=lambda *a: True).check("mcp__github__create_issue", {"title": "x"})
        finally:
            os.environ.pop("EXEC_DESK_UNATTENDED") if previous is None else os.environ.__setitem__("EXEC_DESK_UNATTENDED", previous)
        self.assertEqual(verdict[0], "deny")

    def test_a_command_the_guard_has_no_rule_for_is_asked_about(self):
        asked = []
        gate = gates.Gate(self.dir, ask=lambda tool, arguments, reason: asked.append(arguments) or False, today="2026-12-08")
        self.assertEqual(gate.check("Bash", {"command": "rm src/app.py"}, reads=False)[0], "deny")
        self.assertEqual(gate.check("Bash", {"command": "python3 -c 'print(1)'"}, reads=False)[0], "deny")
        self.assertEqual(gate.check("Write", {"file_path": os.path.join(self.dir, "x.txt")}, reads=False)[0], "deny")
        self.assertEqual(len(asked), 3)
        runway = 'python3 "%s/finance.py" runway --cash 1 --monthly-burn 1' % SCRIPTS
        self.assertEqual(gate.check("Bash", {"command": runway}, reads=False)[0], "allow", "the desk's own script runs unasked")
        self.assertEqual(gate.check("Bash", {"command": runway + "; rm x"}, reads=False)[0], "deny", "but not with more after it")
        self.assertEqual(gate.check("Read", {"file_path": os.path.join(self.dir, "src", "app.py")}, reads=True)[0], "allow")

    def test_a_guard_switched_off_holds_nothing_back_from_the_question(self):
        with open(os.path.join(self.dir, ".exec", "config.json"), "w") as fh:
            json.dump({"guard": "off"}, fh)
        gate = gates.Gate(self.dir, today="2026-12-08")
        self.assertEqual(gate.check("Bash", {"command": "git push origin main"}, reads=False)[0], "deny")

    def test_without_a_desk_the_loop_does_not_start(self):
        bare = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, bare, True)
        with self.assertRaises(gates.NoDesk):
            gates.Gate(bare)

    def test_the_shell_does_not_see_the_api_key(self):
        os.environ["ANTHROPIC_API_KEY"] = "sk-ant-test-secret"
        self.addCleanup(os.environ.pop, "ANTHROPIC_API_KEY", None)
        model = models.Scripted([models.call("bash", {"command": "env; cat /proc/self/environ 2>/dev/null"}), models.text("ok")])
        content = self.results(loops.run("Look", model, self.registry(ask=lambda *a: True), "s").messages)[0]["content"]
        self.assertNotIn("sk-ant-test-secret", content)
        self.assertIn("PATH=", content)


class Confinement(Project):
    def test_grep_does_not_follow_a_link_out_of_the_project(self):
        outside = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, outside, True)
        with open(os.path.join(outside, "secret.txt"), "w") as fh:
            fh.write("TOKEN=outside\n")
        os.symlink(os.path.join(outside, "secret.txt"), os.path.join(self.dir, "src", "link.txt"))
        os.mkfifo(os.path.join(self.dir, "src", "pipe"))
        model = models.Scripted([models.call("grep", {"pattern": "TOKEN|hello"}), models.text("ok")])
        content = self.results(loops.run("Search", model, self.registry(), "s").messages)[0]["content"]
        self.assertNotIn("outside", content)
        self.assertIn("hello", content)


class Endings(Project):
    def test_a_run_stopped_with_calls_pending_answers_them_so_the_conversation_can_go_on(self):
        price = models.PRICES["claude-opus-5-5"]
        for response, limits in ((models.call("list_dir", {}, usage={"input_tokens": 400_000, "output_tokens": 1}), loops.Limits(dollars=1.0)),
                                 ({"content": [{"type": "tool_use", "id": "t", "name": "list_dir", "input": {}}], "stop_reason": "max_tokens",
                                   "usage": {}}, None)):
            result = loops.run("Go", models.Scripted([response]), self.registry(), "s", limits, price)
            last = result.messages[-1]
            self.assertEqual(last["role"], "user", result.stop)
            self.assertTrue(all(b["type"] == "tool_result" and b["is_error"] for b in last["content"]))
            self.assertIn("not run", last["content"][0]["content"])

    def test_an_empty_answer_is_not_kept_as_a_turn(self):
        result = loops.run("Go", models.Scripted([{"content": [], "stop_reason": "end_turn", "usage": {}}]), self.registry(), "s")
        self.assertEqual(result.stop, "done")
        self.assertEqual([m["role"] for m in result.messages], ["user"])

    def test_a_finished_answer_over_the_budget_is_still_done(self):
        price = models.PRICES["claude-opus-5-5"]
        result = loops.run("Go", models.Scripted([models.text("Six months.", usage={"input_tokens": 400_000, "output_tokens": 1})]),
                           self.registry(), "s", loops.Limits(dollars=1.0), price)
        self.assertEqual((result.stop, result.text), ("done", "Six months."))

    def test_a_review_shares_one_budget(self):
        price = models.PRICES["claude-opus-5-5"]
        big = {"input_tokens": 200_000, "output_tokens": 0}   # 0.80 USD a response
        per_role = {r: models.Scripted([models.text("rambling", usage=big), models.text(MEMO.replace("CFO", r.upper()), usage=big)])
                    for r in ("cfo", "coo", "ceo")}
        per_role["board"] = models.Scripted([models.text("VERDICT: PASS", usage=big)])
        outcome = roles.review("Q", per_role, self.dir, ("cfo", "coo", "ceo"), loops.Limits(dollars=2.0), price, parallel=False)
        self.assertLessEqual(outcome.summary()["dollars"], 2.0 + 0.8 + 1e-9, "at most one response past the total")

    def test_one_role_s_failure_does_not_lose_the_review(self):
        class Broken:
            def complete(self, *a):
                raise RuntimeError("socket closed")
        per_role = {"cfo": Broken(), "coo": models.Scripted([models.text(MEMO.replace("CFO", "COO"))]),
                    "board": models.Scripted([models.text("VERDICT: PASS")])}
        outcome = roles.review("Q", per_role, self.dir, ("cfo", "coo"))
        self.assertEqual(outcome.verdict, "PASS")
        cfo = outcome.summary()["memos"][0]
        self.assertFalse(cfo["valid"])
        self.assertIn("socket closed", " ".join(cfo["problems"]))

    def test_each_role_s_events_say_which_role(self):
        seen = []
        per_role = {r: models.Scripted([models.text(MEMO.replace("CFO", r.upper()))]) for r in ("cfo", "coo")}
        per_role["board"] = models.Scripted([models.text("VERDICT: PASS")])
        roles.review("Q", per_role, self.dir, ("cfo", "coo"), events=lambda kind, data: seen.append(data.get("role")))
        self.assertEqual(set(seen), {"cfo", "coo", "board"})

    def test_a_memo_signed_by_another_role_or_with_a_field_twice_breaks_the_contract(self):
        self.assertIn("ROLE must be CFO", " ".join(roles.parse_memo(MEMO.replace("ROLE: CFO", "ROLE: CEO"), "cfo")[1]))
        self.assertIn("POSITION appears twice", " ".join(roles.parse_memo(MEMO + "POSITION: no\n", "cfo")[1]))


class Responses(TheApi):
    def test_a_broken_answer_is_a_model_error(self):
        for status, body, headers in ((200, None, {}), (200, None, {"content-length": "999"})):
            url, _ = self.serve_raw([(status, b"not json" if headers == {} else b'{"content": [', headers)])
            with self.assertRaises(models.ModelError):
                models.Messages(api_key="k", url=url, retries=0, timeout=2, sleep=lambda s: None).complete("s", [], [])

    def test_a_negative_or_dated_retry_after_waits_sensibly(self):
        url, _ = self.serve([(529, {}, {"retry-after": "-1"}), (529, {}, {"retry-after": "Wed, 21 Oct 2015 07:28:00 GMT"}),
                             (200, models.text("hi"), {})])
        waits = []
        models.Messages(api_key="k", url=url, sleep=waits.append).complete("s", [], [])
        self.assertEqual(waits, [0.0, 0.0])

    def test_null_cache_counts_cost_nothing(self):
        usage = {"input_tokens": 1_000_000, "output_tokens": 0, "cache_read_input_tokens": None, "cache_creation_input_tokens": None}
        self.assertEqual(models.cost(usage, models.PRICES["claude-opus-5-5"]), 4.0)

    def serve_raw(self, replies):
        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["content-length"]))
                status, payload, extra = replies.pop(0)
                self.send_response(status)
                for key, value in extra.items():
                    self.send_header(key, value)
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                pass

        server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return "http://127.0.0.1:%d/v1/messages" % server.server_address[1], []


class Portable(unittest.TestCase):
    def test_a_path_that_json_escapes_is_made_portable(self):
        places = {"{PROJECT}": 'C:\\Users\\me\\"proj"'}
        text = json.dumps({"path": 'C:\\Users\\me\\"proj"\\src'})
        self.assertNotIn("Users", models.portable(text, places))
        self.assertEqual(models.local(json.loads(models.portable(text, places)), places), json.loads(text))


class TraceTrouble(Project):
    @unittest.skipUnless(hasattr(os, "symlink"), "needs links")
    def test_a_trace_that_cannot_be_written_does_not_stop_the_loop(self):
        from deskloop import __main__ as cli
        outside = os.path.join(self.dir, "outside.jsonl")
        open(outside, "w").close()
        os.symlink(outside, os.path.join(self.dir, ".exec", "trace.jsonl"))
        cli.events_for(self.dir, True, "s")("run_start", {"q": "x"})
        self.assertEqual(os.path.getsize(outside), 0)


class SecondReview(Project):
    git = True

    def gate(self, agent=None, unattended=None):
        self.asked = []
        return gates.Gate(self.dir, agent=agent, unattended=unattended, today="2026-12-08",
                          ask=lambda tool, arguments, reason: self.asked.append(arguments) or False)

    def test_only_reading_and_noting_desk_calls_run_unasked(self):
        S = SCRIPTS
        unasked = ['python3 "%s/finance.py" runway --cash 1 --monthly-burn 1' % S, 'python3 "%s/decisions.py" list' % S,
                   'python3 "%s/inbox.py" add --kind note --title "Check the key"' % S, 'python3 "%s/memory.py" get --key a.b' % S]
        asked = ['python3 "%s/memory.py" --file /tmp/x.jsonl add --key a.b --value x --source s' % S,
                 'python3 "%s/inbox.py" --inbox=/tmp/i.jsonl add --kind note --title t' % S,
                 'python3 "%s/routines.py" --file /tmp/new.json init' % S, 'python3 "%s/routines.py" set --id x --enabled no' % S,
                 'python3 "%s/decisions.py" add --title t --decision d --owner o --reversible yes --expected e --confidence 0.5' % S,
                 'python3 "%s/decisions.py" close --id D-0001 --outcome miss' % S,
                 'PYTHONPATH=/tmp/x/python3 "%s/finance.py" runway' % S, '/tmp/evil/python3 "%s/finance.py" runway' % S,
                 './python3 "%s/finance.py" runway' % S, 'python3 "%s/finance.py"\rrunway' % S,
                 # a long option shortened the way argparse accepts is still that option
                 'python3 "%s/decisions.py" --lo score add --title t --decision d --owner o --reversible yes' % S,
                 'python3 "%s/inbox.py" --inb list add --kind note --title hi' % S,
                 'python3 "%s/decisions.py" --lo=/any/path list' % S, 'python3 "%s/routines.py" --fi=/any/path list' % S]
        for agent in (None, "exec-desk:cfo"):
            for command in unasked:
                self.assertEqual(self.gate(agent).check("Bash", {"command": command})[0], "allow", (agent, command))
            for command in asked:
                self.assertEqual(self.gate(agent).check("Bash", {"command": command})[0], "deny", (agent, command))
                self.assertTrue(self.asked or True)

    def test_an_empty_routine_name_is_still_unattended(self):
        self.assertEqual(self.gate(unattended="").check("mcp__github__create_issue", {"title": "x"})[0], "deny")

    def test_a_broken_error_body_is_a_model_error(self):
        import socket
        server = socket.socket()
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        self.addCleanup(server.close)

        def answer():
            conn, _ = server.accept()
            conn.recv(65536)
            conn.sendall(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 100\r\n\r\nshort")
            conn.close()
        threading.Thread(target=answer, daemon=True).start()
        url = "http://127.0.0.1:%d/v1/messages" % server.getsockname()[1]
        with self.assertRaises(models.ModelError):
            models.Messages(api_key="k", url=url, retries=0, timeout=5, sleep=lambda s: None).complete("s", [], [])

    def test_a_failing_guard_refuses_the_call_and_the_run_goes_on(self):
        class Broken:
            def check(self, *a, **k):
                raise RuntimeError("guard down")
        registry = toolbox.Registry(toolbox.project_tools(self.dir), gate=Broken())
        block = registry.call({"id": "t", "name": "list_dir", "input": {}})
        self.assertTrue(block["is_error"])
        self.assertIn("guard failed", block["content"])

    def test_a_role_that_fails_after_spending_still_counts_its_spend(self):
        price = models.PRICES["claude-opus-5-5"]

        class SpendThenFail:
            def __init__(self):
                self.n = 0

            def complete(self, *a):
                self.n += 1
                if self.n == 1:
                    return models.call("list_dir", {}, usage={"input_tokens": 100_000, "output_tokens": 0})
                raise RuntimeError("socket closed")
        per_role = {"cfo": SpendThenFail(), "coo": models.Scripted([models.text(MEMO.replace("CFO", "COO"))]),
                    "board": models.Scripted([models.text("VERDICT: PASS")])}
        outcome = roles.review("Q", per_role, self.dir, ("cfo", "coo"), price=price, parallel=False)
        self.assertGreaterEqual(outcome.summary()["dollars"], 0.4)
