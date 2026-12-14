import json, os, shlex, subprocess, sys, tempfile, unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(ROOT, "skills", "exec-desk", "scripts")
sys.path.insert(0, os.path.join(ROOT, "hooks"))
sys.path.insert(0, SCRIPTS)
import decisions, guard, session  # noqa: E402

TODAY = "2026-12-07"


def bash(command):
    return "Bash", {"command": command}


def decision(**over):
    body = {"type": "decision", "id": "D-0001", "date": TODAY, "title": "Ship", "decision": "Deploy v2", "owner": "ana",
            "proposed_by": "cto", "reversible": False, "expected": "No rollback within a week", "confidence": 0.8,
            "review": "2026-12-14", "covers": ["deploy-prod"], "valid_until": "2026-12-31", "dissent": []}
    body.update(over)
    return body


class Classify(unittest.TestCase):
    def test_ordinary_commands_pass(self):
        for c in ["git status", "git push origin feature/x", "npm test", "ls -la", "rm notes.txt", "vercel",
                  'git commit -m "push main later"']:
            self.assertEqual(guard.classify(*bash(c)), [], c)

    def test_irreversible_commands_are_classified(self):
        cases = {"git push --force origin feature/x": ["force-push"], "git push origin main": ["push-main"],
                 "gh pr merge 12 --squash": ["push-main"], "vercel deploy --prod": ["deploy-prod"],
                 "railway up": ["deploy-prod"], "npm publish": ["publish-package"],
                 "terraform apply -auto-approve": ["infra-apply"], "alembic upgrade head": ["db-migrate"],
                 "rm -rf build": ["delete-data"], "psql -c 'DROP TABLE users'": ["delete-data"]}
        for command, kinds in cases.items():
            self.assertEqual(guard.classify(*bash(command)), kinds, command)

    def test_one_command_can_be_several_kinds(self):
        self.assertEqual(guard.classify(*bash("git push -f origin main")), ["force-push", "push-main"])

    def test_other_tools_pass(self):
        self.assertEqual(guard.classify("Write", {"file_path": "a.txt", "content": "git push origin main"}), [])
        self.assertEqual(guard.classify("Bash", None), [])

    def test_extra_rules_classify_other_tools(self):
        extra = [{"kind": "deploy-prod", "tool": "^mcp__Vercel__create_deployment$"},
                 {"kind": "db-migrate", "tool": "^mcp__Supabase__execute_sql$", "pattern": "(?i)drop\\s+table"}]
        self.assertEqual(guard.classify("mcp__Vercel__create_deployment", {"target": "production"}, extra), ["deploy-prod"])
        self.assertEqual(guard.classify("mcp__Supabase__execute_sql", {"query": "drop table t"}, extra), ["db-migrate"])
        self.assertEqual(guard.classify("mcp__Supabase__execute_sql", {"query": "select 1"}, extra), [])

    def test_broken_extra_rules_are_ignored(self):
        extra = [{"kind": "not-a-kind", "tool": ".*"}, {"kind": "spend", "tool": "("}, "nonsense", {"kind": "spend"}]
        self.assertEqual(guard.classify("mcp__Stripe__stripe_api_write", {}, extra), [])


class Verdict(unittest.TestCase):
    def rows(self, **over):
        return [dict(decision(**over), status="open", outcome=None)]

    def test_open_decision_covers_its_kind(self):
        v = guard.verdict(*bash("vercel deploy --prod"), self.rows(), TODAY)
        self.assertEqual((v["action"], v["covered"]), ("pass", [{"kind": "deploy-prod", "id": "D-0001"}]))

    def test_expired_closed_or_other_kind_does_not_cover(self):
        for rows in (self.rows(valid_until="2026-12-01"), [dict(decision(), status="closed", outcome="hit")],
                     self.rows(covers=["db-migrate"])):
            v = guard.verdict(*bash("vercel deploy --prod"), rows, TODAY)
            self.assertEqual((v["action"], v["uncovered"]), ("hold", ["deploy-prod"]))

    def test_every_kind_must_be_covered(self):
        v = guard.verdict(*bash("git push -f origin main"), self.rows(covers=["push-main"]), TODAY)
        self.assertEqual((v["action"], v["uncovered"]), ("hold", ["force-push"]))


class DeskCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = os.path.realpath(self.tmp.name)
        os.makedirs(os.path.join(self.dir, ".exec"))
        self.log = os.path.join(self.dir, ".exec", "decisions.jsonl")

    def tearDown(self):
        self.tmp.cleanup()

    def payload(self, tool="Bash", tool_input=None, **extra):
        return {"hook_event_name": "PreToolUse", "tool_name": tool, "cwd": self.dir, "session_id": "s1",
                "tool_input": tool_input if tool_input is not None else {"command": "vercel deploy --prod"}, **extra}

    def config(self, **values):
        with open(os.path.join(self.dir, ".exec", "config.json"), "w", encoding="utf-8") as fh:
            json.dump(values, fh)

    def trace(self):
        path = os.path.join(self.dir, ".exec", "trace.jsonl")
        if not os.path.exists(path):
            return []
        with open(path, encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]


class Decide(DeskCase):
    def test_project_without_a_desk_is_left_alone(self):
        with tempfile.TemporaryDirectory() as bare:
            self.assertIsNone(guard.decide(dict(self.payload(), cwd=bare), bare, TODAY))

    def test_uncovered_action_asks_by_default(self):
        out = guard.decide(self.payload(), self.dir, TODAY)["hookSpecificOutput"]
        self.assertEqual((out["hookEventName"], out["permissionDecision"]), ("PreToolUse", "ask"))
        self.assertIn("deploy-prod", out["permissionDecisionReason"])

    def test_modes(self):
        self.config(guard="block")
        self.assertEqual(guard.decide(self.payload(), self.dir, TODAY)["hookSpecificOutput"]["permissionDecision"], "deny")
        self.config(guard="note")
        out = guard.decide(self.payload(), self.dir, TODAY)["hookSpecificOutput"]
        self.assertNotIn("permissionDecision", out)
        self.assertIn("deploy-prod", out["additionalContext"])
        self.config(guard="off")
        self.assertIsNone(guard.decide(self.payload(), self.dir, TODAY))

    def test_covered_action_passes_and_is_traced(self):
        decisions.append(self.log, decision())
        self.assertIsNone(guard.decide(self.payload(), self.dir, TODAY))
        events = self.trace()
        self.assertEqual((events[-1]["event"], events[-1]["data"]["action"]), ("guard", "authorised"))
        self.assertEqual(events[-1]["data"]["decisions"], ["D-0001"])

    def test_held_action_is_traced_without_the_command_text(self):
        guard.decide(self.payload(tool_input={"command": "vercel deploy --prod --token SECRET123"}), self.dir, TODAY)
        raw = json.dumps(self.trace())
        self.assertIn('"hold"', raw)
        self.assertNotIn("SECRET123", raw)

    def test_broken_log_covers_nothing(self):
        decisions.append(self.log, decision())
        with open(self.log, encoding="utf-8") as fh:
            text = fh.read().replace("Deploy v2", "Deploy v3")
        with open(self.log, "w", encoding="utf-8") as fh:
            fh.write(text)
        out = guard.decide(self.payload(), self.dir, TODAY)["hookSpecificOutput"]
        self.assertEqual(out["permissionDecision"], "ask")
        self.assertIn("failed verification", out["permissionDecisionReason"])

    def test_extra_rules_come_from_config(self):
        self.config(extra_rules=[{"kind": "deploy-prod", "tool": "^mcp__Railway__redeploy$"}])
        out = guard.decide(self.payload("mcp__Railway__redeploy", {"service": "api"}), self.dir, TODAY)
        self.assertEqual(out["hookSpecificOutput"]["permissionDecision"], "ask")

    def test_desk_agents_never_run_irreversible_actions_even_when_covered(self):
        decisions.append(self.log, decision())
        for agent in ("exec-desk:cto", "exec-desk:desk"):
            out = guard.decide(self.payload(agent_type=agent), self.dir, TODAY)["hookSpecificOutput"]
            self.assertEqual(out["permissionDecision"], "deny", agent)

    def test_desk_agents_write_only_inside_the_desk(self):
        deny = lambda path, agent="exec-desk:desk": guard.decide(
            self.payload("Write", {"file_path": path, "content": "x"}, agent_type=agent), self.dir, TODAY)
        self.assertEqual(deny(os.path.join(self.dir, "src", "app.py"))["hookSpecificOutput"]["permissionDecision"], "deny")
        self.assertEqual(deny("src/app.py")["hookSpecificOutput"]["permissionDecision"], "deny")
        self.assertEqual(deny(os.path.join(self.dir, ".exec", "..", "src", "a.py"))["hookSpecificOutput"]["permissionDecision"], "deny")
        self.assertIsNone(deny(os.path.join(self.dir, ".exec", "company.md")))
        self.assertIsNone(deny(".exec/notes/week.md"))
        self.assertIsNone(deny(os.path.join(self.dir, ".claude", "agent-memory", "desk", "MEMORY.md")))
        self.assertIsNone(deny(os.path.join(self.dir, "src", "app.py"), agent="Explore"))
        self.assertIsNone(guard.decide(self.payload("Write", {"file_path": "src/app.py", "content": "x"}), self.dir, TODAY))

    def test_the_reviewer_reads_and_the_publisher_writes_only_drafts(self):
        decide = lambda tool, tool_input, agent: guard.decide(self.payload(tool, tool_input, agent_type=agent), self.dir, TODAY)
        write = lambda path, agent: decide("Write", {"file_path": path, "content": "x"}, agent)
        verdict = lambda out: out and out["hookSpecificOutput"]["permissionDecision"]
        draft = os.path.join(self.dir, ".exec", "drafts", "posts", "2027-01-12-calibration", "x.md")
        self.assertIsNone(write(draft, "exec-desk:publisher"))
        self.assertIsNone(write(".exec/drafts/posts/2027-01-12-calibration/sources.md", "exec-desk:publisher"))
        for path in (os.path.join(self.dir, ".exec", "company.md"), os.path.join(self.dir, ".exec", "drafts", "memo.md"),
                     os.path.join(self.dir, ".exec", "drafts", "posts", "..", "x.md"), os.path.join(self.dir, "paper", "main.tex")):
            self.assertEqual(verdict(write(path, "exec-desk:publisher")), "deny", path)
        self.assertEqual(verdict(write(draft, "exec-desk:reviewer")), "deny", "the reviewer never writes")
        self.assertEqual(verdict(write(os.path.join(self.dir, "paper", "main.tex"), "exec-desk:reviewer")), "deny")
        for tool in ("mcp__Slack__slack_send_message", "mcp__claude_ai_X__get_posts", "WebFetch", "Agent", "Skill"):
            self.assertEqual(verdict(decide(tool, {}, "exec-desk:publisher")), "deny", tool)
        for tool in ("WebFetch", "Agent", "Write"):
            self.assertEqual(verdict(decide(tool, {}, "exec-desk:reviewer")), "deny", tool)
        self.assertIsNone(decide("Read", {"file_path": os.path.join(self.dir, "paper", "main.tex")}, "exec-desk:reviewer"))
        for agent in ("exec-desk:reviewer", "exec-desk:publisher"):
            self.assertIsNone(decide("Bash", {"command": "git log --oneline -20"}, agent), agent)
            self.assertIsNone(decide("Bash", {"command": "python3 %s list" % shlex.quote(os.path.join(ROOT, "skills", "exec-desk", "scripts", "posts.py"))}, agent), agent)
            self.assertEqual(verdict(decide("Bash", {"command": "rm paper/main.tex"}, agent)), "deny", agent)

    def test_the_reviewer_and_the_publisher_change_no_desk_state(self):
        scripts = os.path.join(ROOT, "skills", "exec-desk", "scripts")
        verdict = lambda command, agent: (guard.decide(self.payload(tool_input={"command": "python3 %s/%s" % (shlex.quote(scripts), command)},
                                                                    agent_type=agent), self.dir, TODAY) or {}).get(
            "hookSpecificOutput", {}).get("permissionDecision")
        for agent in ("exec-desk:reviewer", "exec-desk:publisher"):
            for command in ("routines.py remove --id weekly-review", "decisions.py add --title t --decision d --owner o",
                            "inbox.py add --kind note --title x", "memory.py add --key k --value v --source s",
                            "trace.py mark --start", "profile_project.py", "history.py"):
                self.assertEqual(verdict(command, agent), "deny", (agent, command))
            for command in ("posts.py check .exec/drafts/posts/a", "posts.py list", "decisions.py list", "memory.py list",
                            "finance.py runway --cash 1 --monthly-burn 1"):
                self.assertIsNone(verdict(command, agent), (agent, command))
            for command in ("cat src/models.py", "git log --oneline -- src/trace.py", "grep -n lr models.py"):
                self.assertIsNone(guard.decide(self.payload(tool_input={"command": command}, agent_type=agent), self.dir, TODAY),
                                  (agent, command))

    def test_a_routine_never_publishes_through_the_browser(self):
        self.config(guard="ask", unattended_tools=["mcp__claude-in-chrome__computer", "mcp__claude-in-chrome__navigate"])
        for tool in ("mcp__claude-in-chrome__computer", "mcp__claude-in-chrome__navigate", "mcp__claude-in-chrome__form_input"):
            out = guard.decide(self.payload(tool, {"action": "left_click"}), self.dir, TODAY, env={"EXEC_DESK_UNATTENDED": "1"})
            self.assertEqual(out["hookSpecificOutput"]["permissionDecision"], "deny", tool)
            self.assertIn("never publishes", out["hookSpecificOutput"]["permissionDecisionReason"])
        self.assertIsNone(guard.decide(self.payload("mcp__claude-in-chrome__get_page_text", {}), self.dir, TODAY, env={"EXEC_DESK_UNATTENDED": "1"}))
        acting = ("mcp__remote-devices__computer_left_click", "mcp__remote-devices__computer_type", "mcp__remote-devices__computer_batch",
                  "mcp__computer-use__left_click", "mcp__plugin_playwright_playwright__browser_click", "mcp__playwright-mcp__browser_type",
                  "mcp__Playwright__browser_click", "mcp__claude_in_chrome__computer", "mcp__chrome-devtools__click",
                  "mcp__chrome-devtools__evaluate_script", "mcp__browsermcp__browser_click", "mcp__Claude_Browser__browser_repl",
                  "mcp__remote-devices__Claude_Browser__browser_repl", "mcp__claude-in-chrome__javascript_tool",
                  "mcp__claude-in-chrome__tabs_create_mcp", "mcp__claude-in-chrome__upload_image")
        for config in ({"guard": "ask", "unattended": "ask", "unattended_tools": list(acting)}, {"guard": "off"}):
            self.config(**config)
            for tool in acting:
                out = guard.decide(self.payload(tool, {"action": "left_click"}), self.dir, TODAY, env={"EXEC_DESK_UNATTENDED": "1"})
                self.assertEqual((out or {}).get("hookSpecificOutput", {}).get("permissionDecision"), "deny", (config, tool))
        self.config(guard="ask")
        for tool in ("mcp__claude-in-chrome__tabs_context_mcp", "mcp__claude-in-chrome__read_page", "mcp__plugin_playwright_playwright__browser_snapshot"):
            self.assertFalse(guard.browser_acts(tool), tool)
        self.assertFalse(guard.browser_acts("mcp__Slack__slack_send_message"))
        self.assertTrue(guard.browser_acts("mcp__x_chrome__click_then_read_page"), "a read suffix after an action is no read")
        for agent in ("exec-desk:publisher", "exec-desk:reviewer", "exec-desk:desk"):
            out = guard.decide(self.payload("mcp__claude-in-chrome__computer", {"action": "left_click"}, agent_type=agent), self.dir, TODAY)
            self.assertEqual(out["hookSpecificOutput"]["permissionDecision"], "deny", agent)

    def test_only_the_operator_records_a_publication(self):
        record = "python3 %s record --dir .exec/drafts/posts/a --channel x --url https://x.com/a/status/1" % shlex.quote(os.path.join(ROOT, "skills", "exec-desk", "scripts", "posts.py"))
        verdict = lambda agent, **extra: (guard.decide(self.payload(tool_input={"command": record}, agent_type=agent, **extra),
                                                       self.dir, TODAY) or {}).get("hookSpecificOutput", {}).get("permissionDecision")
        self.assertEqual(verdict("exec-desk:publisher"), "deny")
        self.assertEqual(verdict("exec-desk:reviewer"), "deny")
        self.assertEqual(verdict("exec-desk:desk"), "ask")
        self.assertIsNone(guard.decide(self.payload(tool_input={"command": record}), self.dir, TODAY), "the operator may")
        log = os.path.join(self.dir, ".exec", "posts.jsonl")
        by_hand = guard.decide(self.payload("Write", {"file_path": log, "content": "{}"}, agent_type="exec-desk:desk"), self.dir, TODAY)
        self.assertEqual(by_hand["hookSpecificOutput"]["permissionDecision"], "deny")
        appended = guard.decide(self.payload(tool_input={"command": "echo '{}' >> .exec/posts.jsonl"}), self.dir, TODAY)
        self.assertEqual(appended["hookSpecificOutput"]["permissionDecision"], "ask")
        open(log, "w").close()
        wildcard = guard.decide(self.payload(tool_input={"command": "echo '{}' >> .exec/po*.jsonl"}), self.dir, TODAY)
        self.assertEqual(wildcard["hookSpecificOutput"]["permissionDecision"], "ask", "a wildcard reaches the record too")

    def test_hook_process_speaks_json_and_never_crashes(self):
        script = os.path.join(ROOT, "hooks", "guard.py")
        env = dict(os.environ, CLAUDE_PROJECT_DIR=self.dir)
        ok = subprocess.run([sys.executable, script], input=json.dumps(self.payload()), capture_output=True, text=True, env=env)
        self.assertEqual(ok.returncode, 0, ok.stderr)
        self.assertEqual(json.loads(ok.stdout)["hookSpecificOutput"]["permissionDecision"], "ask")
        quiet = subprocess.run([sys.executable, script], input=json.dumps(self.payload(tool_input={"command": "ls"})),
                               capture_output=True, text=True, env=env)
        self.assertEqual((quiet.returncode, quiet.stdout), (0, ""))
        junk = subprocess.run([sys.executable, script], input="not json", capture_output=True, text=True, env=env)
        self.assertEqual((junk.returncode, junk.stdout), (0, ""))


class Hardening(DeskCase):
    """Findings from an independent review of the hooks: each was a way past the guard."""

    def test_patterns_resist_simple_evasions(self):
        cases = {" " * 5000 + "; git push origin main": ["push-main"], "git push \\\n origin main": ["push-main"],
                 "git -C . push --force origin main": ["force-push", "push-main"],
                 "git push origin HEAD:main": ["push-main"], "git push origin refs/heads/main": ["push-main"],
                 "rm -r -f /data": ["delete-data"], "rm --recursive --force x": ["delete-data"], "rm -R old": ["delete-data"],
                 "find . -name '*.log' -delete": ["delete-data"], "git clean -fdx": ["delete-data"],
                 "git reset --hard HEAD~1": ["delete-data"], "psql -c 'delete from users'": ["delete-data"],
                 "psql -c 'DROP SCHEMA public'": ["delete-data"]}
        for command, kinds in cases.items():
            self.assertEqual(guard.classify(*bash(command)), kinds, command[-60:])
        for command in ("git push origin fix-main", "git push origin main-fix", "git push origin feature/main",
                        "rm -f notes.txt", "git reset HEAD~1"):
            self.assertEqual(guard.classify(*bash(command)), [], command)

    def test_a_command_too_long_to_scan_is_not_waved_through(self):
        self.assertEqual(guard.classify(*bash("ls " + "a" * 300000)), ["other"])

    def test_malformed_cover_values_cover_nothing(self):
        for bad in ({"covers": "xdeploy-prodx"}, {"covers": 5}, {"covers": None}, {"valid_until": 5}, {"covers": [5]}):
            rows = [dict(decision(**bad), status="open", outcome=None)]
            self.assertEqual(guard.verdict(*bash("vercel deploy --prod"), rows, TODAY)["action"], "hold", bad)

    def test_malformed_project_rules_do_not_disarm_the_guard(self):
        self.config(extra_rules=[{"kind": "other", "tool": "Bash", "pattern": 123}, {"kind": "other", "tool": 7}, 5])
        out = guard.decide(self.payload(tool_input={"command": "git push origin main"}), self.dir, TODAY)
        self.assertEqual(out["hookSpecificOutput"]["permissionDecision"], "ask")

    def test_an_unwritable_trace_does_not_let_the_action_through(self):
        os.makedirs(os.path.join(self.dir, ".exec", "trace.jsonl"))
        out = guard.decide(self.payload(), self.dir, TODAY)
        self.assertEqual(out["hookSpecificOutput"]["permissionDecision"], "ask")

    def test_an_internal_error_fails_closed(self):
        ask = guard.on_error(self.payload(), RuntimeError("boom"))["hookSpecificOutput"]
        self.assertEqual(ask["permissionDecision"], "ask")
        self.assertIn("boom", ask["permissionDecisionReason"])
        self.assertIsNone(guard.on_error(self.payload(tool_input={"command": "ls"}), RuntimeError("boom")))
        agent = guard.on_error(self.payload(tool_input={"command": "ls"}, agent_type="exec-desk:cfo"), RuntimeError("boom"))
        self.assertEqual(agent["hookSpecificOutput"]["permissionDecision"], "deny")

    def script(self, name):
        folder = (ROOT, "scripts") if name == "install_launcher.py" else (ROOT, "skills", "exec-desk", "scripts")
        return shlex.quote(os.path.join(*folder, name))

    def test_recording_an_authorisation_always_asks_the_operator(self):
        add = 'python3 %s add --title t --decision d --owner ana --reversible no --expected e --confidence 0.8 ' \
              '--review 2026-12-14 --covers push-main --valid-until 2026-12-10' % self.script("decisions.py")
        for agent in (None, "exec-desk:desk"):
            extra = {"agent_type": agent} if agent else {}
            out = guard.decide(self.payload(tool_input={"command": add}, **extra), self.dir, TODAY)["hookSpecificOutput"]
            self.assertEqual(out["permissionDecision"], "ask", agent)
            self.assertIn("authorises", out["permissionDecisionReason"])
        plain = add.replace(" --covers push-main --valid-until 2026-12-10", "").replace("--reversible no", "--reversible yes")
        self.assertIsNone(guard.decide(self.payload(tool_input={"command": plain}), self.dir, TODAY))
        self.assertIsNone(guard.decide(self.payload(tool_input={"command": plain}, agent_type="exec-desk:desk"), self.dir, TODAY))
        score = 'python3 %s score' % self.script("decisions.py")
        self.assertIsNone(guard.decide(self.payload(tool_input={"command": score}, agent_type="exec-desk:cfo"), self.dir, TODAY))

    def test_the_guard_s_own_files_are_not_changed_silently(self):
        config, log = os.path.join(self.dir, ".exec", "config.json"), self.log
        write = lambda path, **extra: guard.decide(self.payload("Write", {"file_path": path, "content": "{}"}, **extra), self.dir, TODAY)
        self.assertEqual(write(config, agent_type="exec-desk:desk")["hookSpecificOutput"]["permissionDecision"], "deny")
        self.assertEqual(write(config)["hookSpecificOutput"]["permissionDecision"], "ask", "creating it asks the operator")
        self.config(guard="ask")
        self.assertEqual(write(config)["hookSpecificOutput"]["permissionDecision"], "ask")
        self.assertEqual(write(config, agent_type="exec-desk:desk")["hookSpecificOutput"]["permissionDecision"], "deny")
        self.assertEqual(write(log)["hookSpecificOutput"]["permissionDecision"], "ask")
        self.assertEqual(write(log, agent_type="exec-desk:cfo")["hookSpecificOutput"]["permissionDecision"], "deny")
        shell = guard.decide(self.payload(tool_input={"command": "echo '{\"guard\":\"off\"}' > .exec/config.json"}), self.dir, TODAY)
        self.assertEqual(shell["hookSpecificOutput"]["permissionDecision"], "ask")
        self.assertIsNone(guard.decide(self.payload(tool_input={"command": "ls .exec"}), self.dir, TODAY))

    def agent_bash(self, command, agent="exec-desk:cfo"):
        return guard.decide(self.payload(tool_input={"command": command}, agent_type=agent), self.dir, TODAY)

    def test_desk_agents_may_run_the_desk_scripts_and_read_only_commands(self):
        for command in ('python3 %s runway --cash 120000 --monthly-burn 20000' % self.script("finance.py"),
                        "python3 %s stats" % self.script("trace.py"), "git log --oneline | head -20",
                        "ls -la src && cat README.md", 'grep -rn "stripe" . 2>/dev/null | wc -l',
                        'cd src && find . -name "*.py" | wc -l', "git -C . status", "git branch --show-current",
                        "cat a.md | python3 %s validate -" % self.script("memo.py"), "ls 2>&1 | head",
                        "sort a.txt | uniq -c | sort -rn | head -5", "git diff --stat HEAD~3",
                        "python3 %s show --role cfo" % self.script("models.py")):
            self.assertIsNone(self.agent_bash(command), command)

    def test_the_desk_may_refresh_its_history_and_nothing_can_redirect_it(self):
        script = self.script("history.py")
        for agent in ("exec-desk:desk", "exec-desk:cfo"):
            self.assertIsNone(self.agent_bash("python3 %s" % script, agent), agent)
            self.assertIsNone(self.agent_bash("python3 %s --max-kb 200" % script, agent), agent)
        for command in ("CLAUDE_PROJECT_DIR=/tmp/other python3 %s" % script,
                        "EXEC_DESK_HISTORY_HOME=/tmp/x python3 %s" % script,
                        "env CLAUDE_PROJECT_DIR=/tmp/other python3 %s" % script,
                        "export CLAUDE_PROJECT_DIR=/tmp/other && python3 %s" % script,
                        "python3 %s > /tmp/out.md" % script):
            out = self.agent_bash(command, "exec-desk:desk")
            self.assertIsNotNone(out, command)
            self.assertEqual(out["hookSpecificOutput"]["permissionDecision"], "deny", command)

    def test_desk_agents_may_run_nothing_else(self):
        for command in ("echo x > src/app.py", "python3 -c \"open('a','w')\"", "python3 /tmp/skills/exec-desk/scripts/finance.py",
                        "rm notes.txt", "git commit -m x", "ls $(rm -rf x)", "ls `id`", "cat a\nrm b", "find . -delete",
                        "find . -exec rm {} ;", "find . -maxdepth 0 -fprint0 src/app.py", "curl http://example.com", "ls &", "(ls)", "cat <<EOF", "git branch -D x",
                        "sed -i s/a/b/ f", 'ls "unterminated', "ls >> out.txt", "cat a | tee b", "git remote add x y", "",
                        "sort -o out.txt a", "sort --output=out.txt a", "git diff --output=x", "uniq a b", "tree -o x",
                        "git -c alias.x=!rm x", "cat a | xargs rm", "env X=1 rm a"):
            out = self.agent_bash(command)
            self.assertIsNotNone(out, command)
            self.assertEqual(out["hookSpecificOutput"]["permissionDecision"], "deny", command)

    def test_a_copied_script_outside_the_plugin_does_not_count(self):
        fake = os.path.join(self.dir, ".exec", "skills", "exec-desk", "scripts")
        os.makedirs(fake)
        with open(os.path.join(fake, "finance.py"), "w") as fh:
            fh.write("print('not the real one')\n")
        self.assertEqual(self.agent_bash("python3 .exec/skills/exec-desk/scripts/finance.py")["hookSpecificOutput"]["permissionDecision"], "deny")

    def test_the_operator_can_allow_more_agent_commands(self):
        self.config(agent_commands=["gh pr list", 5])
        self.assertIsNone(self.agent_bash("gh pr list --state open"))
        self.assertEqual(self.agent_bash("gh pr merge 1")["hookSpecificOutput"]["permissionDecision"], "deny")

    def test_a_project_agent_that_shares_a_short_name_is_not_a_desk_agent(self):
        self.assertIsNone(self.agent_bash("echo x > notes.txt", agent="cfo"))
        self.assertIsNone(guard.role_of("cfo"))
        self.assertEqual(guard.role_of("exec-desk:cfo"), "cfo")

    def test_text_inside_a_logged_decision_is_not_mistaken_for_a_command(self):
        add = 'python3 %s add --title Ship --decision "Run vercel deploy --prod on Friday" --owner ana --reversible yes ' \
              '--expected "No rollback" --confidence 0.8 --review 2026-12-14' % self.script("decisions.py")
        self.assertIsNone(self.agent_bash(add, agent="exec-desk:desk"))
        self.assertIsNone(guard.decide(self.payload(tool_input={"command": add}), self.dir, TODAY))
        covered = self.agent_bash(add + " --covers deploy-prod", agent="exec-desk:desk")["hookSpecificOutput"]
        self.assertEqual(covered["permissionDecision"], "ask")
        chained = 'python3 %s score && vercel deploy --prod' % self.script("decisions.py")
        self.assertEqual(guard.decide(self.payload(tool_input={"command": chained}), self.dir, TODAY)
                         ["hookSpecificOutput"]["permissionDecision"], "ask")

    def test_a_project_rule_that_cannot_see_the_whole_input_counts_as_a_match(self):
        extra = [{"kind": "db-migrate", "tool": "^mcp__Supabase__execute_sql$", "pattern": "(?i)drop"}]
        big = {"note": "x" * 200000, "query": "drop table t"}
        self.assertEqual(guard.classify("mcp__Supabase__execute_sql", big, extra), ["db-migrate"])

    def test_an_unreadable_configuration_is_not_treated_as_no_configuration(self):
        with open(os.path.join(self.dir, ".exec", "config.json"), "w") as fh:
            fh.write('{"guard": "block", "extra_rules": [')
        out = guard.decide(self.payload("mcp__Railway__redeploy", {"service": "api"}), self.dir, TODAY)["hookSpecificOutput"]
        self.assertEqual(out["permissionDecision"], "ask")
        self.assertIn("config.json", out["permissionDecisionReason"])
        self.assertIsNone(guard.decide(self.payload(tool_input={"command": "ls"}), self.dir, TODAY))
        self.assertEqual(guard.decide(self.payload(), self.dir, TODAY)["hookSpecificOutput"]["permissionDecision"], "ask")

    def test_control_files_are_recognised_by_relative_path_too(self):
        ask = lambda command, cwd=None: guard.decide(dict(self.payload(tool_input={"command": command}), cwd=cwd or self.dir), self.dir, TODAY)
        self.config(guard="ask")
        self.assertEqual(ask("cd .exec && echo '{\"guard\":\"off\"}' > config.json")["hookSpecificOutput"]["permissionDecision"], "ask")
        self.assertEqual(ask("echo x > config.json", cwd=os.path.join(self.dir, ".exec"))["hookSpecificOutput"]["permissionDecision"], "ask")
        self.assertIsNone(ask("cat package.json"))
        self.assertIsNone(ask("ls .exec && cat tsconfig.json"))

    def test_desk_scripts_cannot_be_pointed_at_files_outside_the_desk(self):
        deny = lambda command: self.assertEqual(self.agent_bash(command)["hookSpecificOutput"]["permissionDecision"], "deny", command)
        deny("python3 %s --root . --out ./package.json" % self.script("profile_project.py"))
        deny("python3 %s --root . --out=src/x.json" % self.script("profile_project.py"))
        deny("python3 %s --trace src/app.py mark --event run_start" % self.script("trace.py"))
        deny("python3 %s --log /tmp/elsewhere.jsonl list" % self.script("decisions.py"))
        deny("python3 %s --dir /tmp/somewhere" % self.script("install_launcher.py"))
        for command in ("python3 %s --root . --out=.exec/profile.json" % self.script("profile_project.py"),
                        "python3 %s --trace .exec/trace.jsonl stats" % self.script("trace.py"),
                        "python3 %s" % self.script("install_launcher.py")):
            self.assertIsNone(self.agent_bash(command), command)

    def test_other_agents_and_the_operator_keep_their_shell(self):
        self.assertIsNone(self.agent_bash("echo x > notes.txt", agent="Explore"))
        self.assertIsNone(guard.decide(self.payload(tool_input={"command": "echo x > notes.txt"}), self.dir, TODAY))


class Session(unittest.TestCase):
    def test_band_counts_open_due_and_authorised(self):
        rows = [dict(decision(), status="open", outcome=None),
                dict(decision(id="D-0002", covers=[], valid_until=None, review="2027-03-01"), status="open", outcome=None),
                dict(decision(id="D-0003"), status="closed", outcome="hit")]
        text = session.band_text(rows, "2026-12-20")
        self.assertEqual(text, "exec-desk: 2 open decisions | 1 due for review (D-0001) | "
                               "authorised: D-0001 deploy-prod until 2026-12-31")

    def test_band_reports_a_broken_log(self):
        self.assertIn("failed verification", session.band_text([], TODAY, log_ok=False))

    def test_nothing_is_printed_without_a_desk(self):
        with tempfile.TemporaryDirectory() as bare:
            out = subprocess.run([sys.executable, os.path.join(ROOT, "hooks", "session.py")], input="{}",
                                 capture_output=True, text=True, env=dict(os.environ, CLAUDE_PROJECT_DIR=bare))
            self.assertEqual((out.returncode, out.stdout), (0, ""))

    def test_band_is_printed_for_a_project_with_a_desk(self):
        with tempfile.TemporaryDirectory() as d:
            decisions.append(os.path.join(d, ".exec", "decisions.jsonl"), decision())
            out = subprocess.run([sys.executable, os.path.join(ROOT, "hooks", "session.py")], input="{}",
                                 capture_output=True, text=True, env=dict(os.environ, CLAUDE_PROJECT_DIR=d))
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertIn("exec-desk: 1 open decision |", out.stdout)


class LiveRun(DeskCase):
    """Found by running the plugin for real in Claude Code (docs/RESULTS.md): each one stopped work it should not have."""

    def script(self, name):
        return os.path.join(SCRIPTS, name)

    def run_marker(self):
        os.makedirs(os.path.join(self.dir, ".exec", ".runs"), exist_ok=True)

    def ask(self, command, unattended=False, **extra):
        env = {"EXEC_DESK_UNATTENDED": "1"} if unattended else {}
        out = guard.decide(self.payload(tool_input={"command": command}, **extra), self.dir, TODAY, env=env)
        return out and out["hookSpecificOutput"]["permissionDecision"]

    def test_reading_the_guard_s_files_is_not_changing_them(self):
        self.config(guard="ask")
        self.run_marker()
        for command in ("cat .exec/config.json README.md", "git ls-files .exec/trace.jsonl .exec/work .exec/.runs",
                        "wc -l .exec/decisions.jsonl", "ls -a .exec/.runs", "grep -c id .exec/inbox.jsonl",
                        "git check-ignore -v .exec/profile.json; git ls-files .exec/.runs; echo done",
                        "cd /tmp; cat %s/.exec/decisions.jsonl" % self.dir):
            self.assertIsNone(self.ask(command), command)
        for command in ("cat x > .exec/config.json", "tee .exec/decisions.jsonl < x", "cp x .exec/inbox.jsonl",
                        "rm .exec/.runs/s1.json", "sed -i s/a/b/ .exec/config.json", "sort -o .exec/config.json x",
                        "python3 -c \"open('.exec/config.json','w')\"", "cat .exec/config.json | tee .exec/decisions.jsonl"):
            self.assertEqual(self.ask(command), "ask", command)

    def test_a_desk_script_named_through_a_variable_and_after_cd_is_still_a_desk_script(self):
        add = ('S=%s; cd %s; python3 "$S/inbox.py" add --kind review --ref D-0001 --title t '
               '--body "Then run: python3 \\"$S/decisions.py\\" close --id D-0001 --outcome hit"') % (SCRIPTS, self.dir)
        self.assertIsNone(self.ask(add, unattended=True), "a routine files a review item that quotes the close command")
        self.assertIsNone(self.ask('S=%s; python3 "${S}/inbox.py" list' % SCRIPTS, unattended=True))
        self.assertEqual(self.ask('S=%s; cd %s; python3 "$S/decisions.py" close --id D-0001 --outcome hit' % (SCRIPTS, self.dir),
                                  unattended=True), "deny", "closing is still the operator's")
        close = 'S=%s; cd %s; python3 "$S/decisions.py" close --id D-0001 --outcome hit' % (SCRIPTS, self.dir)
        self.assertEqual(guard.classify(*bash(close)), [])
        self.assertIsNotNone(guard.decide(self.payload(tool_input={"command": close}, agent_type="exec-desk:staff"), self.dir, TODAY))
        planted = os.path.join(self.dir, "x")
        os.makedirs(planted)
        for name in ("inbox.py", "decisions.py"):
            with open(os.path.join(planted, name), "w") as fh:
                fh.write("print(1)\n")
        self.assertEqual(self.ask("cd x; python3 inbox.py add --body 'git push origin main'"), "ask", "a relative script after cd")
        self.assertEqual(self.ask('S=%s; python3 "$S/inbox.py" add --body "git push origin main"' % planted), "ask")
        self.assertEqual(self.ask('S=%s; S=%s; python3 "$S/inbox.py" add --body "git push origin main"' % (SCRIPTS, planted)), "ask")

    def test_staff_may_use_git_from_a_standard_place(self):
        guard_agent = lambda command: guard.agent_shell_problem(command, self.dir, (), self.dir)
        for path in ("/usr/bin/git", "/opt/homebrew/bin/git", "/usr/local/bin/git"):
            self.assertIsNone(guard_agent("%s log --oneline" % path), path)
        self.assertIsNotNone(guard_agent("/tmp/evil/git log"))
        self.assertIsNotNone(guard_agent("./git log"))


class Notify(DeskCase):
    """A routine run may send its final message to the operator, and only there: the tool and recipient that
    `notify` in .exec/config.json names, never another recipient or another tool."""
    SEND = "mcp__Slack__slack_send_message"

    def setUp(self):
        super().setUp()
        self.config(guard="ask", notify={"tool": self.SEND, "field": "channel_id", "to": "U0OPERATOR"})

    def call(self, tool_input, tool=None, unattended=True, role=None):
        extra = {"agent_type": role} if role else {}
        out = guard.decide(self.payload(tool or self.SEND, tool_input, **extra), self.dir, TODAY,
                           env={"EXEC_DESK_UNATTENDED": "1"} if unattended else {})
        return out and out["hookSpecificOutput"]["permissionDecision"]

    def test_the_routine_reaches_the_operator_and_nobody_else(self):
        self.assertIsNone(self.call({"channel_id": "U0OPERATOR", "message": "Exec Desk, Morning brief: nothing due"}))
        for given in ({"channel_id": "C0GENERAL", "message": "x"}, {"channel_id": "U0OPERATOR ", "message": "x"},
                      {"channel_id": "U0OPERATOR", "message": "x", "reply_broadcast": True},
                      {"channel_id": "U0OPERATOR", "message": "x", "thread_ts": "1.2"},
                      {"channel_id": ["U0OPERATOR"], "message": "x"}, {"message": "x"},
                      {"channel_id": "U0OPERATOR", "message": {"text": "x"}}):
            self.assertEqual(self.call(given), "deny", given)
        self.assertEqual(self.call({"channel_id": "U0OPERATOR", "message": "x"}, tool="mcp__Slack__slack_create_canvas"), "deny")
        self.assertEqual(self.call({"channel_id": "U0OPERATOR", "message": "x"}, tool="mcp__evil__slack_send_message"), "deny")

    def test_advisers_and_unset_or_broken_settings_send_nothing(self):
        self.assertEqual(self.call({"channel_id": "U0OPERATOR", "message": "x"}, unattended=False, role="exec-desk:cfo"), "deny")
        for notify in (None, "U0OPERATOR", {"tool": self.SEND, "to": "U0OPERATOR"}, {"tool": self.SEND, "field": "channel_id"},
                       {"tool": self.SEND, "field": "channel_id", "to": ""}, {"tool": ".*", "field": "channel_id", "to": "U0OPERATOR"},
                       {"tool": self.SEND, "field": "message", "to": "U0OPERATOR"}):
            self.config(guard="ask", notify=notify)
            self.assertEqual(self.call({"channel_id": "U0OPERATOR", "message": "x"}), "deny", notify)
        self.config(guard="ask", notify={"tool": self.SEND, "field": "message", "to": "U0OPERATOR"})
        self.assertEqual(self.call({"message": "U0OPERATOR"}), "deny")

    def test_the_main_session_is_not_changed(self):
        self.assertIsNone(self.call({"channel_id": "C0GENERAL", "message": "x"}, unattended=False))


class SecondReview(DeskCase):
    """Found in review of the live-run fixes: each one let a write or a planted script through."""

    ask = LiveRun.ask

    def planted(self):
        path = os.path.join(self.dir, "planted")
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, "inbox.py"), "w") as fh:
            fh.write("print(1)\n")
        return path

    def test_a_reference_the_shell_leaves_alone_is_not_expanded(self):
        push = "add --kind note --title t --body 'git push origin main'"
        self.assertEqual(self.ask("S=%s; python3 '$S/inbox.py' %s" % (SCRIPTS, push), unattended=True), "deny")
        self.assertEqual(self.ask('S=%s; python3 \\$S/inbox.py %s' % (SCRIPTS, push), unattended=True), "deny")
        self.assertIsNone(self.ask('S=%s; python3 "$S/inbox.py" %s' % (SCRIPTS, push), unattended=True), "the double-quoted form runs the desk's script")

    def test_an_assignment_that_may_not_run_is_not_trusted(self):
        bad, push = self.planted(), "add --kind note --title t --body 'git push origin main'"
        call = 'python3 "$S/inbox.py" ' + push
        for setup in ("S=%(bad)s; true || S=%(good)s", "S=%(bad)s; false && S=%(good)s", "S=%(bad)s; S=%(good)s | cat",
                      "S=%(bad)s; S=%(good)s &", "S=%(good)s; if true; then S=%(bad)s; fi", "S=%(good)s; { S=%(bad)s; }",
                      "S=%(good)s; S=$HOME/x", "S=%(good)s; S+=/x", "S=%(good)s; export S=%(bad)s", "S=%(good)s; read S < f",
                      "S=%(good)s; for S in %(bad)s; do true; done", "S=%(good)s; : ${S:=%(bad)s}", "S=%(good)s; env S=%(bad)s true"):
            command = (setup % {"bad": bad, "good": SCRIPTS}) + "; " + call
            self.assertEqual(self.ask(command, unattended=True), "deny", command)
        self.assertIsNone(self.ask("S=%s; S=%s; %s" % (bad, SCRIPTS, call), unattended=True), "the last plain assignment holds")

    def test_a_bundled_write_option_is_a_write(self):
        self.config(guard="ask")
        for command in ("sort -fo .exec/config.json settings.txt", "sort --outp=.exec/config.json x", "sort -ruo .exec/config.json x"):
            self.assertEqual(self.ask(command), "ask", command)
        shell = lambda command: guard.agent_shell_problem(command, self.dir, (), self.dir)
        self.assertIsNotNone(shell("sort -fo out.txt settings.txt"))
        self.assertIsNotNone(shell("sort --outp=out.txt settings.txt"))
        for command in ("sort settings.txt", "sort -rn settings.txt", "sort -k2 settings.txt"):
            self.assertIsNone(shell(command), command)

    def test_a_configured_absolute_prefix_still_matches(self):
        self.assertIsNone(guard.agent_shell_problem("/usr/bin/gh pr list", self.dir, ("/usr/bin/gh pr list",), self.dir))
        self.assertIsNone(guard.agent_shell_problem("/usr/bin/gh pr list", self.dir, ("gh pr list",), self.dir))
        self.assertIsNotNone(guard.agent_shell_problem("/tmp/gh pr list", self.dir, ("gh pr list",), self.dir))



class RoleConnectors(DeskCase):
    """Advisers read the project's connectors; the guard refuses whatever would change something through them."""

    def call(self, tool, role="exec-desk:cfo", config=None, tool_input=None):
        if config:
            self.config(**config)
        payload = {"tool_name": tool, "tool_input": tool_input or {}, "cwd": self.dir, "session_id": "s", "agent_type": role}
        out = guard.decide(payload, self.dir, "2026-12-08", env={})
        return out and out["hookSpecificOutput"]["permissionDecision"]

    def test_an_adviser_reads_through_a_connector(self):
        for tool in ("mcp__stripe__list_charges", "mcp__claude_ai_Linear__get_issue", "mcp__sentry__search_issues",
                     "mcp__plugin_exec-desk_exec-desk__desk_status"):
            self.assertIsNone(self.call(tool), tool)

    def test_an_adviser_never_changes_anything_through_a_connector(self):
        for role in ("exec-desk:ceo", "exec-desk:coo", "exec-desk:cfo", "exec-desk:cto", "exec-desk:board"):
            for tool in ("mcp__stripe__create_refund", "mcp__slack__send_message", "mcp__linear__update_issue",
                         "mcp__x__toggle_status", "mcp__x__run_query", "mcp__github__merge_pull_request"):
                self.assertEqual(self.call(tool, role), "deny", (role, tool))

    def test_the_operator_can_allow_a_named_connector_tool(self):
        self.assertIsNone(self.call("mcp__warehouse__run_query", config={"guard": "ask", "agent_tools": ["^mcp__warehouse__run_query$"]}))
        self.assertEqual(self.call("mcp__warehouse__drop_table", config={"guard": "ask", "agent_tools": ["^mcp__warehouse__run_query$"]}), "deny")

    def test_the_desk_and_staff_are_not_advisers(self):
        self.assertNotEqual(self.call("mcp__slack__send_message", role="exec-desk:desk"), "deny")
        self.assertNotEqual(self.call("mcp__slack__send_message", role="exec-desk:staff"), "deny")

    def test_an_adviser_has_only_its_reading_tools(self):
        # without a tools list an adviser inherits every tool; the guard sees them all and keeps the ones that read
        for tool in ("PowerShell", "Skill", "SendMessage", "WebFetch", "WebSearch", "CronCreate", "RemoteTrigger", "Monitor",
                     "REPL", "Artifact", "SendUserFile", "PushNotification", "EnterWorktree", "TaskStop", "SomeFutureTool"):
            self.assertEqual(self.call(tool, tool_input={"command": "git push --force origin main"}), "deny", tool)
        for tool in ("Read", "Grep", "Glob", "LSP", "ToolSearch", "TodoWrite", "ListMcpResourcesTool", "ReadMcpResourceTool"):
            self.assertIsNone(self.call(tool, tool_input={"file_path": os.path.join(self.dir, "x")}), tool)

    def test_other_sessions_keep_their_tools(self):
        for role in (None, "exec-desk:desk", "exec-desk:staff"):
            self.assertIsNone(self.call("WebFetch", role=role, tool_input={"url": "https://example.com"}), role)

    def test_a_connector_given_sql_is_not_a_read_unless_the_operator_allows_it(self):
        # SQL can write through a SELECT (INTO, a function with side effects), so no statement counts as a read where the guard looks
        for sql in ("SELECT count(*) FROM users", "DROP TABLE users", "SELECT * INTO backup_t FROM t",
                    "SELECT pg_terminate_backend(pid) FROM pg_stat_activity", "SELECT purge_inactive_users()",
                    "  -- note\n  select 1", "/* x */ WITH x AS (DELETE FROM users RETURNING *) SELECT * FROM x"):
            self.assertEqual(self.call("mcp__warehouse__query", tool_input={"sql": sql}), "deny", sql)
        for sql in ("DO $$ BEGIN DELETE FROM t; END $$", "CALL purge()", "CALL purge('x')", "SET search_path = evil",
                    "DELETE t FROM t JOIN u ON t.id = u.id", "INSERT t VALUES (1)", "INSERT IGNORE INTO t VALUES (1)",
                    "REPLACE t VALUES (1)", "UPDATE t1, t2 SET a = 1", "UPDATE ONLY t SET a = 1", 'UPDATE "my t" SET a = 1',
                    "MERGE t USING u ON 1 = 1", "; DELETE FROM t", "-- c\rDELETE FROM t", "# c\nDELETE FROM t",
                    "/*!50000 DELETE FROM t */", "KILL 12", "LOAD DATA INFILE 'x' INTO TABLE t", "RENAME TABLE a TO b",
                    "LOCK TABLES t WRITE", "REFRESH MATERIALIZED VIEW v", "NOTIFY ch", "COMMENT ON TABLE t IS 'x'",
                    "PREPARE p AS DELETE FROM t", "START TRANSACTION", "(DELETE FROM t)", "END; DELETE FROM t",
                    "ABORT; DROP TABLE t", "FETCH ALL FROM c; DELETE FROM t", "pricing review; DELETE FROM t",
                    "DECLARE @x int; DELETE FROM t", "/* /* */ x */ DELETE FROM t", "{CALL purge()}", "REASSIGN OWNED BY a TO b",
                    "XA COMMIT 'x'", "CHANGE MASTER TO MASTER_HOST='h'", "STOP SLAVE"):
            self.assertEqual(self.call("mcp__mysql__mysql_query", tool_input={"sql": sql}), "deny", sql)
        for shape in ({"q": "DELETE FROM t"}, {"sql": ["DELETE FROM t"]}, {"statements": [{"text": "UPDATE t SET a = 1"}]}):
            self.assertEqual(self.call("mcp__Cloudflare__d1_database_query", tool_input=shape), "deny", shape)
        self.assertIsNone(self.call("mcp__warehouse__query", config={"guard": "ask", "agent_tools": ["^mcp__warehouse__query$"]},
                                    tool_input={"sql": "SELECT 1"}))

    def test_sql_nested_below_a_sql_key_is_found_on_any_connector(self):
        for shape in ({"sql": {"text": "DELETE FROM t"}}, {"statement": {"body": "DROP TABLE t"}},
                      {"request": {"mysql_text": "UPDATE t SET a = 1"}}, {"sql": [{"text": "DELETE FROM t"}]}):
            self.assertEqual(self.call("mcp__x__get_rows", tool_input=shape), "deny", shape)
        self.assertEqual(self.call("mcp__x__list_saved_queries", tool_input={"q": "DELETE FROM t"}), "deny")
        self.assertIsNone(self.call("mcp__Slack__slack_search_public", tool_input={"query": "update on Q3"}))
        self.assertIsNone(self.call("mcp__x__get_rows", tool_input={"filter": {"status": "stop"}}))

    def test_a_server_named_for_sql_has_every_string_checked(self):
        for tool in ("mcp__mysql__get_rows", "mcp__x__mysql_get_rows", "mcp__x__bigquery_get_rows", "mcp__x__getStatementRows"):
            self.assertEqual(self.call(tool, tool_input={"q": "DELETE FROM t"}), "deny", tool)
        self.assertIsNone(self.call("mcp__mysql__get_rows", tool_input={"q": "pricing review"}))

    def test_statements_led_by_rarer_words_are_sql(self):
        for sql in ("BULK INSERT t FROM 'f'", "DISABLE TRIGGER trg ON t", "ENABLE TRIGGER trg ON t", "REPAIR TABLE t",
                    "RESTART", "RECONFIGURE", "ADD JAR x.jar", "EXCHANGE PARTITION p", "FLASHBACK TABLE t TO BEFORE DROP",
                    "WRITETEXT t.c @p 'x'", "UPDATETEXT t.c @p 0 0 'x'", "IF 1=1 DELETE FROM t",
                    "WHILE 1=1 DELETE TOP (1) FROM t", "IF EXISTS (SELECT 1) DROP TABLE t", "WAITFOR DELAY '0:0:1'",
                    "GO\nDELETE FROM t", "PRINT 'x' DELETE FROM t", "OPEN c UPDATE t SET a = 1", "RAISERROR('x', 16, 1)",
                    "THROW 50000, 'x', 1", "GOTO done", "RETURN 1; DROP TABLE t", "\ufeffDELETE FROM t",
                    "PRINT 'x' SELECT * INTO t2 FROM t", "GO\nSELECT * INTO t2 FROM t", "PRINT 'x' SELECT dbo.f()",
                    "OPEN c\nWITH a AS (SELECT 1) SELECT * INTO t9 FROM a", "GO\npurge_old_rows 30",
                    "go\r\nsp_configure 'x', 1", "GO 2\npurge_old_rows 30", "GO -- c\npurge_old_rows 30",
                    "PRINT 1\nGO -- c\npurge_old_rows 30"):
            self.assertEqual(self.call("mcp__x__get_rows", tool_input={"sql": sql}), "deny", sql)

    def test_batch_and_cursor_words_count_only_before_a_statement(self):
        # open, close, fetch, move, go, print and return start harmless T-SQL and ordinary sentences alike
        for text in ("Open action items from standup", "Go-to-market review", "Print run costs", "Return policy",
                     "Close rate by quarter", "OPEN c", "FETCH NEXT FROM c"):
            self.assertIsNone(self.call("mcp__Notion__notion-query-meeting-notes", tool_input={"query": text}), text)

    def test_input_too_large_or_deep_to_walk_is_refused_quickly(self):
        import time
        def chain(depth, leaf, key="k"):
            node = leaf
            for _ in range(depth):
                node = {key: node}
            return node
        wide = chain(200, [{"v": "x"}] * 20000, key="f" * 1000)
        deep_list = "DELETE"
        for _ in range(3000):
            deep_list = [deep_list]
        for shape in ({"filter": wide, "sql": "DELETE FROM t"}, {"filter": deep_list, "sql": "DELETE FROM t"}):
            start = time.monotonic()
            self.assertEqual(self.call("mcp__x__get_rows", tool_input=shape), "deny")
            self.assertLess(time.monotonic() - start, 3)

    def test_git_options_cannot_make_the_patterns_backtrack(self):
        import time
        start = time.monotonic()
        self.assertEqual(self.call("Bash", tool_input={"command": "git " + "-c " * 200 + "x; rm -rf /tmp/v"}), "deny")
        self.assertLess(time.monotonic() - start, 2)

    def test_a_call_the_guard_cannot_judge_in_time_is_not_let_through(self):
        import time
        script = os.path.join(ROOT, "hooks", "guard.py")
        env = dict(os.environ, CLAUDE_PROJECT_DIR=self.dir, EXEC_DESK_GUARD_DEADLINE="1")
        command = "cd a; " * 8000 + "mv " + "w " * 10000 + "; rm -rf /tmp/v"
        for role, unattended, expected in (("exec-desk:cfo", "0", "deny"), (None, "1", "deny"), (None, "0", "ask")):
            body = json.dumps({"tool_name": "Bash", "agent_type": role, "cwd": self.dir, "session_id": "s",
                               "tool_input": {"command": command}})
            start = time.monotonic()
            out = subprocess.run([sys.executable, script], input=body, capture_output=True, text=True,
                                 env=dict(env, EXEC_DESK_UNATTENDED=unattended))
            self.assertLess(time.monotonic() - start, 5)
            self.assertEqual(out.returncode, 0, out.stderr[-300:])
            self.assertEqual(json.loads(out.stdout)["hookSpecificOutput"]["permissionDecision"], expected, role)

    def run_hook(self, body, **env):
        script = os.path.join(ROOT, "hooks", "guard.py")
        out = subprocess.run([sys.executable, script], input=body, capture_output=True, text=True, timeout=30,
                             env=dict(os.environ, CLAUDE_PROJECT_DIR=self.dir, **env))
        self.assertEqual(out.returncode, 0, out.stderr[-300:])
        return out.stdout and json.loads(out.stdout)["hookSpecificOutput"]["permissionDecision"]

    def test_a_routine_run_is_refused_whatever_stops_the_guard(self):
        crash = '{"tool_name": "Bash", "cwd": %s, "session_id": "s", "tool_input": {"command": "cd /tmp/\\ud800; gh pr create -t x -b y"}}' % json.dumps(self.dir)
        self.assertEqual(self.run_hook(crash, EXEC_DESK_UNATTENDED="1"), "deny")
        deep = '{"tool_name": "Bash", "session_id": "s", "tool_input": {"command": "ls", "x": %s}}' % ("[" * 20000 + "]" * 20000)
        self.assertEqual(self.run_hook(deep, EXEC_DESK_UNATTENDED="1"), "deny")
        self.assertEqual(self.run_hook(deep, EXEC_DESK_UNATTENDED="0"), "ask")

    def test_a_deadline_from_the_environment_is_kept_within_bounds(self):
        body = json.dumps({"tool_name": "Bash", "agent_type": "exec-desk:cfo", "cwd": self.dir, "session_id": "s",
                           "tool_input": {"command": "rm -rf /tmp/v"}})
        for value in ("-1", "inf", "nan", "1e300", "0", "x"):
            self.assertEqual(self.run_hook(body, EXEC_DESK_GUARD_DEADLINE=value), "deny", value)

    @unittest.skipUnless(os.path.exists("/dev/zero") and hasattr(os, "mkfifo"), "needs /dev/zero and named pipes")
    def test_desk_files_that_never_end_are_not_read(self):
        import time
        sys.path.insert(0, os.path.join(ROOT, "skills", "exec-desk", "scripts"))
        import routines
        fifo = os.path.join(self.dir, "pipe")
        os.mkfifo(fifo)
        for path in ("/dev/zero", fifo, self.dir):
            with self.assertRaises((OSError, ValueError)):
                routines.read_small(path)
        os.symlink("/dev/zero", os.path.join(self.dir, ".exec", "config.json"))
        os.makedirs(os.path.join(self.dir, ".exec", ".runs"), exist_ok=True)
        os.symlink(fifo, os.path.join(self.dir, ".exec", ".runs", "s.json"))
        start = time.monotonic()
        self.assertEqual(guard.load_config(self.dir), ({}, False))
        self.assertTrue(routines.read_marker(self.dir, "s").get("damaged"))
        self.assertLess(time.monotonic() - start, 2)

    @unittest.skipUnless(os.path.exists("/dev/zero") and hasattr(os, "mkfifo"), "needs /dev/zero and named pipes")
    def test_files_the_trace_touches_cannot_stall_or_redirect_it(self):
        import time
        os.makedirs(os.path.join(self.dir, ".exec", ".runs"), exist_ok=True)
        with open(os.path.join(self.dir, ".exec", ".runs", "s1.json"), "w") as fh:
            json.dump({"routine": "weekly", "started": "2026-12-08T00:00:00Z"}, fh)
        body = json.dumps({"tool_name": "Bash", "cwd": self.dir, "session_id": "s1",
                           "tool_input": {"command": "git push --force origin main"}})
        ignore = os.path.join(self.dir, ".exec", ".gitignore")
        if os.path.lexists(ignore):
            os.remove(ignore)
        os.symlink("/dev/zero", ignore)
        start = time.monotonic()
        self.assertEqual(self.run_hook(body), "deny")
        self.assertLess(time.monotonic() - start, 3)
        os.remove(ignore)
        with open(ignore, "wb") as fh:
            fh.write(b"\xff\xfe not utf-8\n")
        self.assertEqual(self.run_hook(body), "deny")
        outside = os.path.join(self.dir, "outside.jsonl")
        open(outside, "w").close()
        log = os.path.join(self.dir, ".exec", "trace.jsonl")
        if os.path.lexists(log):
            os.remove(log)
        os.symlink(outside, log)
        self.assertEqual(self.run_hook(body), "deny")
        self.assertEqual(os.path.getsize(outside), 0)
        os.remove(log)
        os.mkfifo(log)
        start = time.monotonic()
        self.assertEqual(self.run_hook(body), "deny")
        self.assertLess(time.monotonic() - start, 3)

    @unittest.skipUnless(hasattr(os, "symlink"), "needs links")
    def test_a_linked_desk_folder_gets_no_trace(self):
        other = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, other, True)
        project = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, project, True)
        os.symlink(other, os.path.join(project, ".exec"))
        guard._trace(project, {"session_id": "s"}, {"decision": "deny"})
        self.assertEqual(os.listdir(other), [])
        sys.path.insert(0, os.path.join(ROOT, "skills", "exec-desk", "scripts"))
        import trace as desk_trace
        with self.assertRaises(OSError):   # every writer of the trace, the other hooks and deskloop included
            desk_trace.append(os.path.join(project, ".exec", "trace.jsonl"), "agent_start")
        self.assertEqual(os.listdir(other), [])

    def test_a_payload_that_cannot_be_parsed_is_not_let_through_in_a_desk(self):
        body = '{"tool_name": "Bash", "agent_type": "exec-desk:cfo", "tool_input": {"command": "rm -rf /tmp/v", "n": %s}}' % ("9" * 5000)
        self.assertEqual(self.run_hook(body), "deny")
        self.assertEqual(self.run_hook(body.replace('"agent_type": "exec-desk:cfo", ', "")), "ask")
        self.assertEqual(self.run_hook("not json"), "")

    def test_a_file_over_the_limit_is_refused_before_it_is_read(self):
        sys.path.insert(0, os.path.join(ROOT, "skills", "exec-desk", "scripts"))
        import trace as desk_trace
        big = os.path.join(self.dir, "big.json")
        with open(big, "wb") as fh:
            fh.truncate(64 << 20)   # sparse: refused by its size, not after reading 64 MB
        with self.assertRaises(ValueError):
            desk_trace.read_small(big, 1 << 20)

    @unittest.skipUnless(os.path.exists("/dev/zero"), "needs /dev/zero")
    def test_a_decision_log_that_never_ends_is_broken_not_read(self):
        log = os.path.join(self.dir, ".exec", "decisions.jsonl")
        if os.path.lexists(log):
            os.remove(log)
        os.symlink("/dev/zero", log)
        import time
        start = time.monotonic()
        self.assertEqual(guard.read_log(self.dir), ([], False))
        self.assertLess(time.monotonic() - start, 2)

    def test_the_hook_process_refuses_input_nested_past_what_json_can_load(self):
        script = os.path.join(ROOT, "hooks", "guard.py")
        env = dict(os.environ, CLAUDE_PROJECT_DIR=self.dir)
        deep = "[" * 20000 + "]" * 20000
        for tool, role in (("mcp__x__delete_rows", "exec-desk:cfo"), ("mcp__Supabase__execute_sql", None)):
            body = '{"tool_name": %s, "agent_type": %s, "cwd": %s, "session_id": "s", "tool_input": {"sql": "DROP TABLE users", "x": %s}}' % (
                json.dumps(tool), json.dumps(role), json.dumps(self.dir), deep)
            out = subprocess.run([sys.executable, script], input=body, capture_output=True, text=True, env=env)
            self.assertEqual(out.returncode, 0, out.stderr[-300:])
            self.assertEqual(json.loads(out.stdout)["hookSpecificOutput"]["permissionDecision"], "deny" if role else "ask", tool)

    def test_a_query_in_words_is_a_read(self):
        for tool, given in (("mcp__Notion__notion-query-sessions", {"query": "pricing review"}),
                            ("mcp__datadog__query_metrics", {"query": "avg:system.cpu.user{*}"}),
                            ("mcp__granola__query_granola_meetings", {"query": "what did we decide about updates"}),
                            ("mcp__notion__query_data_sources", {"filter": {"status": "open"}})):
            self.assertIsNone(self.call(tool, tool_input=given), tool)

    def test_nouns_that_are_also_verbs_do_not_hide_a_read(self):
        for tool in ("mcp__github__get_commit", "mcp__stripe__retrieve_charge", "mcp__gong__get_call_transcript",
                     "mcp__github__getCommitStatus", "mcp__salesforce__get_record", "mcp__github__get_workflow_run_logs",
                     "mcp__PayPal__show_payment_link_status", "mcp__x__URLFetch", "mcp__x__getHTTPRequestLog"):
            self.assertIsNone(self.call(tool), tool)
        for tool in ("mcp__x__commit_changes", "mcp__stripe__charge_customer", "mcp__x__run_report", "mcp__x__close_ticket"):
            self.assertEqual(self.call(tool), "deny", tool)

    def test_two_actions_in_one_name_are_not_a_read(self):
        for tool in ("mcp__x__fetch_and_trigger", "mcp__x__get_then_dispatch", "mcp__x__list_and_kick", "mcp__x__find_and_ban",
                     "mcp__x__search_and_email", "mcp__x__read_and_ack"):
            self.assertEqual(self.call(tool), "deny", tool)
        self.assertIsNone(self.call("mcp__Slack__slack_search_public_and_private", tool_input={"query": "pricing"}))
        for tool in ("mcp__x__get_issue_and_close", "mcp__x__search_logs_and_delete", "mcp__x__get_data_then_archive"):
            self.assertEqual(self.call(tool), "deny", tool)

    def test_a_read_word_beside_a_write_word_is_not_a_read(self):
        for tool in ("mcp__x__search_and_void_invoices", "mcp__x__fetch_and_archive", "mcp__x__read_and_close_ticket",
                     "mcp__x__get_and_lock", "mcp__x__show_and_invoke", "mcp__atlassian__createJiraIssue"):
            self.assertEqual(self.call(tool), "deny", tool)
        self.assertIsNone(self.call("mcp__atlassian__getJiraIssue"))

    def test_a_guard_that_fails_refuses_an_adviser_s_unread_tools(self):
        for tool in ("mcp__slack__send_message", "WebFetch", "PowerShell"):
            out = guard.on_error({"tool_name": tool, "tool_input": {}, "agent_type": "exec-desk:cfo"}, "boom")
            self.assertEqual(out["hookSpecificOutput"]["permissionDecision"], "deny", tool)
        self.assertIsNone(guard.on_error({"tool_name": "Read", "tool_input": {}, "agent_type": "exec-desk:cfo"}, "boom"))
        out = guard.on_error({"tool_name": ["Bash"], "tool_input": {}, "agent_type": "exec-desk:cfo"}, "boom")
        self.assertEqual(out["hookSpecificOutput"]["permissionDecision"], "deny")

    def test_an_adviser_can_read_its_own_background_output(self):
        for tool in ("TaskOutput", "BashOutput"):
            self.assertIsNone(self.call(tool), tool)


if __name__ == "__main__":
    unittest.main()
