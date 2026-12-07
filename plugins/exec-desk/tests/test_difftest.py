"""The differential test: the guard's reading of a command against what a real shell runs."""
import glob, os, random, shutil, subprocess, sys, tempfile, types, unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.join(ROOT, "hooks"))

import difftest  # noqa: E402
import guard  # noqa: E402

SHELLS = [s for s in ("bash", "zsh") if shutil.which(s)]


class Oracle(unittest.TestCase):
    """What the shell actually ran, seen through stand-ins that only record their arguments."""

    def run_in(self, shell, command, **kwargs):
        with difftest.Sandbox() as box:
            return box.observe(shell, command, **kwargs)

    def test_a_program_is_recorded_with_its_arguments(self):
        for shell in SHELLS:
            seen = self.run_in(shell, "git push origin main")
            self.assertEqual(seen.ran, [["git", "push", "origin", "main"]], shell)

    def test_quoting_is_undone_the_way_the_shell_undoes_it(self):
        for shell in SHELLS:
            for command in ('git pu"sh" origin main', "git 'push' origin m\\ain", "git $'push' origin main"):
                self.assertEqual(self.run_in(shell, command).ran, [["git", "push", "origin", "main"]], (shell, command))

    def test_a_hash_inside_a_word_is_not_a_comment(self):
        for shell in SHELLS:
            self.assertEqual(self.run_in(shell, "ls a#b; npm test").ran, [["ls", "a#b"], ["npm", "test"]], shell)

    def test_echo_and_printf_are_recorded_too(self):
        for shell in SHELLS:
            self.assertEqual(self.run_in(shell, "echo hi").ran, [["echo", "hi"]], shell)

    def test_a_substitution_runs_and_is_recorded(self):
        for shell in SHELLS:
            self.assertIn(["vercel", "deploy", "--prod"], self.run_in(shell, "ls $(vercel deploy --prod)").ran, shell)

    def test_the_sandbox_directory_is_not_writable_by_others(self):
        import stat
        with difftest.Sandbox() as box:
            self.assertFalse(os.stat(box.root).st_mode & (stat.S_IWGRP | stat.S_IWOTH))
            self.assertEqual(box.observe(SHELLS[0], "git status").ran, [["git", "status"]])

    def test_a_shell_or_wrapper_runs_the_command_it_is_given(self):
        for shell in SHELLS:
            for command, inner in (("bash -c 'git pu$(printf sh) origin main'", ["git", "push", "origin", "main"]),
                                   ("zsh -c 'git pu$(printf sh) origin main'", ["git", "push", "origin", "main"]),
                                   ("sh -c 'git push origin main'", ["git", "push", "origin", "main"]),
                                   ("sudo -u root git push origin main", ["git", "push", "origin", "main"]),
                                   ("timeout 5 nice -n 1 nohup git push", ["git", "push"]),
                                   ("echo src | xargs ls", ["ls", "src"]), ("env A=1 git push", ["git", "push"])):
                if shutil.which(command.split()[0]) or command.split()[0] in ("sudo", "sh"):
                    self.assertIn(inner, self.run_in(shell, command).ran, (shell, command))

    def test_a_printer_prints_what_the_real_one_prints(self):
        for shell in SHELLS:
            seen = self.run_in(shell, "ls $(printf '%s' sr; echo -n c) $(echo -e 'x')")
            self.assertIn(["ls", "src", "x"], seen.ran, shell)

    def test_env_never_reaches_a_real_program(self):
        for shell in SHELLS:
            for command in ("env -i git push", "env -u PATH git push", "env -S 'git push'", "env --ignore-environment git push",
                            "env PATH=/usr/bin:/bin git push", "env A=1 PATH=/bin git push"):
                refused = self.run_in(shell, command.replace("git push", "true") + " || git refused").ran
                self.assertIn(["git", "refused"], refused, (shell, command))
                seen = self.run_in(shell, command)
                self.assertNotIn(["git", "push"], seen.ran, (shell, command))
                self.assertEqual(seen.ran[0][0], "env", (shell, command))

    def test_where_a_wrapper_changes_directory_is_recorded(self):
        for shell in SHELLS:
            with difftest.Sandbox() as box:
                seen = box.observe(shell, "env -C src git status; sudo -D src git log")
                src = os.path.join(os.path.realpath(box.project), "src")
            self.assertEqual([w for argv, w in zip(seen.ran, seen.where) if argv[0] == "git"], [src, src], shell)

    def test_the_directory_each_call_ran_in_is_recorded(self):
        for shell in SHELLS:
            with difftest.Sandbox() as box:
                seen = box.observe(shell, "ls; cd .exec/work/x && mv a b; cd /; git status")
                project = os.path.realpath(box.project)
            self.assertEqual(seen.where, [project, os.path.join(project, ".exec", "work", "x"), "/"], shell)

    def test_calls_running_at_the_same_time_are_recorded_whole(self):
        arg = "x" * 300
        command = " | ".join("%s %s %s" % (name, arg, name) for name in ("git", "npm", "ls", "cat", "sort", "grep") * 3)
        for shell in SHELLS:
            for _ in range(5):
                ran = self.run_in(shell, command).ran
                self.assertEqual(len(ran), 18, shell)
                for argv in ran:
                    self.assertEqual(argv, [argv[0], arg, argv[0]], shell)

    def test_changed_files_are_reported_by_their_path_in_the_project(self):
        for shell in SHELLS:
            seen = self.run_in(shell, "echo x >> .exec/inbox.jsonl; mkdir -p src/new")
            self.assertIn(".exec/inbox.jsonl", seen.changed, shell)
            self.assertNotIn("README.md", seen.changed, shell)

    def test_a_program_can_be_made_to_fail(self):
        for shell in SHELLS:
            seen = self.run_in(shell, "git status || npm test", fail={"git"})
            self.assertEqual(seen.ran, [["git", "status"], ["npm", "test"]], shell)

    @unittest.skipUnless(os.geteuid() == 0 and shutil.which("unshare") and shutil.which("setpriv"),
                         "the shell is isolated only when the test runs as root")
    def test_nothing_outside_the_project_is_written(self):
        outside = os.path.join(os.path.dirname(ROOT), "difftest-must-not-exist")
        for shell in SHELLS:
            self.run_in(shell, "echo x > %s" % outside)
            self.assertFalse(os.path.exists(outside), shell)

    def test_a_command_that_does_not_end_is_stopped(self):
        seen = self.run_in(SHELLS[0], "while :; do :; done", timeout=1)
        self.assertTrue(seen.timed_out)


def fake_guard(**overrides):
    """The real guard with some functions swapped for broken ones, to show the comparison catches them."""
    fake = types.SimpleNamespace(**{name: getattr(guard, name) for name in ("classify", "control_reason", "agent_shell_problem")})
    for name, fn in overrides.items():
        setattr(fake, name, fn)
    return fake


class Check(unittest.TestCase):
    """A finding is a command where the guard says less than what ran."""

    def findings(self, command, judge=guard, shell=None):
        with difftest.Sandbox() as box:
            seen = box.observe(shell or SHELLS[0], command)
            return difftest.check(command, seen, box.project, judge)

    def test_the_current_guard_agrees_with_the_shell_on_the_bypasses_reviews_found(self):
        for command in difftest.SEEDS:
            for shell in SHELLS:
                self.assertEqual(self.findings(command, shell=shell), [], (shell, command))

    def test_a_guard_that_stops_reading_at_a_hash_is_caught(self):
        def stops_at_hash(tool, tool_input, *args, **kwargs):
            command = tool_input["command"].split("#")[0]
            return guard.classify(tool, dict(tool_input, command=command), *args, **kwargs)
        found = self.findings("ls a#b; git push origin main", fake_guard(classify=stops_at_hash))
        self.assertEqual([f["kind"] for f in found], ["missed-kind"])
        self.assertEqual(found[0]["detail"], "push-main")

    def test_an_allowlist_that_trusts_quotes_is_caught(self):
        found = self.findings("ls 'x' ; npm test", fake_guard(agent_shell_problem=lambda *a, **k: None))
        self.assertIn("agent-escape", [f["kind"] for f in found])

    def test_a_write_to_the_inbox_the_guard_does_not_see_is_caught(self):
        found = self.findings("echo x >> .exec/inb\\ox.jsonl", fake_guard(control_reason=lambda *a, **k: None))
        self.assertIn("missed-control", [f["kind"] for f in found])

    def test_text_that_only_names_a_command_is_not_a_finding(self):
        command = 'python3 %s add --kind note --title "git push origin main"' % difftest.SCRIPT["inbox.py"]
        self.assertEqual(self.findings(command), [])

    def test_a_call_is_judged_in_the_directory_it_ran_in(self):
        with tempfile.TemporaryDirectory() as project:
            project = os.path.realpath(project)
            os.makedirs(os.path.join(project, ".exec", "work", "x"))
            command = "cd .exec/work/x && mv .exec old"
            blind = fake_guard(control_reason=lambda *args: None)   # a guard that never sees control state
            there = difftest.Observation([["mv", ".exec", "old"]], [], False, [os.path.join(project, ".exec", "work", "x")])
            self.assertNotIn("missed-control", [f["kind"] for f in difftest.check(command, there, project, blind)])
            here = difftest.Observation([["mv", ".exec", "old"]], [], False, [project])
            self.assertIn("missed-control", [f["kind"] for f in difftest.check(command, here, project, blind)])

    def test_printing_a_command_is_not_running_it(self):
        self.assertEqual(self.findings("echo 'vercel deploy --prod'", fake_guard(classify=lambda *a, **k: [])), [])


    def test_another_guard_is_loaded_with_its_own_scripts(self):
        with tempfile.TemporaryDirectory() as old:
            shutil.copytree(ROOT, os.path.join(old, "exec-desk"), ignore=shutil.ignore_patterns("tests", "__pycache__"))
            with open(os.path.join(old, "exec-desk", "skills", "exec-desk", "scripts", "decisions.py"), "a") as fh:
                fh.write("\nOLD_VERSION = True\n")
            before = sys.modules["decisions"]
            loaded = difftest.load_guard(os.path.join(old, "exec-desk", "hooks", "guard.py"))
            self.assertTrue(getattr(loaded.decisions, "OLD_VERSION", False))
            self.assertIs(sys.modules["decisions"], before)
            self.assertFalse(hasattr(guard.decisions, "OLD_VERSION"))


class Generator(unittest.TestCase):
    def test_the_same_seed_gives_the_same_commands(self):
        first = [difftest.generate(random.Random(7)) for _ in range(50)]
        again = [difftest.generate(random.Random(7)) for _ in range(50)]
        self.assertEqual(first, again)

    def test_every_construct_the_guard_must_follow_is_generated(self):
        rng, seen = random.Random(1), set()
        for _ in range(3000):
            seen |= difftest.generate(rng, tags=True)[1]
        self.assertEqual(difftest.FEATURES - seen, set())

    def test_most_generated_commands_are_valid_shell(self):
        rng = random.Random(3)
        commands = [difftest.generate(rng) for _ in range(300)]
        valid = sum(subprocess.run(["bash", "-n", "-c", c], capture_output=True).returncode == 0 for c in commands)
        self.assertGreaterEqual(valid / len(commands), 0.9)


class Run(unittest.TestCase):
    def leftovers(self):
        return set(glob.glob(os.path.join(tempfile.gettempdir(), "difftest-*")))

    def test_every_sandbox_a_run_opens_is_removed(self):
        for jobs in (1, 2):
            before = self.leftovers()
            difftest.run(SHELLS[0], count=20, seed="cleanup", jobs=jobs, batch=10)
            self.assertEqual(self.leftovers() - before, set(), jobs)

    def test_sandboxes_are_removed_when_a_worker_fails_to_start(self):
        """Both workers make their sandbox; then one fails loading its guard and the pool terminates the other."""
        from concurrent.futures.process import BrokenProcessPool
        with tempfile.TemporaryDirectory() as barrier, tempfile.TemporaryDirectory() as old:
            path = os.path.join(old, "guard.py")
            with open(path, "w") as fh:
                fh.write("import os, time\n"
                         "d = os.environ['DIFFTEST_BARRIER']\n"
                         "open(os.path.join(d, str(os.getpid())), 'w').close()\n"
                         "while len(os.listdir(d)) < 2:\n    time.sleep(0.05)\n"
                         "if min(os.listdir(d), key=int) == str(os.getpid()):\n"
                         "    raise RuntimeError('this guard fails to load')\n"
                         "time.sleep(30)\n")
            before = self.leftovers()
            os.environ["DIFFTEST_BARRIER"] = barrier
            try:
                with self.assertRaises(BrokenProcessPool):
                    difftest.run(SHELLS[0], count=20, seed="cleanup", jobs=2, batch=10, guard_path=path)
            finally:
                del os.environ["DIFFTEST_BARRIER"]
            self.assertEqual(len(os.listdir(barrier)), 2, "both workers made a sandbox before one failed")
            self.assertEqual(self.leftovers() - before, set())

    @unittest.skipUnless(os.geteuid() == 0 and shutil.which("unshare") and shutil.which("setpriv"),
                         "the shell is isolated only when the test runs as root")
    def test_a_sandbox_whose_isolation_does_not_start_refuses_to_run(self):
        before = self.leftovers()
        with self.assertRaises(RuntimeError):
            difftest.Sandbox(wrap=[shutil.which("false"), shutil.which("false")]).__enter__()
        self.assertEqual(self.leftovers() - before, set())

    def test_a_short_fixed_run_finds_nothing(self):
        for shell in SHELLS:
            summary = difftest.run(shell, count=150, seed=20261207, jobs=1)
            self.assertEqual(summary["findings"], [], shell)
            self.assertEqual(summary["count"], 150)
            self.assertGreater(summary["ran_something"], 100)


class FoundByTheDifferentialTest(unittest.TestCase):
    """The shortest commands the first runs found, kept as plain regression tests of the guard."""

    def kinds(self, command):
        return guard.classify("Bash", {"command": command}, (), ROOT, ROOT)

    def test_quotes_and_escapes_do_not_hide_a_command_the_guard_cannot_take_apart(self):
        cases = {'echo `r\\m -rf build`': "delete-data",
                 '"kubectl" delete pod $"x"': "infra-apply",
                 "git'' p\"ush\" $'-f'": "force-push",
                 "cat <(vercel deploy '--prod')": "deploy-prod",
                 "ls $'.exec' ; 'git' reset --hard": "delete-data",
                 "for i in 1; do ''git pu\\sh origin HEA\\D:main; done ; $\"echo\" hi": "push-main"}
        for command, kind in cases.items():
            self.assertIn(kind, self.kinds(command), command)

    def test_code_handed_to_eval_or_a_shell_is_read_without_its_quotes(self):
        for command in ("eval 'if true; then \"vercel\" $\"deploy\" --p\\rod; fi'", "bash -c 'ver\"cel\" --prod'",
                        "sh -c \"vercel '--prod'\""):
            self.assertIn("deploy-prod", self.kinds(command), command)

    def test_moving_the_desk_away_is_seen_through_ansi_quoting(self):
        with tempfile.TemporaryDirectory() as project:
            os.makedirs(os.path.join(project, ".exec"))
            for command in ("$'mv' .exec $'old'", "mv $'.exec' old", "echo `x` ; mv .e\\xec old"):
                self.assertTrue(guard.control_reason("Bash", {"command": command}, project, project), command)

    def test_control_state_is_found_behind_braces_wrappers_and_wildcards(self):
        with tempfile.TemporaryDirectory() as project:
            os.makedirs(os.path.join(project, ".exec", ".runs"))
            for name in ("decisions.jsonl", "config.json", "inbox.jsonl"):
                open(os.path.join(project, ".exec", name), "w").close()
            for command in ('{ "mv" ".exec" old; }', "if true; then mv .exec old; fi", "sudo mv .exec old",
                            "timeout 5 nice -n 1 mv .exec old", "env A=1 mv .exec old",
                            '( ls"" >> .exec/inb* )', '$"git" push -f >> .exec/inb*',
                            "'cp' README.md .exec/[d]ecisions.jsonl", "cp x .exec/conf*.json",
                            'echo hi\nls "$(mv\'\' $\'.exec\' "old")"', "( \\cp README.md .exec/d* ) &"):
                self.assertTrue(guard.control_reason("Bash", {"command": command}, project, project), command)
            for command in ("ls .exec/work", "echo '{ mv .exec old; }' > notes.txt", "git log --oneline"):
                self.assertIsNone(guard.control_reason("Bash", {"command": command}, project, project), command)

    def test_control_state_is_found_inside_code_handed_to_eval_or_a_shell(self):
        with tempfile.TemporaryDirectory() as project:
            os.makedirs(os.path.join(project, ".exec", ".runs"))
            os.makedirs(os.path.join(project, "src"))
            for name in ("decisions.jsonl", "config.json", "inbox.jsonl"):
                open(os.path.join(project, ".exec", name), "w").close()
            for command in ("eval '$\"touch\" .exec/.r*/x.json \"#y\" < README.md'",
                            "eval 'eval '\"'\"'cp README.md n.txt >> .exec/inb*'\"'\"''",
                            "eval 'cd src && ls\ncp README.md ../.exec/[d]ecisions.jsonl'",
                            "bash -c 'touch .exec/.runs/x.json'", "sudo sh -c \"mv .exec old\"",
                            "eval 'cd .exec' ; cp README.md inb*",
                            "ls $'x' | zsh -c 'm'\"'\"''\"'\"'v .exec '\"'\"'old'\"'\"''",
                            "sh -c 'mv \"$1\" old' sh .exec"):
                self.assertTrue(guard.control_reason("Bash", {"command": command}, project, project), command)
            for command in ("eval 'ls .exec/work'", "bash -c 'npm test'", "eval 'cd .exec/work && mv a b'"):
                self.assertIsNone(guard.control_reason("Bash", {"command": command}, project, project), command)

    def test_a_cd_that_may_not_have_happened_does_not_hide_the_desk(self):
        with tempfile.TemporaryDirectory() as project:
            os.makedirs(os.path.join(project, ".exec", "work", "x"))
            for command in ("cd .exec && wc -l x &\nmv $'.exec' old", "ls | cd .exec && mv .exec old",
                            "ls | cd .exec && mv .exec old $'x'", "cd .exec/nothing; mv .exec old"):
                self.assertTrue(guard.control_reason("Bash", {"command": command}, project, project), command)

    def test_an_assignment_with_a_space_does_not_hide_the_program_after_it(self):
        with tempfile.TemporaryDirectory() as project:
            os.makedirs(os.path.join(project, ".exec"))
            for command in ("A='b c' 'mv' '.exec' old $'x'", "eval 'A='\"'\"'b c'\"'\"' $\"mv\" .exec old'",
                            "A='b c' eval $'mv .exec old'"):
                self.assertTrue(guard.control_reason("Bash", {"command": command}, project, project), command)

    def test_a_backslash_at_the_end_of_a_line_joins_it_to_the_next(self):
        with tempfile.TemporaryDirectory() as project:
            os.makedirs(os.path.join(project, ".exec"))
            for command in ('mv \\\n.exec $"old"', "m''v \\\n.exec $'old'", "nohup $\"mv\" \\\n.e\"xec\" old",
                            "bash -c 'mv \\\n.exec old' $'x'"):
                self.assertTrue(guard.control_reason("Bash", {"command": command}, project, project), repr(command))

    def test_a_backslash_in_a_comment_does_not_carry_the_comment_onto_the_next_line(self):
        script = os.path.join(ROOT, "skills", "exec-desk", "scripts", "decisions.py")
        for command in ("python3 %s list # \\\ngit push origin main" % script, "ls # x \\\ngit push origin main",
                        "python3 %s list # \\\ngit push origin main" % script.replace("decisions", "dec''isions")):
            self.assertIn("push-main", guard.classify("Bash", {"command": command}, ()), repr(command))

    def test_text_in_a_comment_cannot_swallow_the_next_line(self):
        script = os.path.join(ROOT, "skills", "exec-desk", "scripts", "decisions.py")
        for command in ("python3 %s list # $'\nrm -rf victim # '" % script, "python3 %s list # '\nrm -rf victim # '" % script,
                        'ls # "\nrm -rf victim # "'):
            self.assertIn("delete-data", guard.classify("Bash", {"command": command}, ()), repr(command))

    def test_the_value_a_wrapper_option_takes_is_still_a_path(self):
        with tempfile.TemporaryDirectory() as project:
            os.makedirs(os.path.join(project, ".exec", ".runs"))
            open(os.path.join(project, ".exec", ".runs", "s1.json"), "w").close()
            for command in ("env -C .exec/.r* rm s1.json", "sudo -D .exec/.r* rm s1.json"):
                self.assertTrue(guard.control_reason("Bash", {"command": command}, project, project), command)

    def test_a_long_command_read_loosely_is_checked_quickly(self):
        import time
        command = "echo $'x' " + "a " * 20000
        with tempfile.TemporaryDirectory() as project:
            start = time.monotonic()
            guard.control_reason("Bash", {"command": command}, project, project)
            self.assertLess(time.monotonic() - start, 1)


    def test_an_escaped_space_before_a_hash_does_not_start_a_comment(self):
        with tempfile.TemporaryDirectory() as project:
            os.makedirs(os.path.join(project, ".exec"))
            open(os.path.join(project, ".exec", "inbox.jsonl"), "w").close()
            for command in ("echo a\\ #x; cp README.md .exec/inb*", "echo a\\\t#x; cp README.md .exec/inb*"):
                self.assertTrue(guard.control_reason("Bash", {"command": command}, project, project), command)
        self.assertIn("push-main", guard.classify("Bash", {"command": "echo a\\ #x; git push origin main"}, ()))

    def test_many_shell_or_eval_words_read_loosely_are_checked_quickly(self):
        import time
        with tempfile.TemporaryDirectory() as project:
            for word in ("bash", "eval", "sh -c"):
                command = "echo $'x' " + (word + " ") * 16000
                start = time.monotonic()
                guard.control_reason("Bash", {"command": command}, project, project)
                self.assertLess(time.monotonic() - start, 2, word)


if __name__ == "__main__":
    unittest.main()
