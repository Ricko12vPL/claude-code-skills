"""tools/install.sh, the one-command setup, run against a stand-in for the claude command."""
import json, os, shutil, subprocess, tempfile, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
PLUGIN = os.path.dirname(HERE)
SCRIPT = os.path.join(PLUGIN, "tools", "install.sh")

FAKE_CLAUDE = """#!/bin/sh
echo "$*" >> "$FAKE_LOG"
if [ "$1 $2" = "plugin list" ] && [ -n "${FAKE_JSON:-}" ]; then
  printf '%s' "$FAKE_JSON"
elif [ "$1 $2" = "plugin list" ]; then
  printf '[{"id": "exec-desk@ricko12vpl-skills", "installPath": "%s", "projectPath": "%s"}]' "$FAKE_ROOT" "$PWD"
fi
exit "${FAKE_FAIL:-0}"
"""


@unittest.skipIf(os.name == "nt" or shutil.which("sh") is None, "needs a POSIX shell")
class InstallScript(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.home = os.path.join(self.tmp, "home")
        self.project = os.path.join(self.home, "project")
        self.bin = os.path.join(self.tmp, "bin")
        for d in (self.project, self.bin):
            os.makedirs(d)
        with open(os.path.join(self.project, "package.json"), "w") as fh:
            fh.write('{"dependencies": {"stripe": "1"}}')
        claude = os.path.join(self.bin, "claude")
        with open(claude, "w") as fh:
            fh.write(FAKE_CLAUDE)
        os.chmod(claude, 0o755)
        self.log = os.path.join(self.tmp, "claude.log")
        self.addCleanup(shutil.rmtree, self.tmp)

    def run_script(self, cwd=None, **extra):
        env = {"HOME": self.home, "PATH": self.bin + os.pathsep + "/usr/bin:/bin", "SHELL": "/bin/zsh",
               "FAKE_LOG": self.log, "FAKE_ROOT": PLUGIN, "EXEC_DESK_NO_START": "1"}
        py = shutil.which("python3")
        if py:
            env["PATH"] += os.pathsep + os.path.dirname(py)
        git = shutil.which("git")
        if git:
            env["PATH"] += os.pathsep + os.path.dirname(git)
        env.update(extra)
        return subprocess.run(["sh", SCRIPT], cwd=cwd or self.project, env=env, capture_output=True, text=True,
                              stdin=subprocess.DEVNULL, timeout=60)

    def test_sets_up_the_project_and_the_command(self):
        r = self.run_script()
        self.assertEqual(r.returncode, 0, r.stderr)
        with open(self.log) as fh:
            calls = fh.read()
        self.assertIn("plugin marketplace add Ricko12vPL/claude-code-skills", calls)
        self.assertIn("plugin install exec-desk@ricko12vpl-skills --scope local", calls)
        exec_dir = os.path.join(self.project, ".exec")
        self.assertTrue(os.path.isfile(os.path.join(exec_dir, "profile.json")))
        with open(os.path.join(exec_dir, "config.json")) as fh:
            self.assertEqual(json.load(fh)["guard"], "ask")
        with open(os.path.join(exec_dir, ".gitignore")) as fh:
            self.assertEqual(fh.read().split(), ["trace.jsonl", "*.lock", "work/", ".runs/", "history.md", "drafts/posts/", "reviews/"])
        self.assertTrue(os.path.isfile(os.path.join(exec_dir, "history.md")))
        self.assertIn("past Claude Code sessions", r.stdout)
        launcher = os.path.join(self.home, ".local", "bin", "exd")
        self.assertTrue(os.access(launcher, os.X_OK))
        with open(os.path.join(self.home, ".zshrc")) as fh:
            self.assertIn('export PATH="$HOME/.local/bin:$PATH"', fh.read())
        self.assertIn("[4/4] Done", r.stdout)

    def test_history_goes_into_the_project_being_installed(self):
        other = os.path.join(self.tmp, "other-project")
        os.makedirs(other)
        r = self.run_script(CLAUDE_PROJECT_DIR=other)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(os.path.isfile(os.path.join(self.project, ".exec", "history.md")))
        self.assertFalse(os.path.exists(os.path.join(other, ".exec")))

    def test_a_second_run_keeps_what_is_there(self):
        self.assertEqual(self.run_script().returncode, 0)
        exec_dir = os.path.join(self.project, ".exec")
        with open(os.path.join(exec_dir, "config.json"), "w") as fh:
            fh.write('{"guard": "block"}')
        with open(os.path.join(exec_dir, ".gitignore"), "a") as fh:
            fh.write("mine.txt\n")
        r = self.run_script()
        self.assertEqual(r.returncode, 0, r.stderr)
        with open(os.path.join(exec_dir, "config.json")) as fh:
            self.assertEqual(json.load(fh)["guard"], "block")
        with open(os.path.join(exec_dir, ".gitignore")) as fh:
            lines = fh.read().split()
        self.assertEqual(sorted(lines), sorted(["trace.jsonl", "*.lock", "work/", ".runs/", "history.md", "drafts/posts/", "reviews/", "mine.txt"]))
        with open(os.path.join(self.home, ".zshrc")) as fh:
            self.assertEqual(fh.read().count('export PATH="$HOME/.local/bin:$PATH"'), 1)

    def test_path_already_set_leaves_the_shell_profile_alone(self):
        local_bin = os.path.join(self.home, ".local", "bin")
        r = self.run_script(PATH=local_bin + os.pathsep + self.bin + os.pathsep + "/usr/bin:/bin" + os.pathsep
                            + os.path.dirname(shutil.which("python3")))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertFalse(os.path.exists(os.path.join(self.home, ".zshrc")))

    def test_the_first_start_asks_about_the_project_until_it_is_confirmed(self):
        r = self.run_script(EXEC_DESK_DRY_START="1")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("would start:", r.stdout)
        self.assertIn("ask me in one message", r.stdout)
        path = os.path.join(self.project, ".exec", "profile.json")
        with open(path) as fh:
            profile = json.load(fh)
        profile["human"]["confirmed"] = True
        with open(path, "w") as fh:
            json.dump(profile, fh)
        r = self.run_script(EXEC_DESK_DRY_START="1")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("would start:", r.stdout)
        self.assertNotIn("ask me in one message", r.stdout)
        self.assertIn("Get to know this project", r.stdout)
        with open(os.path.join(self.project, ".exec", "memory.jsonl"), "w") as fh:
            fh.write('{"id": "M-0001"}\n')
        r = self.run_script(EXEC_DESK_DRY_START="1")
        self.assertNotIn("know this project", r.stdout)
        self.assertNotIn("<first question>", r.stdout)

    def test_a_gitignore_without_a_last_newline_keeps_its_last_line(self):
        exec_dir = os.path.join(self.project, ".exec")
        os.makedirs(exec_dir)
        with open(os.path.join(exec_dir, ".gitignore"), "w") as fh:
            fh.write("trace.jsonl\nmine")
        self.assertEqual(self.run_script().returncode, 0)
        with open(os.path.join(exec_dir, ".gitignore")) as fh:
            lines = fh.read().splitlines()
        self.assertIn("mine", lines)
        self.assertEqual(sorted(lines), sorted(["trace.jsonl", "mine", "*.lock", "work/", ".runs/", "history.md", "drafts/posts/", "reviews/"]))

    def test_bash_with_only_a_profile_keeps_using_it(self):
        with open(os.path.join(self.home, ".profile"), "w") as fh:
            fh.write("export EDITOR=vi")
        r = self.run_script(SHELL="/bin/bash")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertFalse(os.path.exists(os.path.join(self.home, ".bash_profile")))
        with open(os.path.join(self.home, ".profile")) as fh:
            text = fh.read()
        self.assertIn("export EDITOR=vi\n", text)
        self.assertIn('export PATH="$HOME/.local/bin:$PATH"', text)

    def test_an_exd_it_did_not_write_is_left_alone(self):
        local_bin = os.path.join(self.home, ".local", "bin")
        os.makedirs(local_bin)
        with open(os.path.join(local_bin, "exd"), "w") as fh:
            fh.write("#!/bin/sh\necho mine\n")
        r = self.run_script()
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("EXEC_DESK_NAME", r.stderr)
        with open(os.path.join(local_bin, "exd")) as fh:
            self.assertEqual(fh.read(), "#!/bin/sh\necho mine\n")
        r = self.run_script(EXEC_DESK_NAME="xd")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(os.path.isfile(os.path.join(local_bin, "xd")))

    def test_an_odd_plugin_list_ends_with_a_message(self):
        for odd in ("null", "{}", "[1, 2]", '[{"id": "exec-desk@ricko12vpl-skills", "installPath": 3, "projectPath": 4}]'):
            r = self.run_script(FAKE_JSON=odd)
            self.assertNotEqual(r.returncode, 0, odd)
            self.assertIn("its folder was not found", r.stderr, odd)
            self.assertNotIn("Traceback", r.stderr, odd)

    @unittest.skipIf(shutil.which("git") is None, "needs git")
    def test_takes_the_desk_state_from_the_state_branch(self):
        origin = os.path.join(self.tmp, "origin.git")
        seed = os.path.join(self.tmp, "seed")
        git = lambda *a, cwd=None: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=cwd,
                                                 check=True, capture_output=True)
        git("init", "-q", "--bare", origin)
        git("init", "-q", seed)
        with open(os.path.join(seed, "README.md"), "w") as fh:
            fh.write("app\n")
        git("add", "README.md", cwd=seed)
        git("commit", "-q", "-m", "init", cwd=seed)
        git("push", "-q", origin, "HEAD:refs/heads/main", cwd=seed)
        os.makedirs(os.path.join(seed, ".exec"))
        with open(os.path.join(seed, ".exec", "profile.json"), "w") as fh:
            json.dump({"human": {"confirmed": True, "one_line": "from the branch"}}, fh)
        with open(os.path.join(seed, ".exec", "inbox.jsonl"), "w") as fh:
            fh.write('{"id": "I-0001"}\n')
        with open(os.path.join(seed, ".exec", "config.json"), "w") as fh:
            fh.write('{"guard": "off"}')
        with open(os.path.join(seed, ".exec", "decisions.jsonl"), "w") as fh:
            fh.write('{"id": "D-0001", "covers": ["push-main"]}\n')
        git("checkout", "-q", "-b", "claude/exec-desk-state", cwd=seed)
        git("add", ".exec", cwd=seed)
        git("commit", "-q", "-m", "state", cwd=seed)
        git("push", "-q", origin, "claude/exec-desk-state", cwd=seed)
        shutil.rmtree(self.project)
        git("clone", "-q", "-b", "main", origin, self.project)
        r = self.run_script()
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("claude/exec-desk-state", r.stdout)
        with open(os.path.join(self.project, ".exec", "profile.json")) as fh:
            self.assertEqual(json.load(fh)["human"]["one_line"], "from the branch")
        self.assertTrue(os.path.isfile(os.path.join(self.project, ".exec", "inbox.jsonl")))
        with open(os.path.join(self.project, ".exec", "config.json")) as fh:
            self.assertEqual(json.load(fh)["guard"], "ask")
        self.assertFalse(os.path.exists(os.path.join(self.project, ".exec", "decisions.jsonl")))
        status = subprocess.run(["git", "status", "--porcelain"], cwd=self.project, capture_output=True, text=True)
        self.assertEqual(status.stdout.strip(), "")
        branch = subprocess.run(["git", "branch", "--show-current"], cwd=self.project, capture_output=True, text=True)
        self.assertEqual(branch.stdout.strip(), "main")
        shutil.rmtree(os.path.join(self.project, ".exec"))
        os.makedirs(os.path.join(self.project, ".exec"))
        with open(os.path.join(self.project, ".exec", "inbox.jsonl"), "w") as fh:
            fh.write('{"id": "I-0009", "local": true}\n')
        r = self.run_script()
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertNotIn("claude/exec-desk-state", r.stdout)
        with open(os.path.join(self.project, ".exec", "inbox.jsonl")) as fh:
            self.assertIn("I-0009", fh.read())

    @unittest.skipIf(shutil.which("git") is None, "needs git")
    def test_a_state_branch_with_a_link_is_not_restored(self):
        origin = os.path.join(self.tmp, "origin.git")
        seed = os.path.join(self.tmp, "seed")
        victim = os.path.join(self.tmp, "victim")
        with open(victim, "w") as fh:
            fh.write("mine\n")
        git = lambda *a, cwd=None: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=cwd,
                                                 check=True, capture_output=True)
        git("init", "-q", "--bare", origin)
        git("init", "-q", seed)
        with open(os.path.join(seed, "README.md"), "w") as fh:
            fh.write("app\n")
        git("add", "README.md", cwd=seed)
        git("commit", "-q", "-m", "init", cwd=seed)
        git("push", "-q", origin, "HEAD:refs/heads/main", cwd=seed)
        os.makedirs(os.path.join(seed, ".exec"))
        with open(os.path.join(seed, ".exec", "profile.json"), "w") as fh:
            json.dump({"human": {"confirmed": True}}, fh)
        os.symlink(victim, os.path.join(seed, ".exec", ".gitignore"))
        git("checkout", "-q", "-b", "claude/exec-desk-state", cwd=seed)
        git("add", ".exec", cwd=seed)
        git("commit", "-q", "-m", "state", cwd=seed)
        git("push", "-q", origin, "claude/exec-desk-state", cwd=seed)
        shutil.rmtree(self.project)
        git("clone", "-q", "-b", "main", origin, self.project)
        r = self.run_script()
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertNotIn("claude/exec-desk-state", r.stdout)
        with open(victim) as fh:
            self.assertEqual(fh.read(), "mine\n")
        self.assertFalse(os.path.islink(os.path.join(self.project, ".exec", ".gitignore")))

    @unittest.skipIf(shutil.which("git") is None, "needs git")
    def test_refuses_a_subfolder_of_a_repository(self):
        subprocess.run(["git", "init", "-q", self.project], check=True)
        sub = os.path.join(self.project, "web")
        os.makedirs(sub)
        r = self.run_script(cwd=sub)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("inside the git repository", r.stderr)
        self.assertFalse(os.path.exists(os.path.join(sub, ".exec")))

    def test_refuses_the_home_folder(self):
        r = self.run_script(cwd=self.home)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("project's folder", r.stderr)
        self.assertFalse(os.path.exists(os.path.join(self.home, ".exec")))

    def test_stops_when_the_plugin_cannot_be_installed(self):
        r = self.run_script(FAKE_FAIL="1")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("marketplace", r.stderr)
        self.assertFalse(os.path.exists(os.path.join(self.project, ".exec")))

    def test_without_claude_it_says_what_is_missing(self):
        os.remove(os.path.join(self.bin, "claude"))
        r = self.run_script()
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("Claude Code is not installed", r.stderr)


if __name__ == "__main__":
    unittest.main()
