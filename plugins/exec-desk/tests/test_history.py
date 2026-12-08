"""history.py: past Claude Code sessions of a project, written to .exec/history.md."""
import json, os, shutil, subprocess, sys, tempfile, unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "skills", "exec-desk", "scripts", "history.py")
sys.path.insert(0, os.path.dirname(SCRIPT))
import history  # noqa: E402


def entry(kind, content, cwd=None, **extra):
    row = {"type": kind, "message": {"role": kind, "content": content}, "timestamp": "2026-12-01T10:00:00Z"}
    if cwd:
        row["cwd"] = cwd
    row.update(extra)
    return json.dumps(row)


class History(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.home = os.path.join(self.tmp.name, "home")
        self.project = os.path.join(self.tmp.name, "my.app")
        os.makedirs(self.project)
        self.store = os.path.join(self.home, ".claude", "projects")

    def write_session(self, folder, name, rows, mtime):
        d = os.path.join(self.store, folder)
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, name + ".jsonl")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(rows) + "\nnot json\n")
        os.utime(path, (mtime, mtime))

    def run_script(self, *args, cwd=None, project_dir=None):
        env = dict(os.environ, EXEC_DESK_HISTORY_HOME=self.home)
        env.pop("CLAUDE_PROJECT_DIR", None)
        if project_dir:
            env["CLAUDE_PROJECT_DIR"] = project_dir
        return subprocess.run([sys.executable, SCRIPT, *args], cwd=cwd or self.project, env=env,
                              capture_output=True, text=True)

    def read(self):
        with open(os.path.join(self.project, ".exec", "history.md"), encoding="utf-8") as fh:
            return fh.read()

    def test_keeps_requests_and_last_answer_and_leaves_the_rest_out(self):
        key = history.project_key(self.project)
        self.assertNotIn(".", key)
        self.write_session(key, "a", [
            entry("user", "How do we score calls?", cwd=self.project),
            entry("assistant", [{"type": "text", "text": "First answer."}, {"type": "tool_use", "name": "Bash"}]),
            entry("user", [{"type": "tool_result", "content": "secret tool output"}]),
            entry("user", "<system-reminder>internal</system-reminder>"),
            entry("user", "subagent request", isSidechain=True),
            entry("user", "meta line", isMeta=True),
            entry("user", "Fix the pipeline status"),
            entry("assistant", [{"type": "text", "text": "Fixed in PR 12."}]),
        ], 1000)
        r = self.run_script()
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(json.loads(r.stdout)["sessions"], 1)
        with open(os.path.join(self.project, ".exec", "history.md"), encoding="utf-8") as fh:
            text = fh.read()
        self.assertIn("- How do we score calls?", text)
        self.assertIn("- Fix the pipeline status", text)
        self.assertIn("Last answer: Fixed in PR 12.", text)
        for hidden in ("secret tool output", "internal", "subagent request", "meta line", "First answer"):
            self.assertNotIn(hidden, text)

    def test_newest_first_with_worktrees_and_a_size_limit(self):
        key = history.project_key(self.project)
        sub = os.path.join(self.project, "web")
        self.write_session(key, "old", [entry("user", "old question " + "x" * 400, cwd=self.project)]
                           + [entry("user", "y" * 450)] * 2, 1000)
        self.write_session(key + "-web", "new", [entry("user", "new question", cwd=sub)], 2000)
        self.write_session(key + "2", "other", [entry("user", "a project with a longer name", cwd=self.project + "2")], 2500)
        self.write_session(key + "-x", "nocwd", [entry("user", "no recorded folder")], 2600)
        self.write_session("-somewhere-else", "other", [entry("user", "not this project", cwd="/elsewhere")], 3000)
        r = self.run_script()
        with open(os.path.join(self.project, ".exec", "history.md"), encoding="utf-8") as fh:
            text = fh.read()
        self.assertLess(text.index("new question"), text.index("old question"))
        self.assertNotIn("not this project", text)
        self.assertNotIn("longer name", text)
        self.assertNotIn("no recorded folder", text)
        self.assertEqual(json.loads(r.stdout)["found"], 2)
        r = self.run_script("--max-kb", "1")
        with open(os.path.join(self.project, ".exec", "history.md"), encoding="utf-8") as fh:
            text = fh.read()
        self.assertIn("new question", text)
        self.assertNotIn("old question", text)

    def test_size_limit_counts_bytes_and_the_header(self):
        key = history.project_key(self.project)
        for n in range(6):
            self.write_session(key, "s%d" % n, [entry("user", "\u0105" * 400, cwd=self.project)], 1000 + n)
        r = self.run_script("--max-kb", "2")
        path = os.path.join(self.project, ".exec", "history.md")
        self.assertLessEqual(os.path.getsize(path), 2 * 1024)
        kept = json.loads(r.stdout)["sessions"]
        self.assertGreaterEqual(kept, 1)
        # counted as characters, about four of these 400-character sessions would fit in 2 KB; as bytes, two
        self.assertLessEqual(kept, 2)

    def test_never_writes_through_a_link(self):
        exec_dir = os.path.join(self.project, ".exec")
        os.makedirs(exec_dir)
        target = os.path.join(exec_dir, "decisions.jsonl")
        with open(target, "w") as fh:
            fh.write("keep\n")
        os.symlink(target, os.path.join(exec_dir, "history.md"))
        r = self.run_script()
        self.assertNotEqual(r.returncode, 0)
        with open(target) as fh:
            self.assertEqual(fh.read(), "keep\n")
        other = os.path.join(self.tmp.name, "elsewhere")
        os.makedirs(other)
        os.remove(os.path.join(exec_dir, "history.md"))
        shutil.rmtree(exec_dir)
        os.symlink(other, exec_dir)
        r = self.run_script()
        self.assertNotEqual(r.returncode, 0)
        self.assertEqual(os.listdir(other), [])

    def test_takes_no_path_from_the_command_line(self):
        r = self.run_script("--root", "/tmp")
        self.assertNotEqual(r.returncode, 0)
        r = self.run_script("--out", "/tmp/x.md")
        self.assertNotEqual(r.returncode, 0)

    def test_secrets_shell_lines_and_summaries_stay_out(self):
        key = history.project_key(self.project)
        self.write_session(key, "s", [
            entry("user", "use OPENAI_API_KEY=sk-abcdefghijklmnop1234 and ghp_abcdefghijklmnopqrstuvwxyz12", cwd=self.project),
            entry("user", "<bash-input>cat .env</bash-input>"),
            entry("user", "<bash-stdout>DB_PASSWORD=hunter2</bash-stdout>"),
            entry("user", "<task-notification>done</task-notification>"),
            entry("user", "summary of everything", isCompactSummary=True),
            entry("user", "broken \ud83e char"),
            entry("assistant", [{"type": "text", "text": "Set STRIPE_SECRET=sk_live_abcdefgh1234 there."}]),
        ], 1000)
        r = self.run_script()
        self.assertEqual(r.returncode, 0, r.stderr)
        text = self.read()
        for hidden in ("sk-abcdefghijklmnop1234", "ghp_", "cat .env", "hunter2", "task-notification", "summary of everything",
                       "sk_live_"):
            self.assertNotIn(hidden, text)
        self.assertIn("[redacted]", text)
        self.assertIn("broken", text)
        with open(os.path.join(self.project, ".exec", ".gitignore")) as fh:
            self.assertIn("history.md", fh.read().split())
        self.run_script()
        with open(os.path.join(self.project, ".exec", ".gitignore")) as fh:
            self.assertEqual(fh.read().split().count("history.md"), 1)

    def test_inside_claude_code_it_writes_into_the_project_wherever_the_shell_is(self):
        elsewhere = os.path.join(self.tmp.name, "other")
        os.makedirs(elsewhere)
        r = self.run_script(cwd=elsewhere, project_dir=self.project)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(os.path.isfile(os.path.join(self.project, ".exec", "history.md")))
        self.assertFalse(os.path.exists(os.path.join(elsewhere, ".exec")))

    def test_no_sessions_writes_an_empty_history(self):
        r = self.run_script()
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(json.loads(r.stdout)["sessions"], 0)
        self.assertTrue(os.path.isfile(os.path.join(self.project, ".exec", "history.md")))


if __name__ == "__main__":
    unittest.main()
