"""history.py: past Claude Code sessions of a project, written to .exec/history.md."""
import json, os, subprocess, sys, tempfile, unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "skills", "exec-desk", "scripts", "history.py")
sys.path.insert(0, os.path.dirname(SCRIPT))
import history  # noqa: E402


def entry(kind, content, **extra):
    row = {"type": kind, "message": {"role": kind, "content": content}, "timestamp": "2026-12-01T10:00:00Z"}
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

    def run_script(self, *args):
        return subprocess.run([sys.executable, SCRIPT, "--root", self.project, "--home", self.home, *args],
                              capture_output=True, text=True)

    def test_keeps_requests_and_last_answer_and_leaves_the_rest_out(self):
        key = history.project_key(self.project)
        self.assertNotIn(".", key)
        self.write_session(key, "a", [
            entry("user", "How do we score calls?"),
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
        self.write_session(key, "old", [entry("user", "old question " + "x" * 400)] + [entry("user", "y" * 450)] * 2, 1000)
        self.write_session(key + "-wt", "new", [entry("user", "new question")], 2000)
        self.write_session("-somewhere-else", "other", [entry("user", "not this project")], 3000)
        r = self.run_script()
        with open(os.path.join(self.project, ".exec", "history.md"), encoding="utf-8") as fh:
            text = fh.read()
        self.assertLess(text.index("new question"), text.index("old question"))
        self.assertNotIn("not this project", text)
        self.assertEqual(json.loads(r.stdout)["found"], 2)
        r = self.run_script("--max-kb", "1")
        with open(os.path.join(self.project, ".exec", "history.md"), encoding="utf-8") as fh:
            text = fh.read()
        self.assertIn("new question", text)
        self.assertNotIn("old question", text)

    def test_no_sessions_writes_an_empty_history(self):
        r = self.run_script()
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(json.loads(r.stdout)["sessions"], 0)
        self.assertTrue(os.path.isfile(os.path.join(self.project, ".exec", "history.md")))


if __name__ == "__main__":
    unittest.main()
