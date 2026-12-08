"""repeats.py finds work that keeps coming back: candidates for a routine or a skill."""
import json, os, subprocess, sys, tempfile, unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(ROOT, "skills", "exec-desk", "scripts")
sys.path.insert(0, SCRIPTS)
import repeats  # noqa: E402


def run(cwd, *args):
    done = subprocess.run([sys.executable, os.path.join(SCRIPTS, "repeats.py")] + list(args), cwd=cwd, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


class Normalise(unittest.TestCase):
    def test_ids_numbers_and_dates_do_not_make_two_tasks_different(self):
        same = ["Rotate the staging API key (2026-11-02)", "rotate the staging api key, 2026-11-09", "Rotate the staging API key #412",
                "Rotate the  staging API key for D-0003", "Rotate the staging API key: 3f9a2c1"]
        self.assertEqual(len({repeats.normalise(t) for t in same}), 1, [repeats.normalise(t) for t in same])
        self.assertNotEqual(repeats.normalise("Rotate the staging API key"), repeats.normalise("Rotate the production API key"))


class Scan(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, self.dir, True)
        os.makedirs(os.path.join(self.dir, ".exec"))
        items = []
        for n, day in enumerate(["2026-11-10", "2026-11-17", "2026-11-24", "2026-12-01"], 1):
            items.append({"type": "item", "id": "I-%04d" % n, "ts": day + "T09:12:44.123Z", "kind": "approval", "routine": "", "title": "Rotate the staging API key (%s)" % day})
            items.append({"type": "resolve", "id": "I-%04d" % n, "status": "done", "ts": day})
        items.append({"type": "item", "id": "I-0009", "ts": "2026-12-02T10:00:00Z", "kind": "note", "routine": "", "title": "Check the invoice export"})
        items.append({"type": "item", "id": "I-0010", "ts": "2026-09-01T10:00:00Z", "kind": "note", "routine": "", "title": "Rotate the staging API key (old)"})
        with open(os.path.join(self.dir, ".exec", "inbox.jsonl"), "w") as fh:
            fh.write("\n".join(json.dumps(i) for i in items) + "\nnot json\n")
        git = lambda *a, **env: subprocess.run(["git", "-C", self.dir] + list(a), check=True, capture_output=True,
                                               env=dict(os.environ, **env))
        git("init", "-q", "-b", "main")
        for n, day in enumerate(["2026-11-20", "2026-11-27", "2026-12-04"], 1):
            with open(os.path.join(self.dir, "CHANGELOG.md"), "a") as fh:
                fh.write("x\n")
            git("add", "-A")
            git("-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", "Bump dependencies (#%d)" % (100 + n),
                GIT_AUTHOR_DATE=day + "T10:00:00", GIT_COMMITTER_DATE=day + "T10:00:00")

    def test_work_seen_three_times_or_more_in_the_window_is_found(self):
        found = run(self.dir, "scan", "--today", "2026-12-07", "--days", "35")
        self.assertEqual([(f["count"], f["sources"]) for f in found], [(4, {"inbox": 4}), (3, {"git": 3})])
        self.assertEqual(found[0]["examples"][0], "Rotate the staging API key (2026-11-10)")
        self.assertEqual((found[0]["first"], found[0]["last"]), ("2026-11-10", "2026-12-01"))
        self.assertEqual(found[0]["handled_by_hand"], 4, "every one was resolved by the operator")

    def test_what_the_desk_already_files_by_itself_is_not_proposed_again(self):
        with open(os.path.join(self.dir, ".exec", "inbox.jsonl"), "a") as fh:
            for n, day in enumerate(["2026-11-20", "2026-11-27", "2026-12-04"]):
                fh.write(json.dumps({"type": "item", "id": "I-01%02d" % n, "ts": day + "T07:23:00Z", "kind": "review", "routine": "review-due",
                                     "title": "Decision D-000%d is due for review" % n}) + "\n")
                fh.write(json.dumps({"type": "item", "id": "I-02%02d" % n, "ts": day + "T16:29:00Z", "kind": "note", "routine": "",
                                     "title": "Worth automating: rotate the staging api key"}) + "\n")
        patterns = [f["pattern"] for f in run(self.dir, "scan", "--today", "2026-12-07", "--days", "35")]
        self.assertFalse(any("due for review" in p or "worth automating" in p for p in patterns), patterns)

    def test_the_window_and_the_threshold_can_be_set(self):
        self.assertEqual(run(self.dir, "scan", "--today", "2026-12-07", "--days", "10"), [])
        self.assertEqual(len(run(self.dir, "scan", "--today", "2026-12-07", "--days", "35", "--min", "4")), 1)

    def test_items_written_by_inbox_py_are_counted(self):
        with tempfile.TemporaryDirectory() as d:
            for n in range(3):
                subprocess.run([sys.executable, os.path.join(SCRIPTS, "inbox.py"), "add", "--kind", "approval",
                                "--title", "Rotate the staging API key #%d" % n], cwd=d, check=True, capture_output=True)
            import datetime
            found = run(d, "scan", "--today", datetime.date.today().isoformat())
            self.assertEqual([f["count"] for f in found], [3])

    def test_a_project_without_git_or_inbox_gives_an_empty_list(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(run(d, "scan", "--today", "2026-12-07"), [])


if __name__ == "__main__":
    unittest.main()
