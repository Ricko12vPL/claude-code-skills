"""The desk's memory: facts with a source, a date and a review date; a contradiction is kept and flagged."""
import json, os, subprocess, sys, tempfile, unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(ROOT, "skills", "exec-desk", "scripts")
sys.path.insert(0, SCRIPTS)
sys.path.insert(0, os.path.join(ROOT, "hooks"))
import memory  # noqa: E402
import guard  # noqa: E402


class Memory(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, self.dir, True)

    def run_memory(self, *args, ok=True):
        done = subprocess.run([sys.executable, os.path.join(SCRIPTS, "memory.py")] + list(args), cwd=self.dir,
                              capture_output=True, text=True)
        self.assertEqual(done.returncode == 0, ok, done.stderr)
        return json.loads(done.stdout) if ok and done.stdout.strip() else done

    def add(self, key, value, source, date="2026-12-01", **extra):
        args = ["add", "--key", key, "--value", value, "--source", source, "--date", date]
        for name, given in extra.items():
            args += ["--" + name.replace("_", "-"), given]
        return self.run_memory(*args)

    def test_a_fact_carries_its_source_its_date_and_a_review_date(self):
        fact = self.add("price.list", "19 USD a month", "src/pricing.ts")
        self.assertEqual((fact["id"], fact["source"], fact["date"], fact["review"]), ("M-0001", "src/pricing.ts", "2026-12-01", "2027-03-01"))
        self.assertEqual(self.add("customers.paying", "140", "README.md", review="2026-12-15")["review"], "2026-12-15")
        self.run_memory("add", "--key", "x", "--value", "y", ok=False)   # no source, no fact

    def test_a_contradiction_is_flagged_and_both_facts_are_kept(self):
        self.add("price.list", "19 USD a month", "src/pricing.ts")
        second = self.add("price.list", "67 USD a month", "README.md: 9 400 USD MRR from 140 customers", date="2026-12-07")
        self.assertEqual(second["conflicts_with"], ["M-0001"])
        held = self.run_memory("get", "--key", "price.list")
        self.assertEqual(held["status"], "conflict")
        self.assertEqual([f["value"] for f in held["facts"]], ["19 USD a month", "67 USD a month"])
        self.assertEqual([r["key"] for r in self.run_memory("list", "--conflicts")], ["price.list"])
        with open(os.path.join(self.dir, ".exec", "memory.jsonl")) as fh:
            self.assertEqual(len(fh.readlines()), 2, "nothing is overwritten")

    def test_the_same_value_again_refreshes_the_fact_instead_of_conflicting(self):
        self.add("customers.paying", "140", "README.md")
        again = self.add("customers.paying", "140", "Stripe export", date="2026-12-07")
        self.assertEqual(again["conflicts_with"], [])
        held = self.run_memory("get", "--key", "customers.paying")
        self.assertEqual((held["status"], [f["id"] for f in held["facts"]]), ("ok", ["M-0002"]))

    def test_the_operator_settles_a_conflict_and_the_record_stays(self):
        self.add("price.list", "19 USD a month", "src/pricing.ts")
        self.add("price.list", "29 USD a month", "pricing page", date="2026-12-07")
        settled = self.run_memory("settle", "--key", "price.list", "--keep", "M-0002", "--note", "the page is current")
        self.assertEqual(settled["keep"], "M-0002")
        held = self.run_memory("get", "--key", "price.list")
        self.assertEqual((held["status"], [f["id"] for f in held["facts"]]), ("ok", ["M-0002"]))
        self.assertEqual(self.run_memory("list", "--conflicts"), [])
        self.run_memory("settle", "--key", "price.list", "--keep", "M-0001", ok=True)   # a later answer may reverse it
        self.run_memory("settle", "--key", "price.list", "--keep", "M-0099", ok=False)
        self.run_memory("settle", "--key", "nothing.here", "--keep", "M-0001", ok=False)

    def test_facts_due_for_review_are_listed(self):
        self.add("price.list", "19 USD a month", "src/pricing.ts", review="2026-12-05")
        self.add("customers.paying", "140", "README.md", review="2027-01-10")
        self.assertEqual([r["key"] for r in self.run_memory("list", "--due", "--today", "2026-12-07")], ["price.list"])
        self.assertEqual([r["key"] for r in self.run_memory("list")], ["customers.paying", "price.list"])

    def test_the_same_value_again_refreshes_one_side_of_an_open_conflict(self):
        self.add("price.list", "19 USD", "a")
        self.add("price.list", "29 USD", "b")
        self.add("price.list", "19 USD", "c", date="2026-12-07")
        held = self.run_memory("get", "--key", "price.list")
        self.assertEqual((held["status"], [f["id"] for f in held["facts"]]), ("conflict", ["M-0002", "M-0003"]))

    def test_a_line_missing_its_fields_is_skipped_and_ids_never_repeat(self):
        self.add("a", "1", "s")
        with open(os.path.join(self.dir, ".exec", "memory.jsonl"), "a") as fh:
            fh.write('{"type": "fact", "key": "k"}\n{"type": "fact", "id": "M-0007", "key": "b", "value": "2", "source": "s", "review": "2027-01-01", "date": "2026-12-01"}\n'
                     '{"type": "settle", "key": "a"}\n{"type": "fact", "id": "M-0008", "key": "c", "value": ["x"], "source": "s", "review": "2027-01-01", "date": "2026-12-01"}\n')
        self.assertEqual([r["key"] for r in self.run_memory("list")], ["a", "b"])
        self.assertEqual(self.add("d", "4", "s")["id"], "M-0008", "the next id follows the highest, not the count")

    def test_facts_added_at_the_same_time_get_different_ids(self):
        script = os.path.join(SCRIPTS, "memory.py")
        procs = [subprocess.Popen([sys.executable, script, "add", "--key", "price.list", "--value", "%d USD" % n, "--source", "s"],
                                  cwd=self.dir, stdout=subprocess.PIPE, stderr=subprocess.PIPE) for n in range(12)]
        for p in procs:
            p.communicate()
        ids = [json.loads(line)["id"] for line in open(os.path.join(self.dir, ".exec", "memory.jsonl"))]
        self.assertEqual(len(ids), 12)
        self.assertEqual(len(set(ids)), 12, ids)

    def test_a_line_cut_short_does_not_swallow_the_next_fact(self):
        path = os.path.join(self.dir, ".exec", "memory.jsonl")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as fh:
            fh.write('{"type": "fact", "id": "M-0001", "key": "a"')   # a write cut short, no newline
        subprocess.run([sys.executable, os.path.join(SCRIPTS, "memory.py"), "add", "--key", "price.list", "--value", "29 USD",
                        "--source", "s"], cwd=self.dir, check=True, capture_output=True)
        listed = subprocess.run([sys.executable, os.path.join(SCRIPTS, "memory.py"), "get", "--key", "price.list"],
                                cwd=self.dir, capture_output=True, text=True)
        self.assertIn("29 USD", listed.stdout)

    def test_without_flock_the_lock_falls_back_to_msvcrt(self):
        import decisions
        calls = []

        class FakeMsvcrt:
            LK_LOCK, LK_UNLCK = 1, 0

            def locking(self, fd, mode, size):
                calls.append((mode, size))

        saved = decisions.fcntl, getattr(decisions, "msvcrt", None)
        decisions.fcntl, decisions.msvcrt = None, FakeMsvcrt()
        try:
            with decisions.locked(os.path.join(self.dir, "x.jsonl")):
                calls.append("inside")
        finally:
            decisions.fcntl, decisions.msvcrt = saved
        self.assertEqual(calls, [(1, 1), "inside", (0, 1)])
        import errno

        class Broken(FakeMsvcrt):
            def locking(self, fd, mode, size):
                raise OSError(errno.EBADF, "bad file descriptor")
        decisions.fcntl, decisions.msvcrt = None, Broken()
        try:
            with self.assertRaises(OSError):   # only a lock someone else holds is waited for
                with decisions.locked(os.path.join(self.dir, "x.jsonl")):
                    pass
        finally:
            decisions.fcntl, decisions.msvcrt = saved
        decisions.fcntl, decisions.msvcrt = None, None
        try:
            with self.assertRaises(SystemExit):
                with decisions.locked(os.path.join(self.dir, "x.jsonl")):
                    pass
        finally:
            decisions.fcntl, decisions.msvcrt = saved

    def test_a_fact_is_the_desk_s_unless_someone_else_is_named(self):
        self.assertEqual(self.add("a", "1", "s")["by"], "desk")
        self.assertEqual(self.add("b", "1", "s", by="operator")["by"], "operator")

    def test_a_line_that_does_not_parse_is_skipped(self):
        self.add("price.list", "19 USD a month", "src/pricing.ts")
        with open(os.path.join(self.dir, ".exec", "memory.jsonl"), "a") as fh:
            fh.write("not json\n")
        self.assertEqual(self.run_memory("get", "--key", "price.list")["status"], "ok")
        self.assertEqual(self.add("x", "1", "y")["id"], "M-0002")


class Guarded(unittest.TestCase):
    """The memory is changed through memory.py, and settling a conflict is the operator's."""

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, self.dir, True)
        os.makedirs(os.path.join(self.dir, ".exec"))
        with open(os.path.join(self.dir, ".exec", "config.json"), "w") as fh:
            json.dump({"guard": "ask"}, fh)

    def decide(self, command, unattended=False, agent=None):
        payload = {"tool_name": "Bash", "tool_input": {"command": command}, "cwd": self.dir, "session_id": "s"}
        if agent:
            payload["agent_type"] = agent
        out = guard.decide(payload, self.dir, "2026-12-07", env={"EXEC_DESK_UNATTENDED": "1"} if unattended else {})
        return out and out["hookSpecificOutput"]["permissionDecision"]

    def test_writing_the_memory_by_hand_is_held(self):
        for command in ("echo '{}' >> .exec/memory.jsonl", "cp x .exec/memory.jsonl", "cd .exec; rm memory.jsonl"):
            self.assertEqual(self.decide(command), "ask", command)
        self.assertIsNone(self.decide("cat .exec/memory.jsonl"))
        script = os.path.join(SCRIPTS, "memory.py")
        self.assertIsNone(self.decide('python3 "%s" add --key k --value v --source s' % script))
        self.assertIsNone(self.decide('python3 "%s" add --key k --value v --source s' % script, unattended=True))

    def test_only_the_operator_settles_a_conflict(self):
        settle = 'python3 "%s" settle --key price.list --keep M-0002' % os.path.join(SCRIPTS, "memory.py")
        self.assertIsNone(self.decide(settle))
        payload = {"tool_name": "Bash", "tool_input": {"command": settle}, "cwd": self.dir, "session_id": "s", "agent_type": "exec-desk:desk"}
        reason = guard.decide(payload, self.dir, "2026-12-07", env={})["hookSpecificOutput"]["permissionDecisionReason"]
        self.assertIn("settle a conflict in the desk's memory", reason)
        self.assertEqual(self.decide(settle, unattended=True), "deny")
        self.assertEqual(self.decide(settle, agent="exec-desk:cfo"), "deny")
        self.assertIsNone(self.decide('python3 "%s" add --key k --value v --source s' % os.path.join(SCRIPTS, "memory.py"),
                                      agent="exec-desk:cfo"), "a role may remember what it found, with its source")


if __name__ == "__main__":
    unittest.main()
