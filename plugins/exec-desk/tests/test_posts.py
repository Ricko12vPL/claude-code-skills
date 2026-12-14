"""posts.py: drafts checked against the publishing policy, and the record of what was published."""
import json, os, subprocess, sys, tempfile, unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "skills", "exec-desk", "scripts", "posts.py")
sys.path.insert(0, os.path.dirname(SCRIPT))
import posts  # noqa: E402

BODY = " ".join(["The calibration error fell when the seeds were pooled."] * 80)


class Posts(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = os.path.realpath(self.tmp.name)
        self.folder = os.path.join(self.root, ".exec", "drafts", "posts", "2027-01-12-calibration")
        os.makedirs(self.folder)
        self.write("sources.md", "- error fell | results/run.csv line 4\n")

    def write(self, name, text):
        with open(os.path.join(self.folder, name), "w", encoding="utf-8") as fh:
            fh.write(text)

    def policy(self, **values):
        with open(os.path.join(self.root, ".exec", "config.json"), "w", encoding="utf-8") as fh:
            json.dump({"guard": "ask", "publishing": values}, fh)

    def run_script(self, *args, today="2027-01-12"):
        env = dict(os.environ, CLAUDE_PROJECT_DIR=self.root, EXEC_DESK_TODAY=today)
        out = subprocess.run([sys.executable, SCRIPT, *args], cwd=self.root, env=env, capture_output=True, text=True)
        return out.returncode, json.loads(out.stdout)

    def test_a_clean_thread_and_post_pass_with_their_measurements(self):
        self.policy(x_max_chars=280, x_max_posts=3)
        self.write("x.md", "First post with the finding.\n---\nSecond post: https://example.com/" + "a" * 80 + "\n")
        self.write("substack.md", "# Pooling seeds\n## What changed\n\n" + BODY + "\n")
        code, out = self.run_script("check", self.folder)
        self.assertEqual(code, 0, out)
        self.assertEqual(out["x"]["posts"], 2)
        self.assertEqual(out["x"]["lengths"][1], len("Second post: ") + 23, "a link counts 23 however long it is")
        self.assertEqual(out["substack"]["title"], "Pooling seeds")
        self.assertGreater(out["substack"]["minutes"], 1)

    def test_length_posts_emoji_hashtags_and_phrases_are_enforced(self):
        self.policy(x_max_chars=50, x_max_posts=2, banned_phrases=["game changer"])
        smile = chr(0x1F642)
        self.write("x.md", "a" * 49 + smile + "\n---\nA game changer #ml\n---\nthird\n")
        code, out = self.run_script("check", self.folder)
        self.assertEqual(code, 1)
        text = " ".join(out["errors"])
        for needle in ("3 posts", "post 1: 51 characters", "emoji", "hashtags", "game changer"):
            self.assertIn(needle, text)

    def test_the_embargo_and_the_review_period_hold_until_their_dates(self):
        self.policy(venue="NeurIPS 2027", review_until="2027-09-30",
                    embargo=[{"term": "MetaCalib", "until": "2027-09-30"}])
        self.write("x.md", "MetaCalib is our NeurIPS paper, now under review.\n")
        code, out = self.run_script("check", self.folder)
        self.assertEqual(code, 1)
        text = " ".join(out["errors"])
        self.assertIn("MetaCalib", text)
        self.assertIn("announces a submission", text)
        code, out = self.run_script("check", self.folder, today="2027-10-01")
        self.assertEqual(code, 0, out)

    def test_submitted_to_arxiv_is_only_a_warning(self):
        self.policy(venue="NeurIPS 2027", review_until="2027-09-30")
        self.write("x.md", "The preprint is submitted to arXiv today.\n")
        code, out = self.run_script("check", self.folder)
        self.assertEqual(code, 0, out)
        self.assertTrue(any("submitted to" in w for w in out["warnings"]))

    def test_the_usual_ways_of_announcing_a_submission_are_errors(self):
        self.policy(venue="NeurIPS 2027", review_until="2027-09-30")
        for text in ("Just submitted to NeurIPS 2027.", "Submitted our work to NeurIPS today.",
                     "Our paper is currently under submission.", "The paper is under double-blind review.",
                     "Waiting for the NeurIPS reviewers now."):
            self.write("x.md", text + "\n")
            code, out = self.run_script("check", self.folder)
            self.assertEqual(code, 1, text)
            self.assertTrue(out["errors"][0].startswith("x.md: "), out["errors"])
        self.write("x.md", "Still out of reach on 30 September: our NeurIPS paper.\n")
        self.assertEqual(self.run_script("check", self.folder, today="2027-09-30")[0], 1, "the last day is still in the period")

    def test_ordinary_posts_are_not_taken_for_announcements(self):
        self.policy(venue="The Web Conference 2027", review_until="2027-09-30")
        for text in ("Our risk limits are under review this week.", "The paper by Smith shows the opposite.",
                     "Best NeurIPS paper I read this year.", "In my Web Conference 2025 paper we showed it.",
                     "My favourite Web Conference talk.", "Ranked #1 on the benchmark after PR #25.",
                     "Details [below](#method) and a check mark %s." % chr(0x2713)):
            self.write("x.md", text + "\n")
            code, out = self.run_script("check", self.folder)
            self.assertEqual((code, out["errors"]), (0, []), text)
        self.write("x.md", "Waiting time %s.\n" % chr(0x231B))
        self.assertEqual(self.run_script("check", self.folder)[0], 1, "an hourglass shows as emoji")

    def test_a_malformed_policy_is_bad_input_not_a_failed_check(self):
        self.write("x.md", "A post.\n")
        for bad in ({"x_max_chars": "280 chars"}, {"emoji": "false"}, {"banned_phrases": "delve"},
                    {"review_until": "next autumn"}, {"embargo": [{"term": "A", "until": "soon"}]}):
            self.policy(**bad)
            self.assertEqual(self.run_script("check", self.folder)[0], 2, bad)
        self.policy()
        with open(os.path.join(self.folder, "x.md"), "wb") as fh:
            fh.write(b"\xff\xfe bad")
        self.assertEqual(self.run_script("check", self.folder)[0], 2)

    def test_publishing_in_chrome_needs_the_handle_and_the_address(self):
        self.write("x.md", "A post.\n")
        self.policy(post_with="chrome", x_handle="b162543", substack_url="https://example.substack.com")
        self.assertEqual(self.run_script("check", self.folder)[0], 0)
        for bad in ({"post_with": "api"}, {"post_with": "chrome", "x_handle": "@b162543"}, {"x_handle": "abc\n"},
                    {"substack_url": "e.substack.com"}, {"substack_url": "https://a.substack.com/p/old-post"}):
            self.policy(**bad)
            self.assertEqual(self.run_script("check", self.folder)[0], 2, bad)
        self.policy(post_with="chrome", x_handle="b162543")
        self.assertEqual(self.run_script("check", self.folder)[0], 0, "no Substack address needed for an X draft alone")
        self.policy(substack_url="https://a.substack.com/")
        self.assertEqual(self.run_script("check", self.folder)[0], 2, "the editor address is built from it: no trailing slash")
        self.policy(post_with="chrome", substack_url="https://a.substack.com")
        code, out = self.run_script("check", self.folder)
        self.assertEqual(code, 1)
        self.assertIn("publishing.x_handle is missing", " ".join(out["errors"]))

    def test_a_leftover_source_note_is_flagged_beside_a_link(self):
        self.write("x.md", "See [the run](https://example.com/r) [source: run.csv].\n")
        code, out = self.run_script("check", self.folder)
        self.assertTrue(any("[source]" in w for w in out["warnings"]), out)

    def test_sources_are_required_and_a_missing_policy_is_said(self):
        os.remove(os.path.join(self.folder, "sources.md"))
        self.write("x.md", "A post.\n")
        code, out = self.run_script("check", self.folder)
        self.assertEqual(code, 1)
        self.assertTrue(any("sources.md" in e for e in out["errors"]))
        self.assertTrue(any("no publishing section" in w for w in out["warnings"]))

    def test_substack_needs_a_title(self):
        self.write("substack.md", "No title here.\n" + BODY)
        code, out = self.run_script("check", self.folder)
        self.assertEqual(code, 1)
        self.assertTrue(any("# <title>" in e for e in out["errors"]))

    def test_record_and_list(self):
        code, out = self.run_script("record", "--dir", self.folder, "--channel", "x", "--url", "https://x.com/a/status/1")
        self.assertEqual(code, 0, out)
        self.assertEqual(out["recorded"]["dir"], ".exec/drafts/posts/2027-01-12-calibration")
        code, out = self.run_script("list")
        self.assertEqual([p["url"] for p in out["published"]], ["https://x.com/a/status/1"])
        self.assertEqual(self.run_script("record", "--dir", self.folder, "--channel", "x", "--url", "soon")[0], 2)
        self.assertEqual(self.run_script("record", "--dir", "/tmp", "--channel", "x", "--url", "https://x.com/1")[0], 2)
        os.makedirs(os.path.join(self.root, "src"))
        self.assertEqual(self.run_script("record", "--dir", os.path.join(self.root, "src"), "--channel", "x",
                                         "--url", "https://x.com/1")[0], 2, "only a draft folder can be recorded")
        self.assertEqual(self.run_script("check", os.path.join(self.root, "nope"))[0], 2)

    def test_x_counts_wide_characters_twice(self):
        self.assertEqual(posts.x_length("abc"), 3)
        self.assertEqual(posts.x_length(chr(0x4E2D) * 3), 6)
        self.assertEqual(posts.x_length("see https://example.com/a/very/long/path"), 4 + 23)
        self.assertEqual(posts.x_length("see https://example.com/foo."), 4 + 23 + 1, "a closing period is text")
        self.assertEqual(posts.x_length("(https://example.com/foo)"), 1 + 23 + 1)


if __name__ == "__main__":
    unittest.main()
