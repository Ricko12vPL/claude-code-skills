"""The desk's MCP server: the state of the desk, read-only, over stdio."""
import json, os, subprocess, sys, tempfile, unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(ROOT, "skills", "exec-desk", "scripts")
SERVER = os.path.join(SCRIPTS, "desk_mcp.py")
sys.path.insert(0, SCRIPTS)


def script(name, *args, cwd):
    done = subprocess.run([sys.executable, os.path.join(SCRIPTS, name)] + list(args), cwd=cwd, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return done.stdout


class Server:
    """One server process; requests go in as lines, answers come back as lines."""

    def __init__(self, cwd, env=None):
        self.proc = subprocess.Popen([sys.executable, SERVER], cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, text=True, env=dict(os.environ, **(env or {})))
        self.next = 0

    def send(self, message):
        self.proc.stdin.write(json.dumps(message) + "\n")
        self.proc.stdin.flush()

    def ask(self, method, params=None):
        self.next += 1
        self.send({"jsonrpc": "2.0", "id": self.next, "method": method, "params": params or {}})
        return json.loads(self.proc.stdout.readline())

    def call(self, tool, **arguments):
        return self.ask("tools/call", {"name": tool, "arguments": arguments})["result"]

    def close(self):
        self.proc.stdin.close()
        self.proc.wait(timeout=10)
        self.proc.stdout.close()
        self.proc.stderr.close()
        return self.proc.returncode


class DeskServer(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        os.makedirs(os.path.join(self.dir, ".exec", "briefs"))
        with open(os.path.join(self.dir, ".exec", "profile.json"), "w") as fh:
            json.dump({"human": {"confirmed": True, "project_type": "saas-product", "stage": "growth"}, "inferred": {}}, fh)
        script("decisions.py", "add", "--title", "Move onboarding emails", "--decision", "Use the new provider", "--owner", "Ana",
               "--reversible", "yes", "--expected", "bounce rate under 2 percent", "--confidence", "0.7",
               "--date", "2026-10-01", "--review", "2026-11-01", "--position", "cfo:for:0.6", "--board", "pass", cwd=self.dir)
        script("decisions.py", "add", "--title", "Raise the price", "--decision", "29 USD for new customers", "--owner", "Ana",
               "--reversible", "yes", "--expected", "MRR up", "--confidence", "0.6", "--date", "2026-12-01",
               "--review", "2027-03-01", cwd=self.dir)
        script("inbox.py", "add", "--kind", "approval", "--title", "Deploy v2", "--body", "CI is green", cwd=self.dir)
        script("inbox.py", "add", "--kind", "note", "--title", "Old note", cwd=self.dir)
        script("inbox.py", "resolve", "--id", "I-0002", "--status", "done", cwd=self.dir)
        script("memory.py", "add", "--key", "price.list", "--value", "19 USD", "--source", "src/pricing.ts", "--date", "2026-12-01", cwd=self.dir)
        script("memory.py", "add", "--key", "price.list", "--value", "29 USD", "--source", "pricing page", "--date", "2026-12-06", cwd=self.dir)
        script("memory.py", "add", "--key", "customers.paying", "--value", "140", "--source", "README.md", "--date", "2026-09-01", cwd=self.dir)
        with open(os.path.join(self.dir, ".exec", "briefs", "2026-12-06-morning-brief.md"), "w") as fh:
            fh.write("# Morning brief\nOne approval waits.\n")
        with open(os.path.join(self.dir, ".exec", "briefs", "2026-12-07-review-due.md"), "w") as fh:
            fh.write("# Review due\nD-0001 is due.\n")
        with open(os.path.join(self.dir, "secret.txt"), "w") as fh:
            fh.write("not the desk's\n")
        self.server = Server(self.dir, {"CLAUDE_PROJECT_DIR": self.dir, "EXEC_DESK_TODAY": "2026-12-07"})
        self.addCleanup(self.server.close)
        self.addCleanup(__import__("shutil").rmtree, self.dir, True)
        self.started = self.server.ask("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                                      "clientInfo": {"name": "test", "version": "0"}})
        self.server.send({"jsonrpc": "2.0", "method": "notifications/initialized"})

    def data(self, result):
        self.assertFalse(result.get("isError"), result)
        return json.loads(result["content"][0]["text"])

    def test_it_introduces_itself_and_lists_read_only_tools(self):
        info = self.started["result"]
        self.assertEqual(info["protocolVersion"], "2025-06-18")
        self.assertEqual(info["serverInfo"]["name"], "exec-desk")
        self.assertIn("tools", info["capabilities"])
        tools = self.server.ask("tools/list")["result"]["tools"]
        names = {t["name"] for t in tools}
        self.assertEqual(names, {"desk_status", "inbox_list", "decisions_list", "decision_get", "briefs_list", "brief_read", "memory_list"})
        for tool in tools:
            self.assertTrue(tool["annotations"]["readOnlyHint"], tool["name"])
            self.assertEqual(tool["inputSchema"]["type"], "object", tool["name"])

    def test_status_sums_up_the_desk(self):
        status = self.data(self.server.call("desk_status"))
        self.assertEqual(status["profile"], {"project_type": "saas-product", "stage": "growth", "confirmed": True})
        self.assertEqual(status["decisions"], {"open": 2, "closed": 0, "due_for_review": ["D-0001"], "log_ok": True})
        self.assertEqual(status["inbox"], {"open": 1, "by_kind": {"approval": 1}})
        self.assertEqual(status["latest_briefs"], ["2026-12-07-review-due.md", "2026-12-06-morning-brief.md"])
        self.assertEqual(status["memory"], {"keys": 2, "conflicts": ["price.list"], "due_for_review": ["customers.paying"]})

    def test_memory_shows_conflicts_and_what_is_due(self):
        rows = self.data(self.server.call("memory_list"))
        self.assertEqual([(r["key"], r["status"]) for r in rows], [("customers.paying", "ok"), ("price.list", "conflict")])
        self.assertEqual([r["key"] for r in self.data(self.server.call("memory_list", filter="conflicts"))], ["price.list"])
        self.assertEqual([r["key"] for r in self.data(self.server.call("memory_list", filter="due"))], ["customers.paying"])
        self.assertEqual([r["key"] for r in self.data(self.server.call("memory_list", key_prefix="price."))], ["price.list"])

    def test_inbox_and_decisions_read_as_the_scripts_keep_them(self):
        self.assertEqual([i["id"] for i in self.data(self.server.call("inbox_list"))], ["I-0001"])
        self.assertEqual([i["id"] for i in self.data(self.server.call("inbox_list", status="all"))], ["I-0001", "I-0002"])
        self.assertEqual([d["id"] for d in self.data(self.server.call("decisions_list"))], ["D-0001", "D-0002"])
        self.assertEqual([d["id"] for d in self.data(self.server.call("decisions_list", status="due"))], ["D-0001"])
        one = self.data(self.server.call("decision_get", id="D-0001"))
        self.assertEqual((one["board"], one["positions"][0]["role"]), ("pass", "cfo"))
        self.assertTrue(self.server.call("decision_get", id="D-0099")["isError"])

    def test_briefs_are_read_from_the_briefs_folder_only(self):
        self.assertEqual([b["name"] for b in self.data(self.server.call("briefs_list"))],
                         ["2026-12-07-review-due.md", "2026-12-06-morning-brief.md"])
        self.assertIn("D-0001 is due", self.data(self.server.call("brief_read", name="2026-12-07-review-due.md"))["text"])
        self.assertIn("D-0001 is due", self.data(self.server.call("brief_read"))["text"], "the newest brief by default")
        for name in ("../../secret.txt", "../decisions.jsonl", "/etc/passwd", "..", ""):
            self.assertTrue(self.server.call("brief_read", name=name)["isError"], name)

    def test_a_linked_brief_is_neither_listed_nor_read(self):
        os.symlink(os.path.join(self.dir, "secret.txt"), os.path.join(self.dir, ".exec", "briefs", "2099-01-01-morning-brief.md"))
        os.symlink("../../secret.txt", os.path.join(self.dir, ".exec", "briefs", "2099-01-02-review-due.md"))
        names = [b["name"] for b in self.data(self.server.call("briefs_list"))]
        self.assertEqual(names, ["2026-12-07-review-due.md", "2026-12-06-morning-brief.md"])
        self.assertNotIn("not the desk", self.server.call("brief_read")["content"][0]["text"])
        for name in ("2099-01-01-morning-brief.md", "2099-01-02-review-due.md"):
            result = self.server.call("brief_read", name=name)
            self.assertTrue(result["isError"], name)
            self.assertNotIn("not the desk", result["content"][0]["text"])

    def test_a_linked_briefs_folder_or_desk_file_is_refused(self):
        outside = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, outside, True)
        with open(os.path.join(outside, "2099-01-01-notes.md"), "w") as fh:
            fh.write("TOP SECRET\n")
        briefs = os.path.join(self.dir, ".exec", "briefs")
        __import__("shutil").rmtree(briefs)
        os.symlink(outside, briefs)
        self.assertEqual(self.data(self.server.call("briefs_list")), [])
        self.assertTrue(self.server.call("brief_read", name="2099-01-01-notes.md")["isError"])
        with open(os.path.join(outside, "inbox.jsonl"), "w") as fh:
            fh.write('{"type": "item", "id": "I-0001", "date": "2026-12-01", "kind": "note", "title": "TOP SECRET", "status": "open"}\n')
        inbox = os.path.join(self.dir, ".exec", "inbox.jsonl")
        os.remove(inbox)
        os.symlink(os.path.join(outside, "inbox.jsonl"), inbox)
        result = self.server.call("inbox_list")
        self.assertTrue(result["isError"])
        self.assertNotIn("TOP SECRET", result["content"][0]["text"])

    def test_a_linked_desk_folder_is_refused(self):
        outside = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, outside, True)
        os.rename(os.path.join(self.dir, ".exec"), os.path.join(outside, ".exec"))
        os.symlink(os.path.join(outside, ".exec"), os.path.join(self.dir, ".exec"))
        result = self.server.call("desk_status")
        self.assertTrue(result["isError"])
        self.assertIn("link", result["content"][0]["text"])

    def test_a_desk_file_that_is_not_a_regular_file_is_refused_without_hanging(self):
        inbox = os.path.join(self.dir, ".exec", "inbox.jsonl")
        os.remove(inbox)
        os.mkfifo(inbox)
        self.server.proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 99, "method": "tools/call",
                                                 "params": {"name": "inbox_list", "arguments": {}}}) + "\n")
        self.server.proc.stdin.flush()
        import select
        ready, _, _ = select.select([self.server.proc.stdout], [], [], 5)
        self.assertTrue(ready, "the server hung on a FIFO in .exec/")
        result = json.loads(self.server.proc.stdout.readline())["result"]
        self.assertTrue(result["isError"])
        self.assertIn("regular file", result["content"][0]["text"])

    def test_a_desk_file_is_read_once_through_the_descriptor_that_was_checked(self):
        # the loaders get the checked descriptor, not the name, so swapping the file for a link afterwards reads nothing new
        import desk_mcp
        with desk_mcp.own(os.path.join(self.dir, ".exec"), "inbox.jsonl") as fh:
            os.rename(os.path.join(self.dir, ".exec", "inbox.jsonl"), os.path.join(self.dir, "moved.jsonl"))
            os.symlink(os.path.join(self.dir, "secret.txt"), os.path.join(self.dir, ".exec", "inbox.jsonl"))
            self.assertIn("Deploy v2", fh.read())

    def test_briefs_are_listed_and_read_on_this_platform(self):
        # runs natively in the Windows CI job, where folders cannot be opened as descriptors and the path mode is used
        with open(os.path.join(self.dir, ".exec", "briefs", "2099-12-31-morning-brief.md"), "w") as fh:
            fh.write("Latest.")
        listed = self.data(self.server.call("briefs_list"))
        self.assertEqual(listed[0]["name"], "2099-12-31-morning-brief.md")
        self.assertEqual(self.data(self.server.call("brief_read"))["text"], "Latest.")

    def test_briefs_are_listed_and_read_by_path_where_folders_cannot_be_opened(self):
        import desk_mcp
        with open(os.path.join(self.dir, ".exec", "briefs", "2026-12-08-morning-brief.md"), "w") as fh:
            fh.write("Morning.")
        os.symlink(os.path.join(self.dir, "secret.txt"), os.path.join(self.dir, ".exec", "briefs", "2099-01-01-morning-brief.md"))
        saved = desk_mcp.DIR_FD
        desk_mcp.DIR_FD = False   # as on Windows
        try:
            desk = os.path.join(self.dir, ".exec")
            listed = desk_mcp.briefs(desk)
            self.assertEqual(listed[0], "2026-12-08-morning-brief.md")
            self.assertNotIn("2099-01-01-morning-brief.md", listed)
            self.assertEqual(desk_mcp.brief_read(desk, {})["text"], "Morning.")
            with self.assertRaises(desk_mcp.Refused):
                desk_mcp.brief_read(desk, {"name": "2099-01-01-morning-brief.md"})
            # the brief swapped for a link between the check and the open: the file opened is not the one checked
            real_open = os.open
            brief = os.path.join(desk, "briefs", "2026-12-08-morning-brief.md")

            def swap_then_open(path, *a, **k):
                if path == brief:
                    os.remove(brief)
                    os.symlink(os.path.join(self.dir, "secret.txt"), brief)
                return real_open(path, *a, **k) if path != brief else real_open(os.path.realpath(path), *a, **k)
            desk_mcp.os.open = swap_then_open
            try:
                with self.assertRaises(desk_mcp.Refused):
                    desk_mcp.brief_read(desk, {"name": "2026-12-08-morning-brief.md"})
            finally:
                desk_mcp.os.open = real_open
        finally:
            desk_mcp.DIR_FD = saved

    def test_a_desk_name_that_is_not_a_folder_stops_the_search(self):
        parent = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, parent, True)
        os.makedirs(os.path.join(parent, ".exec"))
        project = os.path.join(parent, "project")
        os.makedirs(project)
        open(os.path.join(project, ".exec"), "w").close()
        server = Server(project)
        try:
            result = server.call("desk_status")
        finally:
            server.close()
        self.assertTrue(result["isError"])
        self.assertIn("not a folder", result["content"][0]["text"])

    def test_a_broken_memory_line_does_not_take_the_status_down(self):
        with open(os.path.join(self.dir, ".exec", "memory.jsonl"), "a") as fh:
            fh.write('{"type": "fact", "key": "k"}\n{"type": "settle", "key": "price.list"}\n{"type": "fact", "key": "x", "id": "M-9", "value": ["a"], "review": "2027-01-01"}\n')
        status = self.data(self.server.call("desk_status"))
        self.assertEqual(status["memory"]["conflicts"], ["price.list"])

    def test_nothing_on_disk_changes(self):
        before = {n: os.path.getmtime(os.path.join(self.dir, ".exec", n)) for n in os.listdir(os.path.join(self.dir, ".exec"))}
        for tool in ("desk_status", "inbox_list", "decisions_list", "briefs_list", "brief_read", "memory_list"):
            self.server.call(tool)
        after = {n: os.path.getmtime(os.path.join(self.dir, ".exec", n)) for n in os.listdir(os.path.join(self.dir, ".exec"))}
        self.assertEqual(before, after)

    def test_bad_requests_get_errors_not_a_crash(self):
        self.assertEqual(self.server.ask("no/such/method")["error"]["code"], -32601)
        self.assertTrue(self.server.call("no_such_tool")["isError"])
        self.assertTrue(self.server.call("inbox_list", status="everything")["isError"])
        self.server.proc.stdin.write("this is not json\n")
        self.server.proc.stdin.flush()
        self.assertEqual(json.loads(self.server.proc.stdout.readline())["error"]["code"], -32700)
        self.assertEqual(self.server.ask("ping")["result"], {})
        self.server.proc.stdin.write("[1]\n")
        self.server.proc.stdin.flush()
        self.assertEqual(json.loads(self.server.proc.stdout.readline())["error"]["code"], -32600)
        self.server.send({"jsonrpc": "2.0", "id": 99, "method": "tools/call", "params": [1]})
        self.assertEqual(json.loads(self.server.proc.stdout.readline())["error"]["code"], -32602)
        self.assertEqual(self.server.close(), 0)


class Unattended(unittest.TestCase):
    def test_a_routine_may_read_the_desk_through_every_tool(self):
        sys.path.insert(0, os.path.join(ROOT, "hooks"))
        import guard
        import desk_mcp
        for name in desk_mcp.TOOLS:
            self.assertTrue(guard.connector_reads("mcp__plugin_exec-desk_exec-desk__" + name), name)
        for name in ("set_status", "update_status", "toggle_status", "close_status", "archive_status", "clear_status",
                     "acknowledge_status", "transition_status", "revoke_status", "override_status", "bump_status"):
            self.assertFalse(guard.connector_reads("mcp__x__" + name), name)
        self.assertFalse(guard.connector_reads("mcp__exec-desk__desk_status"), "only the plugin's server name is recognised")
        self.assertFalse(guard.connector_reads("mcp__plugin_exec-desk_exec-desk__memory_settle"), "only the server's own tools")
        self.assertEqual(set(guard.DESK_MCP_TOOLS), set(desk_mcp.TOOLS))


class NoDesk(unittest.TestCase):
    def test_a_project_without_a_desk_says_so(self):
        with tempfile.TemporaryDirectory() as d:
            server = Server(d, {"CLAUDE_PROJECT_DIR": d})
            try:
                server.ask("initialize", {"protocolVersion": "2025-06-18"})
                result = server.call("desk_status")
                self.assertTrue(result["isError"])
                self.assertIn("/exec-desk:init", result["content"][0]["text"])
            finally:
                server.close()


class Registered(unittest.TestCase):
    def test_the_plugin_starts_the_server(self):
        with open(os.path.join(ROOT, ".mcp.json")) as fh:
            config = json.load(fh)["mcpServers"]["exec-desk"]
        self.assertEqual(config["command"], "python3")
        self.assertEqual(config["args"], ["${CLAUDE_PLUGIN_ROOT}/skills/exec-desk/scripts/desk_mcp.py"])


if __name__ == "__main__":
    unittest.main()
