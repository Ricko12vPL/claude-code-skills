#!/usr/bin/env python3
"""PreToolUse hook: hold irreversible actions that no logged decision covers.

Active only in projects that have a .exec/ directory. Reads the hook payload on standard input and
prints a hook decision, or nothing when the call may go ahead. Standard library only.

For everyone in the project:
1. A tool call classified as irreversible (deploy, push to main, publish, migrate, delete) must be
   covered by an open decision in .exec/decisions.jsonl. If it is not, the guard asks, notes or
   blocks, as .exec/config.json says ("guard": "ask" | "note" | "block" | "off").
2. Recording a decision that authorises such actions, or touching the guard's configuration or the
   decision log directly, always asks the operator. Nobody authorises themselves quietly.

For the desk's own agents:
3. They never run an irreversible action, covered or not.
4. The advisers' file tools write only under .exec/ and their memory directory, never to the guard's
   configuration, the log, the inbox or the run markers.
5. Their shell is an allowlist: the desk's own scripts and read-only commands, no redirection.
6. The staff agent prepares reversible work: it writes only inside a git worktree under .exec/work/,
   on a branch named exec/... or claude/..., may commit and push that branch and open a draft pull
   request, and never touches files that run automatically (.github, .claude, .exec, .git, .husky).
7. The advisers (CEO, COO, CFO, CTO, the board) keep, of the session's tools, only those that read and the limited
   shell; a connector tool only when its name reads as a read and it is handed no SQL (given_sql), or when the
   operator lists it under agent_tools.

For a routine run, which nobody attends:
7. An irreversible action is refused even when a decision covers it, and so is recording or closing
   a decision or resolving an inbox item. The run files a request in the inbox instead.
8. It is kept from sending: connector tools that do not look like reads are refused, and so are gh comments,
   reviews, issues and pull requests that are not drafts.
9. It never acts in a browser or on the screen (navigate, click, type, run script): refused outright, even with the
   guard off, unattended set to ask, or the tool listed under unattended_tools. The desk's agents are refused the
   same tools in any session; publishing is the operator's /exec-desk:publish.

This is a seat belt, not a sandbox. It recognises commands by pattern; see SECURITY.md.
"""
import datetime, fnmatch, io, json, math, os, re, shlex, signal, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PLUGIN_ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PLUGIN_ROOT, "skills", "exec-desk", "scripts"))
import decisions, routines, trace  # noqa: E402

shadow_marker = routines.shadow_marker

GIT = r"\bgit(?:\s+(?:-[cC]\s+(?!-)\S+|-\S+))*\s+"   # a value never starts with "-", so no option reads two ways
REST = r"[^\n;|&]*"
RULES = [
    ("force-push", re.compile(GIT + r"push\b" + REST + r"\s(--force(?:-with-lease)?|-f)\b")),
    ("push-main", re.compile(GIT + r"push\b" + REST + r"(?<![\w./-])(?:[\w./-]*:)?(?:refs/heads/)?(main|master)(?![\w./-])")),
    ("push-main", re.compile(r"\bgh\s+pr\s+merge\b")),
    ("deploy-prod", re.compile(r"\bvercel\b" + REST + r"\s--prod\b|\bvercel\s+promote\b")),
    ("deploy-prod", re.compile(r"\brailway\s+up\b|\bfly\s+deploy\b|\bwrangler\s+deploy\b|\bnetlify\s+deploy\b" + REST + r"--prod\b")),
    ("publish-package", re.compile(r"\bnpm\s+publish\b|\btwine\s+upload\b|\bcargo\s+publish\b|\bgh\s+release\s+create\b")),
    ("infra-apply", re.compile(r"\bterraform\s+(apply|destroy)\b|\bpulumi\s+(up|destroy)\b|\bkubectl\s+(apply|delete)\b")),
    ("db-migrate", re.compile(r"\bsupabase\s+db\s+push\b|\bprisma\s+migrate\s+deploy\b|\balembic\s+upgrade\b")),
    ("delete-data", re.compile(r"\brm\s+(?:" + REST + r"\s)?(?:-[a-zA-Z]*[rR][a-zA-Z]*|--recursive)(?![\w-])")),
    ("delete-data", re.compile(r"\bfind\b" + REST + r"\s-delete\b")),
    ("delete-data", re.compile(GIT + r"clean\b" + REST + r"\s-[a-zA-Z]*f|" + GIT + r"reset\b" + REST + r"\s--hard\b")),
    ("delete-data", re.compile(r"\bdrop\s+(table|database|schema)\b|\btruncate\s+table\b|\bdelete\s+from\b", re.I)),
]
SCAN_LIMIT = 100000
MODES = ("ask", "note", "block", "off")
WRITERS = ("Write", "Edit", "MultiEdit", "NotebookEdit")
AGENT = re.compile(r"exec-desk:(desk|ceo|coo|cfo|cto|board|staff|reviewer|publisher)")   # plugin agents report the plugin-scoped name
AUTHORISES = re.compile(r"\bdecisions\.py\b.*\sadd\s.*--covers\b", re.S)
CONTROL_FILE = re.compile(r"\bdecisions\.jsonl\b|\.exec\b.*\bconfig\.json\b|\bconfig\.json\b.*\.exec\b", re.S)
CONTROL_NAME = re.compile(r"\bdecisions\.jsonl\b|\bconfig\.json\b")
INBOX_FILE = re.compile(r"\binbox\.jsonl\b")   # written only through inbox.py: a line appended by hand could forge the operator's answer
MEMORY_FILE = re.compile(r"\bmemory\.jsonl\b")   # written only through memory.py, for the same reason: settling is the operator's
# A tool that can drive a browser and so click Post: any server whose name names a browser, desktop control included.
BROWSER = re.compile(r"(?i)^mcp__(?:[^_]|_(?!_))*?(?:chrome|browser|playwright|puppeteer|devtools|computer[-_]?use|stagehand"
                     r"|browserbase|selenium|webdriver)(?:[^_]|_(?!_))*__|^mcp__remote-devices__(?:computer_|claude_browser__)")
# Of those, the tools that only look: reading a page, its text, the tabs, a snapshot or a screenshot.
BROWSER_READ = re.compile(r"(?i)__(?:(?:browser|computer|puppeteer|playwright|take|app)_)?(?:read_page|get_page_text|page_text|tabs_context(?:_mcp)?|list_tabs|tabs_list|snapshot"
                          r"|screenshot|read_console_messages|read_network_requests|list_connected_browsers|get_device_info"
                          r"|list_apps|list_granted_applications|cursor_position|find)$")


def browser_acts(tool):
    """Does this tool act on a page or a screen (navigate, click, type, run script), rather than only look?"""
    return bool(BROWSER.search(str(tool))) and not BROWSER_READ.search(str(tool))
POSTS_FILE = re.compile(r"\bposts\.jsonl\b")   # written only through posts.py: it is the operator's record of what was published
RUN_MARKERS = re.compile(r"\.exec/\.runs\b|(?<![\w.])\.runs/|exec-desk-run-")
MOVERS = {"mv", "rm", "rmdir", "unlink", "ln", "cp", "rsync", "rename", "chmod", "chown", "tar", "shred", "truncate", "dd", "install"}
RECORDS = re.compile(r"\bdecisions\.py\b[^\n;|&]*\s(add|close)\b")      # the decision log is the operator's record
RESOLVES = re.compile(r"\binbox\.py\b[^\n;|&]*\sresolve\b|\bmemory\.py\b[^\n;|&]*\ssettle\b")   # and so is the answer to an
                                                                     # inbox item or to a conflict in the desk's memory
PUBLISHES = re.compile(r"\bposts\.py\b[^\n;|&]*\srecord\b")   # only the operator says a post went out
PATH_OPTIONS = ("--out", "--trace", "--log", "--file", "--inbox")   # options of the desk's scripts that name a file to write
OWN_FILE = {"decisions.py": ("--log", "decisions.jsonl"), "inbox.py": ("--inbox", "inbox.jsonl"),
            "routines.py": ("--file", "routines.json"), "trace.py": ("--trace", "trace.jsonl"),
            "memory.py": ("--file", "memory.jsonl")}   # each script and the file it keeps
DESK_SCRIPTS = ("skills/exec-desk/scripts/finance.py", "skills/exec-desk/scripts/decisions.py",
                "skills/exec-desk/scripts/memo.py", "skills/exec-desk/scripts/trace.py",
                "skills/exec-desk/scripts/profile_project.py", "skills/exec-desk/scripts/routines.py",
                "skills/exec-desk/scripts/inbox.py", "skills/exec-desk/scripts/models.py", "skills/exec-desk/scripts/memory.py",
                "skills/exec-desk/scripts/repeats.py", "skills/exec-desk/scripts/skill_draft.py", "skills/exec-desk/scripts/history.py",
                "skills/exec-desk/scripts/posts.py", "scripts/install_launcher.py")


# The reviewer and the publisher change none of the desk's state: of the desk's scripts they run only what reads.
READ_SUBCOMMANDS = {"list", "check", "show", "validate", "stats", "count", "verify", "score", "review-due", "get",
                    "scan", "runway", "unit", "dupont", "breakeven"}
# Only where python runs the script: `cat src/models.py` or `git log -- trace.py` in the project under review is a read.
DESK_SCRIPT_CALL = re.compile(r"(?:^|[;&|(`\s])(?:\S*/)?(?:python3?(?:\.\d+)?|uv\s+run)(?:\s+-\S+)*\s+['\"]?[^\s;&|'\"]*?\b(%s)\.py\b['\"]?(?:\s+(\S+))?" % "|".join(
    sorted({os.path.basename(p)[:-3] for p in DESK_SCRIPTS} | {"desk_mcp"})))


def writes_desk_state(command):
    """The first desk-script call in `command` whose subcommand is not one that only reads."""
    for match in DESK_SCRIPT_CALL.finditer(command or ""):
        sub = re.sub(r"[\\'\"]", "", match.group(2) or "")
        if match.group(1) in ("profile_project", "history", "install_launcher", "desk_mcp") or sub not in READ_SUBCOMMANDS:
            return "%s.py %s" % (match.group(1), sub)
    return None

EMBEDDED = os.path.join(".claude", "skills", "exec-desk")   # where /exec-desk:embed puts the desk inside a repository
BRANCH = re.compile(r"(exec|claude)/[A-Za-z0-9][A-Za-z0-9._/-]*")
PROTECTED = (".github", ".claude", ".exec", ".git", ".husky")   # inside a worktree: files that run by themselves
STAFF_GIT = ("add", "commit", "push", "fetch")
GH_READ = ("view", "list", "checks", "diff", "status")
MARKER_HOURS = 12
# What an unattended run may not send: anything a person would be notified of, and a pull request that is not a draft.
OUTWARD = re.compile(r"\bgh\s+pr\s+(ready|comment|review)\b|\bgh\s+issue\s+(create|comment)\b"
                     r"|\bgh\s+pr\s+create\b(?![^\n;|&]*\s(?:--draft|-d)\b)")
# A connector tool counts as a read when its name says so and nothing in it says otherwise. A heuristic, erring towards refusal.
READ_WORDS = {"get", "list", "search", "read", "fetch", "find", "query", "describe", "view", "show", "whoami", "count",
              "retrieve", "download", "lookup", "aggregate", "analytics"}
JOINS = ("and", "then", "or")
WRITE_WORDS = {"create", "send", "post", "reply", "forward", "update", "delete", "trash", "untrash", "write", "publish", "deploy",
               "redeploy", "merge", "invite", "comment", "schedule", "upload", "apply", "execute", "run", "set", "add", "remove",
               "pause", "unpause", "restore", "cancel", "approve", "accept", "pay", "buy", "label", "unlabel", "mark", "unmark",
               "move", "copy", "share", "edit", "rename", "reset", "rotate", "stop", "start", "restart", "resolve", "respond",
               "submit", "install", "uninstall", "enable", "disable", "fork", "promote", "rollback", "purge", "import", "link",
               "unlink", "sign", "generate", "spawn", "convert", "duplicate", "complete", "claim", "react", "drop", "put",
               "patch", "stage", "kill", "extend", "record", "fire", "request", "transfer", "replace", "assign", "authorize",
               "change", "manage", "save", "sync", "archive", "void", "close", "lock", "unlock", "invoke", "notify",
               "commit", "insert", "upsert", "refund", "charge", "finalize", "grant", "revoke", "dismiss", "exec", "call"}
# Words that name a thing as often as an action (get_commit, retrieve_charge, get_call_transcript): they mark a write
# only before the first read word of a name. The other write words mark a write wherever they stand.
NOUN_VERBS = {"commit", "charge", "call", "record", "run", "link", "request", "lock", "archive", "close", "label", "comment",
              "schedule", "stage", "transfer", "set", "import", "mark", "share", "copy", "start", "stop", "fire", "claim"}
# A statement can write through a plain SELECT (SELECT ... INTO, a function with side effects), so a connector given
# SQL where given_sql looks for it does not count as a read; the operator allows such a tool by name under agent_tools
# or unattended_tools. Every string is checked for a tool whose name, server included, contains one of these (mysql,
# run_query, getStatementRows); for any other tool, every string at or below a key that contains sql or statement.
STATEMENT_NAME = re.compile(r"(?i)sql|quer(?:y|ies)|statement")
SQL_KEY = re.compile(r"(?i)sql|statement")
# A string counts as SQL when, past leading space, semicolons, parentheses and comments, its first word starts a
# statement in some dialect. The list is broad on purpose: a plain-text query that happens to start with "update" or
# "show" is refused too, which errs towards asking; the operator allows such a tool under agent_tools.
SQL_LEAD = re.compile(r"(?s)^(?:\s|﻿|;|\(|\{|--[^\n\r]*(?:[\n\r]|$)|#[^\n\r]*(?:[\n\r]|$))*")
SQL_FIRST = {"select", "with", "insert", "update", "delete", "replace", "merge", "upsert", "drop", "alter", "create", "truncate",
             "rename", "grant", "revoke", "copy", "load", "call", "exec", "execute", "do", "prepare", "deallocate", "explain",
             "show", "describe", "desc", "values", "table", "set", "reset", "vacuum", "analyze", "optimize", "reindex", "refresh",
             "cluster", "lock", "unlock", "notify", "listen", "comment", "kill", "flush", "shutdown", "begin", "start", "commit",
             "rollback", "savepoint", "release", "pragma", "attach", "detach", "put", "remove", "undrop", "system", "export",
             "import", "use", "checkpoint", "discard", "handler", "install", "uninstall", "purge", "backup", "restore",
             "unload", "declare", "end", "abort", "reassign", "security", "xa", "binlog", "change", "stop", "deny", "dbcc",
             "msck", "bulk", "disable", "enable", "repair", "restart", "reconfigure", "add", "exchange", "flashback",
             "writetext", "updatetext", "if", "while", "waitfor", "go", "open", "fetch", "close", "move", "raiserror",
             "throw", "goto", "print", "return"}
# T-SQL words that start a harmless statement (a cursor step, a batch break, a message) and an ordinary sentence alike
# ("Open action items", "Go-to-market review"). T-SQL needs no semicolon between statements, so such a string counts as
# SQL when a word that starts a statement doing something else follows anywhere ("PRINT 'x' DELETE FROM t").
SQL_WEAK = {"open", "close", "fetch", "move", "go", "print", "return"}
SQL_ACTS = SQL_FIRST - SQL_WEAK - {"with", "table", "values", "show", "describe", "desc", "explain"}
# A GO line ends a batch, and the next batch may call a procedure by its bare name ("GO\npurge_old_rows 30").
SQL_BATCH = re.compile(r"(?im)^[ \t]*go(?:[ \t]+\d+)?[ \t]*(?:--[^\r\n]*)?\r?\n\s*\S")
# A statement word alone is a value as often as a statement ({"status": "stop"}); these few act on their own.
SQL_ALONE = {"vacuum", "analyze", "checkpoint", "shutdown", "flush", "discard", "reset", "commit", "rollback", "abort",
             "restart", "reconfigure"}


def looks_like_sql(text):
    """Does this string read as SQL? It does when its first word starts a statement, and also, failing closed, when it
    has a block comment anywhere (Postgres nests them, MySQL runs /*! ... */), starts with an ODBC escape ({CALL ...}),
    or holds a second statement after a semicolon, whatever the first one is ("END; DELETE FROM t")."""
    if "/*" in text or text.lstrip().startswith("{") or re.search(r";\s*\S", text):
        return True
    body = text[SQL_LEAD.match(text).end():]
    first = re.match(r"([A-Za-z_]+)(\s*\S)?", body)
    if not first or first.group(1).lower() not in SQL_FIRST:
        return False
    if first.group(1).lower() in SQL_WEAK:
        return any(w.lower() in SQL_ACTS for w in re.findall(r"[A-Za-z_]+", body[first.end(1):])) or bool(SQL_BATCH.search(body))
    return bool(first.group(2)) or first.group(1).lower() in SQL_ALONE
# What an adviser may use besides connector reads: tools that read, and the shell, which the guard limits to reads.
ADVISER_TOOLS = {"Read", "Grep", "Glob", "LS", "LSP", "Bash", "ToolSearch", "TodoWrite", "ListMcpResourcesTool",
                 "ReadMcpResourceTool", "NotebookRead", "TaskOutput", "BashOutput"}
READ_ONLY = {"ls", "cat", "head", "tail", "wc", "grep", "egrep", "rg", "find", "date", "pwd", "echo", "sort", "uniq",
             "cut", "tr", "jq", "du", "stat", "file", "tree", "cd", "test", "true", "basename", "dirname", "realpath",
             "which", "nl", "column", "diff", "cmp", "comm"}
GIT_READ = {"log", "status", "diff", "show", "shortlog", "rev-parse", "rev-list", "ls-files", "blame", "describe",
            "cat-file", "grep"}
GIT_LIST = {"branch": {"--show-current", "-a", "-r", "-v", "-vv", "--list"}, "tag": {"-l", "--list"}, "remote": {"-v"}}
OPERATORS = {"&&", "||", ";", "|"}
# Options that make a read-only command write a file or run a program.
BAD_OPTIONS = {"sort": ("-o", "--output", "--compress-program"), "tree": ("-o",), "rg": ("--pre",), "file": ("-C", "--compile"),
               "git": ("--output", "--open-files-in-pager", "-O", "--ext-diff", "--exec", "--upload-pack", "--receive-pack")}


def bad_option(name, arg):
    """Is this argument one of BAD_OPTIONS for this program, however it is written? `-o x`, `-ox`, `-fo x` (short
    options bundled), `--output=x` and `--outp=x` (a long option shortened the way getopt accepts) all count."""
    for option in BAD_OPTIONS.get(name, ()):
        if option.startswith("--"):
            given = arg.split("=", 1)[0]
            if arg.startswith(option) or (len(given) > 2 and given.startswith("--") and option.startswith(given)):
                return True
        elif arg.startswith(option) or (arg[:1] == "-" and arg[1:2] != "-" and option[1] in arg[1:]):
            return True
    return False


def role_of(agent_type):
    match = AGENT.fullmatch(str(agent_type or ""))
    return match.group(1) if match else None


def classify(tool_name, tool_input, extra_rules=(), cwd=None, project_dir=None):
    """Which irreversible kinds does this tool call fall under? [] for everything else."""
    kinds = []
    if tool_name == "Bash" and isinstance(tool_input, dict) and isinstance(tool_input.get("command"), str):
        command = tool_input["command"]   # a continued line is joined where the shell joins it: not inside a comment
        if len(command) > SCAN_LIMIT:
            kinds.append("other")   # too long to scan: treat as irreversible rather than wave it through
        else:
            seen = texts(command, cwd, project_dir)   # the words as the shell sees them; a desk script's arguments are not commands
            for kind, pattern in RULES:
                if kind not in kinds and any(pattern.search(text) for text in seen):
                    kinds.append(kind)
    for rule in extra_rules or ():
        if not isinstance(rule, dict) or rule.get("kind") not in decisions.KINDS or not isinstance(rule.get("tool"), str):
            continue
        pattern = rule.get("pattern")
        if pattern is not None and not isinstance(pattern, str):
            continue
        try:
            if not re.search(rule["tool"], str(tool_name)):
                continue
            text = json.dumps(tool_input, ensure_ascii=False, default=str) if pattern else ""
            if pattern and len(text) <= SCAN_LIMIT and not re.search(pattern, text):
                continue   # an input too long to scan counts as a match: unknown is not the same as harmless
        except re.error:
            continue
        if rule["kind"] not in kinds:
            kinds.append(rule["kind"])
    return kinds


def covering(rows, kind, today):
    """An open, unexpired decision that names this kind. today is 'YYYY-MM-DD'."""
    for row in rows:
        covers, until = row.get("covers"), row.get("valid_until")
        if row.get("status") != "open" or not isinstance(covers, list) or kind not in covers:
            continue
        if until is None or (isinstance(until, str) and until >= today):
            return row
    return None


def verdict(tool_name, tool_input, rows, today, extra_rules=(), cwd=None, project_dir=None):
    kinds = classify(tool_name, tool_input, extra_rules, cwd, project_dir)
    covered, uncovered = [], []
    for kind in kinds:
        row = covering(rows, kind, today)
        if row:
            covered.append({"kind": kind, "id": row.get("id")})
        else:
            uncovered.append(kind)
    return {"action": "hold" if uncovered else "pass", "kinds": kinds, "uncovered": uncovered, "covered": covered}


def load_config(project_dir):
    """(configuration, readable). A missing file is an empty configuration; a damaged one is not readable."""
    path = os.path.join(project_dir, ".exec", "config.json")
    if not os.path.lexists(path):
        return {}, True
    try:
        config = json.loads(routines.read_small(path))
        return (config, True) if isinstance(config, dict) else ({}, False)
    except (OSError, ValueError):
        return {}, False


def read_config(project_dir):
    return load_config(project_dir)[0]


def _tokens(command):
    lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    lexer.commenters = ""   # shlex ends a line at any #, the shell only at one that starts a word: never drop what may run
    return list(lexer)


def script_paths(project_dir=None):
    """Real paths of the desk's scripts: this plugin's, and the copy embedded in the project if there is one."""
    roots = [PLUGIN_ROOT] + ([os.path.join(project_dir, EMBEDDED)] if project_dir else [])
    paths = {os.path.realpath(os.path.join(root, rel)): os.path.basename(rel) for root in roots for rel in DESK_SCRIPTS}
    return {path: name for path, name in paths.items() if os.path.isfile(path)}   # a path that could exist is not a script


def _expand(pattern, base, limit=200):
    """Paths a shell could expand this pattern to, hidden names included; [] when it has no wildcard."""
    if not any(c in pattern for c in "*?["):
        return []
    start = os.sep if pattern.startswith("/") else base
    found = [start]
    for part in [p for p in os.path.expanduser(pattern).split("/") if p]:
        grown = []
        for directory in found:
            if any(c in part for c in "*?["):
                try:
                    names = os.listdir(directory)
                except OSError:
                    names = []
                grown += [os.path.join(directory, n) for n in names if fnmatch.fnmatchcase(n, part)]
            else:
                grown.append(os.path.join(directory, part))
        found = grown[:limit]
    return [os.path.realpath(p) for p in found]


def shell_form(command):
    """The command on one line, each newline between commands turned into `;`, or None when the shell would run or
    read text this guard cannot follow: a substitution outside single quotes, or $'...' and $"..." quoting.

    Follows the shell's quoting, so a newline or `$(date)` inside a quoted argument stays what it is there: text.
    The lines of a here-document come out as commands, which errs towards holding them.
    """
    if not isinstance(command, str) or len(command) > SCAN_LIMIT:
        return None
    out, quote, i, comment = [], None, 0, False
    while i < len(command):
        c, following = command[i], command[i + 1:i + 2]
        if comment:   # a comment runs to the end of the line and is dropped: a quote or backslash in it is not shell
            comment = c not in "\r\n"
            if not comment:
                out.append(" ; ")
        elif quote == "'":
            quote = None if c == "'" else quote
            out.append(c)
        elif c == "\\" and following:
            if following not in "\r\n":
                out.append(c + following)   # the next character is taken literally
            elif command[i + 1:i + 3] == "\r\n":
                i += 1                       # a backslash at the end of a line joins it to the next
            i += 2
            continue
        elif c == "`" or (c == "$" and following == "("):
            return None
        elif quote == '"':
            quote = None if c == '"' else quote
            out.append(c)
        elif c == "$" and following in ("'", '"'):
            return None   # $'...' ends at a different quote than '...' does, and shlex only knows the second
        elif c in "\r\n":
            out.append(" ; ")
        else:
            quote = c if c in "'\"" else None
            # a `#` starts a comment only at the start of a word: after nothing, a separator, or unescaped blank
            comment = c == "#" and (not out or out[-1] == " ; " or (len(out[-1]) == 1 and out[-1] in " \t;&|()"))
            if not comment:
                out.append(c)
        i += 1
    return "".join(out)


def option_named(arg, names):
    """Is this argument one of these long options, spelled out or shortened the way argparse accepts?"""
    option = arg.split("=", 1)[0]
    return len(option) > 2 and option.startswith("--") and any(name.startswith(option) for name in names)


VARIABLE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}|\$([A-Za-z_][A-Za-z0-9_]*)")
ASSIGNMENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=[^$`]*")   # a plain value: nothing the shell would expand or run
SETS = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\+?=")       # a word that may set a variable, wherever it stands
# Words that make what follows conditional, repeated or grouped, or that set variables in other ways. After one of
# them the guard no longer knows which value a variable holds, so it stops reading variables for the rest.
BINDS = {"if", "then", "else", "elif", "fi", "while", "until", "do", "done", "for", "select", "case", "esac", "{", "}",
         "!", "function", "read", "readarray", "mapfile", "getopts", "declare", "typeset", "local", "export", "readonly",
         "unset", "let", "printf", "source", ".", "eval", "set", "env", "command", "builtin", "exec", "coproc", "time"}


def literal_dollar(line):
    """Is a `$` in this shell line taken literally ('$S' or \\$S), or used in a ${...} form other than ${NAME}?
    Then a variable reference does not mean what a plain reading says, and the guard reads none of them."""
    quote, i = None, 0
    while i < len(line):
        c = line[i]
        if quote == "'":
            if c == "$":
                return True
            quote = None if c == "'" else quote
        elif c == "\\":
            if line[i + 1:i + 2] == "$":
                return True
            i += 1
        elif c == "$" and line[i + 1:i + 2] == "{" and not re.match(r"\$\{[A-Za-z_][A-Za-z0-9_]*\}", line[i:]):
            return True
        elif quote == '"':
            quote = None if c == '"' else quote
        elif c in "'\"":
            quote = c
        i += 1
    return False


def segments_of(command, cwd=None, project_dir=None):
    """The command as the shell runs it: ([(words, desk script name or None), ...], [redirection targets]).

    A segment is a plain call to a desk script when it is `python3 <one of the desk's scripts> ...` and the shell
    has not changed directory before it. Returns None when the text cannot be told apart safely (substitution,
    a subshell, $'...' quoting, unbalanced quotes); the caller then matches the whole text.
    """
    line = shell_form(command)
    if line is None:
        return None
    try:
        tokens = _tokens(line)
    except ValueError:
        return None
    scripts, base = script_paths(project_dir), cwd or os.getcwd()
    segments, targets, current, moved, redirect, variables = [], [], [], False, False, {}
    known, before = not literal_dollar(line), ";"   # whether variables can be read at all; the operator before
    expand = lambda word: VARIABLE.sub(lambda m: variables.get(m.group(1) or m.group(2), m.group(0)), word) if known else word
    for token in tokens + [";"]:
        if token and set(token) <= set("();<>|&"):
            if "(" in token or ")" in token:
                return None
            if "<" in token or ">" in token:
                redirect = True   # the next word names a file; the command carries on after it
                continue
            if current:
                if current[0] in BINDS:
                    known = False
                certain = before == ";" and token == ";" and len(current) == 1   # runs, in this shell, every time
                for word in current:
                    match = SETS.match(word)
                    if match and not (certain and "+=" not in word[:match.end()]):
                        variables.pop(match.group(1), None)   # may or may not have changed: no longer known
                current = [expand(word) for word in current]   # S=/path; python3 "$S/inbox.py": the shell's own reading
                if certain and ASSIGNMENT.fullmatch(current[0]):
                    name, value = current[0].split("=", 1)
                    variables[name] = value
                elif certain and SETS.match(current[0]):
                    variables.pop(SETS.match(current[0]).group(1), None)
                # after cd a relative path could name a file planted there; an absolute one names the same file anywhere
                plain = len(current) > 1 and current[0] in ("python3", "python") and (not moved or os.path.isabs(current[1]))
                segments.append((current, scripts.get(resolve(current[1], base)) if plain else None))
                moved = moved or current[0] in ("cd", "pushd", "popd")
            current, before = [], token
        elif redirect:
            targets.append(token)
            redirect = False
        else:
            current.append(token)
    return segments, targets


def subcommand(words):
    """The first plain word after the script: what a desk script is asked to do."""
    i = 2
    while i < len(words):
        if option_named(words[i], PATH_OPTIONS + ("--dir",)) and "=" not in words[i]:
            i += 2
        elif words[i].startswith("-"):
            i += 1
        else:
            return words[i]
    return None


def path_values(words):
    """[(option, value), ...] for the options of a desk script call that name a file or a directory."""
    found = []
    for i, arg in enumerate(words[2:], 2):
        if option_named(arg, PATH_OPTIONS + ("--dir",)):
            found.append((arg.split("=", 1)[0], arg.split("=", 1)[1] if "=" in arg else (words[i + 1] if i + 1 < len(words) else "")))
    return found


def own_file(name, option, value, cwd, project_dir):
    """Is this the script's own file in this project's desk, such as --inbox .exec/inbox.jsonl for inbox.py?"""
    own = OWN_FILE.get(name)
    if not own or not option_named(option, (own[0],)):
        return False
    return resolve(value, cwd or os.getcwd()) == os.path.join(os.path.realpath(os.path.join(project_dir or cwd or ".", ".exec")), own[1])


def shell_text(command, cwd=None, project_dir=None):
    """The text to match patterns against: what the shell runs, without the words a desk script is only given to record.

    A plain call to a desk script is reduced to its name, what it is asked to do, and any file it is pointed at
    other than its own; `--covers` is kept because it changes who is authorised. Everything else is kept whole.
    """
    parsed = segments_of(command, cwd, project_dir)
    if not parsed:
        return command if isinstance(command, str) else ""
    parts = []
    for words, name in parsed[0]:
        if not name:
            parts.append(" ".join(words))
            continue
        kept = ["python3", name, subcommand(words) or ""]
        if name == "decisions.py" and any(option_named(arg, ("--covers",)) for arg in words[2:]):
            kept.append("--covers")
        for option, value in path_values(words):
            if not own_file(name, option, value, cwd, project_dir):
                kept += [option, value]
        parts.append(" ".join(kept))
    return " ; ".join(parts + parsed[1])


KEYWORDS = {"{", "}", "!", "if", "then", "else", "elif", "do", "while", "until", "time"}
WRAPPERS = {"sudo": {"-u", "-g", "-C", "-D", "-h", "-p", "-r", "-t", "-U"}, "doas": {"-u", "-C"}, "env": {"-u", "-C", "-S"},
            "nice": {"-n"}, "timeout": {"-s", "-k", "--signal", "--kill-after"}, "stdbuf": {"-i", "-o", "-e"},
            "xargs": {"-I", "-n", "-P", "-L", "-d", "-E", "-s", "-a"}, "exec": {"-a"}, "nohup": set(), "setsid": set(),
            "command": set(), "builtin": set(), "unbuffer": set()}   # programs that run the program named after them
LEADING_VALUES = {"timeout": 1}   # timeout 5 git push: the duration comes before the program


def program(words):
    """The words from the program that runs on: shell keywords, assignments and wrappers (sudo, env, timeout 5) skipped."""
    i = 0
    while i < len(words):
        word = words[i]
        if word in KEYWORDS or re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", word):
            i += 1
        elif word in WRAPPERS:
            i += 1
            while i < len(words) and words[i].startswith("-") and words[i] != "-":
                if words[i] == "--":
                    i += 1
                    break
                i += 2 if words[i] in WRAPPERS[word] else 1
            i += LEADING_VALUES.get(word, 0)
        else:
            return words[i:]
    return []


def flatten(text, sep=" "):
    """The text read loosely: quotes and escapes taken out, substitutions opened up.

    Patterns run on this as well as on the text itself. Where the guard could not take a command apart, or where
    code sits inside an argument (eval, sh -c), a quoted or escaped word is still the word the shell runs:
    `"kubectl" delete`, `r\\m -rf`, `$'mv' .exec`. Reads some text as code that is not; never the reverse.
    """
    out = re.sub(r"\$(?=['\"])", "", text)
    out = re.sub(r"\\\r?\n", "", out)   # a backslash at the end of a line joins it to the next
    out = re.sub(r"\\(.)", r"\1", out, flags=re.S)
    out = out.replace("'", "").replace('"', "")
    return re.sub(r"\$\(|[`(){}]", sep, out)


def texts(command, cwd=None, project_dir=None):
    """What patterns are matched against: the words as the shell sees them, and the same read loosely."""
    text = shell_text(command, cwd, project_dir)
    return [text, flatten(text)]


SHELLS = {"sh", "bash", "zsh", "dash", "ksh"}


def handed_code(words):
    """The code a call hands to a shell: ('eval', body) runs in this shell, ('shell', body) in a new one.

    For `sh -c` the words after the code are read with it: they are its $0, $1 ... (`sh -c 'mv "$1" x' sh .exec`),
    and a command read loosely has its code split into words.
    """
    if not words:
        return None
    if words[0] == "eval" and len(words) > 1:
        return "eval", " ".join(words[1:])
    if os.path.basename(words[0]) in SHELLS:
        for i, word in enumerate(words[1:-1], 1):
            if re.fullmatch(r"-[a-zA-Z]*c[a-zA-Z]*", word):
                return "shell", " ".join(words[i + 1:])
    return None


# What a refusal adds when the command was read loosely, so a run can send the same call in a form that can be read.
LOOSE_HINT = (" (part of the command could not be taken apart, for a substitution, a heredoc or a subshell, so that "
              "part was read whole, its text included; give a desk script its text in plain quotes)")


def reaches_control(command, cwd, project_dir, places=None, depth=0, checked=None):
    """Does a path in this command, wildcards and `cd` included, land on the run markers or the inbox, or move the desk away?

    Code handed to eval or to `sh -c` is read the same way: eval in the same shell, so a `cd` inside it carries on.
    """
    desk = os.path.realpath(os.path.join(project_dir, ".exec"))
    runs, inbox, memory = os.path.join(desk, ".runs") + os.sep, os.path.join(desk, "inbox.jsonl"), os.path.join(desk, "memory.jsonl")
    posts = os.path.join(desk, "posts.jsonl")
    control = {os.path.join(desk, "decisions.jsonl"), os.path.join(desk, "config.json")}
    if depth > 8:
        return "it nests code inside code too deeply to follow"
    parsed = segments_of(command, cwd, project_dir)
    loose = not parsed
    if loose:
        try:   # could not be taken apart: read loosely, split wherever a command could end, every word looked at as a path
            parsed, current = ([], []), []
            for token in _tokens(flatten(command, " ; ").replace("\n", " ; ")) + [";"]:
                if token and set(token) <= set("();<>|&"):
                    if current:
                        parsed[0].append((current, None))
                        parsed[1].extend(current)
                    current = []
                else:
                    current.append(token)
        except (ValueError, TypeError):
            return None

    checked = set() if checked is None else checked   # (word, directory, mover) already looked at, across nested code

    def reached(word, here, mover=False):
        if (word, here, mover) in checked:
            return None
        checked.add((word, here, mover))
        for path in [resolve(word, here)] + _expand(word, here):
            if (path + os.sep).startswith(runs):
                return "it touches the markers that tell the guard a routine run is unattended"
            if path == inbox:
                return "it touches the inbox directly instead of through inbox.py"
            if path == memory:
                return "it touches the desk's memory directly instead of through memory.py"
            if path == posts:
                return "it touches the record of published posts directly instead of through posts.py"
            if path in control:
                return "it touches the guard's configuration or the decision log directly"
            if mover and path == desk:
                return "it moves or removes the desk's directory, which would switch the guard off"
        return None

    # Every directory the shell may be in at some point of the command. A `cd` in a pipeline, in a background job or
    # one that fails changes nothing, so a path is checked against each of them, not only the last.
    places = places if places is not None else [cwd]
    for words, name in parsed[0]:
        if name:   # a desk script: only the files it is pointed at are paths
            paths, mover = [v for o, v in path_values(words) if not own_file(name, o, v, cwd, project_dir)], False
        elif not loose and reads_only(words, places[-1], project_dir):
            paths, mover = [], False   # cat .exec/config.json reads it; a redirection in the same command is still checked
            whole = words
        else:
            whole, words = words, (words if loose else program(words))
            if not words:
                continue
            # every word but the program is a path, a wrapper's own values included (`env -C .exec/.r* rm s1.json`);
            # read loosely, `A='b c' mv` has lost its quotes and any word may be the program
            paths = whole[:len(whole) - len(words)] + words[1:]
            mover = words[0] in MOVERS if not loose else any(w in MOVERS for w in words)
        for word in paths:
            for here in list(places):
                why = reached(word, here, mover)
                if why:
                    return why + LOOSE_HINT if loose else why
        if name:
            starts = ()
        elif not loose:
            starts = (words,)
        else:   # the first eval and the first shell: the code after either holds every later one, read on recursion
            firsts = (next((k for k, w in enumerate(words) if match(w)), None)
                      for match in (lambda w: w == "eval", lambda w: os.path.basename(w) in SHELLS))
            starts = [words[k:] for k in firsts if k is not None]
        for handed in filter(None, map(handed_code, starts)):
            kind, body = handed
            why = reaches_control(body, places[-1], project_dir, places if kind == "eval" else list(places), depth + 1, checked)
            if why:
                return why
        if not name:
            for k, word in enumerate(words[:-1]):
                if word == "cd" and (k == 0 or loose):
                    places.append(resolve(words[k + 1], places[-1]))
    for word in parsed[1]:   # a redirection writes its target, wherever in the command it stands
        for here in places:
            why = reached(word, here)
            if why:
                return why
    return None


def read_log(project_dir):
    """Rows of the decision log and whether its hash chain verified. A broken log covers nothing."""
    try:
        path = os.path.join(project_dir, ".exec", "decisions.jsonl")   # read bounded: a link could name /dev/zero
        events = decisions.load(io.StringIO(trace.read_small(path, 8 << 20))) if os.path.lexists(path) else []
        if decisions.verify(events) is None:
            return decisions.state(events), True
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    return [], False


def resolve(target, cwd):
    return os.path.realpath(os.path.join(cwd, os.path.expanduser(str(target))))


def inside_desk(path, project_dir):
    roots = [os.path.join(project_dir, ".exec"), os.path.join(project_dir, ".claude", "agent-memory"),
             os.path.join(project_dir, ".claude", "agent-memory-local"),
             os.path.join(os.path.expanduser("~"), ".claude", "agent-memory")]
    closed = [os.path.join(project_dir, ".exec", "work"), os.path.join(project_dir, ".exec", ".runs")]
    if any((path + os.sep).startswith(os.path.realpath(root) + os.sep) for root in closed):
        return False
    return any(path.startswith(os.path.realpath(root) + os.sep) for root in roots)


def staff_write_problem(path, project_dir):
    """Why the staff agent may not write this file, or None. It writes only inside a worktree under .exec/work/."""
    work = os.path.realpath(os.path.join(project_dir, ".exec", "work")) + os.sep
    if not path.startswith(work):
        return "outside its worktree under .exec/work/"
    parts = path[len(work):].split(os.sep)
    if len(parts) < 2:
        return "not inside a worktree"
    hit = [part for part in parts[1:] if part in PROTECTED]
    return "%s, which holds files that run by themselves" % hit[0] if hit else None


def worktree_branch(base, project_dir):
    """The branch of the linked git worktree under .exec/work/ that holds this path, when staff may work on it; else None.

    A plain directory there is not a worktree: git run inside it finds the operator's checkout and acts on that.
    Read from the files `git worktree add` leaves, without running git.
    """
    work = os.path.realpath(os.path.join(project_dir, ".exec", "work")) + os.sep
    if not (base + os.sep).startswith(work) or base + os.sep == work:
        return None
    root = os.path.join(work, (base + os.sep)[len(work):].split(os.sep)[0])
    pointer = os.path.join(root, ".git")
    try:
        if os.path.islink(pointer) or not os.path.isfile(pointer):
            return None
        first = (trace.read_small(pointer, 4096).splitlines() or [""])[0].strip()
        gitdir = resolve(first[len("gitdir:"):].strip(), root) if first.startswith("gitdir:") else ""
        if os.path.basename(os.path.dirname(gitdir)) != "worktrees":
            return None
        head = routines.read_small(os.path.join(gitdir, "HEAD"), 4096).strip()
    except (OSError, ValueError):
        return None
    branch = head[len("ref: refs/heads/"):] if head.startswith("ref: refs/heads/") else ""
    return branch if BRANCH.fullmatch(branch) else None


def _words(args, flags=(), valued=(), seen=None):
    """The plain words among args when every option is a known one, otherwise None. After `--` everything is a word.
    Flags met as options, not as another option's value, are added to `seen`."""
    words, i = [], 0
    while i < len(args):
        arg = args[i]
        name, equals, _ = arg.partition("=")
        if arg == "--":
            return words + list(args[i + 1:])
        if not arg.startswith("-"):
            words.append(arg)
        elif name in valued:
            i += 0 if equals else 1
        elif arg not in flags:
            return None
        elif seen is not None:
            seen.append(arg)
        i += 1
    return words


def staff_allows(segment, cwd, project_dir):
    """Is this one command part of preparing reversible work in a worktree? Everything else falls to the adviser rules."""
    work = os.path.realpath(os.path.join(project_dir, ".exec", "work")) + os.sep
    in_work = lambda path: (path + os.sep).startswith(work) and path + os.sep != work
    name, args = segment[0], list(segment[1:])
    if name == "mkdir":
        paths = [a for a in args if not a.startswith("-")]
        return bool(paths) and all(a in ("-p", "--parents") for a in args if a.startswith("-")) and all(in_work(resolve(p, cwd)) for p in paths)
    if name == "gh":   # only the options a draft needs: nothing that reads a local file, opens a browser or names another repository
        if args[:2] == ["pr", "create"]:
            drafts = []   # `--title --draft` gives the title the value "--draft": only a flag read as a flag counts
            return _words(args[2:], ("--draft", "-d"), ("--title", "-t", "--body", "-b", "--head", "-H", "--base", "-B"), drafts) == [] and bool(drafts)
        return len(args) >= 2 and args[0] == "pr" and args[1] in GH_READ and _words(
            args[2:], ("--name-only",), ("--json", "--jq", "-q", "--state", "-s", "--limit", "-L", "--head", "-H", "--base", "-B", "--search", "-S")) is not None
    if name != "git":
        return False
    base = resolve(".", cwd)
    while args and args[0].startswith("-"):
        if args[0] != "-C" or len(args) < 2:
            return False   # -c and every other global option can change what git runs
        base, args = resolve(args[1], base), args[2:]
    if not args:
        return False
    sub, rest = args[0], args[1:]
    if sub == "worktree":
        if rest == ["list"]:
            return True
        if rest[:1] == ["add"] and len(rest) == 4 and rest.count("-b") == 1 and rest.index("-b") < 3:
            at = rest.index("-b")
            path = [r for i, r in enumerate(rest) if i not in (0, at, at + 1)][0]
            return bool(BRANCH.fullmatch(rest[at + 1])) and not path.startswith("-") and in_work(resolve(path, base))
        return rest[:1] == ["remove"] and len(rest) == 2 and not rest[1].startswith("-") and in_work(resolve(rest[1], base))
    branch = worktree_branch(base, project_dir) if sub in STAFF_GIT else None
    if not branch:
        return False   # not a linked worktree on an exec/ or claude/ branch: git here would act on the operator's checkout
    if sub == "commit":   # a message and nothing else: no file to read it from, no skipped hooks, no other author
        return _words(rest, ("-a", "--all"), ("-m", "--message", "-am")) == []
    if sub == "push":
        words = _words(rest, ("-u", "--set-upstream"))
        return words is not None and words == ["origin", branch]   # the worktree's own branch and nothing else
    if sub == "fetch":
        return rest in ([], ["origin"])
    return _words(rest, ("-A", "--all", "-u", "--update")) is not None   # add


def reads_only(words, cwd, project_dir):
    """A call that only reads: one the desk's advisers may run, other than a desk script (cat, ls, grep, git ls-files)."""
    if not words or system_program(words[0]) not in READ_ONLY | {"git", "find"}:
        return False   # the shell check below would refuse it anyway; this spares it a long command's tokens
    return agent_shell_problem(shlex.join(words), cwd, (), project_dir) is None


def changing_texts(command, cwd, project_dir):
    """The text of the calls that could change something: reads and the words given to desk scripts left out.

    Taken apart, `cat .exec/config.json; git ls-files .exec/.runs` changes nothing, while a redirection target always
    counts. A command that cannot be taken apart is read whole, as before.
    """
    parsed = segments_of(command, cwd, project_dir)
    if not parsed:
        return texts(command, cwd, project_dir)
    kept = [words for words, name in parsed[0] if name or not reads_only(words, cwd, project_dir)]
    text = " ; ".join([shell_text(shlex.join(words), cwd, project_dir) for words in kept] + parsed[1])
    return [text, flatten(text)]


def control_reason(tool, tool_input, cwd, project_dir):
    """Does this call change who is authorised, or the guard itself? Returns why, or None."""
    if not isinstance(tool_input, dict):
        return None
    if tool == "Bash" and isinstance(tool_input.get("command"), str):
        command = tool_input["command"]
        seen = changing_texts(command, cwd, project_dir)   # a quoted command is not one that runs; a read changes nothing
        hit = lambda pattern: any(pattern.search(text) for text in seen)
        in_desk = (resolve(".", cwd) + os.sep).startswith(os.path.realpath(os.path.join(project_dir, ".exec")) + os.sep)
        reason = ("it records a decision that authorises irreversible actions" if hit(AUTHORISES) else
                  "it touches the guard's configuration or the decision log directly" if hit(CONTROL_FILE) or (in_desk and hit(CONTROL_NAME)) else
                  "it touches the inbox directly instead of through inbox.py" if hit(INBOX_FILE) else
                  "it touches the desk's memory directly instead of through memory.py" if hit(MEMORY_FILE) else
                  "it touches the record of published posts directly instead of through posts.py" if hit(POSTS_FILE) else
                  "it touches the markers that tell the guard a routine run is unattended" if hit(RUN_MARKERS) else None)
        if reason:   # read whole when it could not be taken apart: say so, so the call can come back in a readable form
            return reason + LOOSE_HINT if segments_of(command, cwd, project_dir) is None else reason
        reached = reaches_control(command, cwd, project_dir)
        if reached:
            return reached
    if tool in WRITERS:
        target = tool_input.get("file_path") or tool_input.get("notebook_path")
        if target:
            path = resolve(target, cwd)
            if path == os.path.realpath(os.path.join(project_dir, ".exec", "decisions.jsonl")):
                return "it writes the decision log directly instead of through decisions.py"
            if path == os.path.realpath(os.path.join(project_dir, ".exec", "config.json")):
                return "it creates or changes the guard's configuration"
            if path == os.path.realpath(os.path.join(project_dir, ".exec", "inbox.jsonl")):
                return "it writes the inbox directly instead of through inbox.py"
            if path == os.path.realpath(os.path.join(project_dir, ".exec", "memory.jsonl")):
                return "it writes the desk's memory directly instead of through memory.py"
            if path == os.path.realpath(os.path.join(project_dir, ".exec", "posts.jsonl")):
                return "it writes the record of published posts directly instead of through posts.py"
            if (path + os.sep).startswith(os.path.realpath(os.path.join(project_dir, ".exec", ".runs")) + os.sep):
                return "it touches the markers that tell the guard a routine run is unattended"
    return None


def _git_read_only(args):
    while args and args[0].startswith("-"):
        if args[0] == "-c":
            return False   # a configuration value can name a program for git to run
        args = args[2:] if args[0] == "-C" else args[1:]
    if not args:
        return False
    if args[0] in GIT_READ:
        return True
    return args[0] in GIT_LIST and all(a in GIT_LIST[args[0]] for a in args[1:])


SYSTEM_BIN = ("/usr/bin", "/bin", "/usr/local/bin", "/opt/homebrew/bin")
SYSTEM_TOOLS = {"git", "gh"}


def system_program(word):
    """`/opt/homebrew/bin/git` is git: on a Mac without the developer tools /usr/bin/git does not run, and Homebrew's does.
    Only these tools, and only from these system directories: a git anywhere else could be a file someone put there."""
    if os.path.isabs(word) and os.path.dirname(os.path.normpath(word)) in SYSTEM_BIN and os.path.basename(word) in SYSTEM_TOOLS:
        return os.path.basename(word)
    return word


def agent_shell_problem(command, cwd, extra_prefixes=(), project_dir=None, staff=False):
    """Why a desk agent may not run this shell command, or None when it may.

    Allowed: the desk's own scripts through python3, and read-only commands, joined with && || ; |.
    Refused: everything else, any redirection except to /dev/null, substitution, subshells, more than one line.
    """
    if not isinstance(command, str) or not command.strip():
        return "an empty command"
    if "\n" in command or "\r" in command:
        return "more than one line"
    if "`" in command or "$(" in command:
        return "command substitution"
    if shell_form(command) is None:
        return "quoting the guard cannot follow ($'...' or $\"...\")"
    try:
        tokens = _tokens(command)
    except ValueError:
        return "unbalanced quotes"
    segments, current, i = [], [], 0
    while i < len(tokens):
        token = tokens[i]
        if token in OPERATORS:
            segments.append(current)
            current = []
        elif token and set(token) <= set("();<>|&"):
            following = tokens[i + 1] if i + 1 < len(tokens) else ""
            if token in (">", ">>") and following == "/dev/null":
                i += 1
                if current and current[-1].isdigit():
                    current.pop()
            elif token == ">&" and following.isdigit():
                i += 1
                if current and current[-1].isdigit():
                    current.pop()
            else:
                return "the shell operator %s" % token
        else:
            current.append(token)
        i += 1
    segments.append(current)
    prefixes = [p.split() for p in extra_prefixes or () if isinstance(p, str) and p.strip()]
    scripts, moved = script_paths(project_dir), False
    for segment in segments:
        if not segment:
            continue
        if any(segment[:len(p)] == p for p in prefixes):
            continue   # what the operator allowed, as written: /usr/bin/gh pr list in the settings matches itself
        segment = [system_program(segment[0])] + segment[1:]
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", segment[0]):
            return "a variable set in front of a command"   # GIT_EXTERNAL_DIFF, PYTHONPATH and the like run programs
        name = segment[0]
        if any(segment[:len(p)] == p for p in prefixes):
            continue
        if staff and not moved and staff_allows(segment, cwd, project_dir or cwd):
            continue
        if name in ("cd", "pushd", "popd"):
            moved = True   # from here on the shell is elsewhere, and a relative path no longer means what the guard resolves
        if any(bad_option(name, arg) for arg in segment[1:]):
            return "an option of %s that writes a file or runs a program" % name
        if name == "uniq" and any(not arg.startswith("-") for arg in segment[1:]):
            return "uniq with file arguments"
        if name in ("python3", "python"):
            if moved:
                return "a desk script after cd; run it from where you are, with its full path"
            script = resolve(segment[1], cwd) if len(segment) > 1 else ""
            if script not in scripts:
                return "python outside the desk's own scripts"
            desk_root = os.path.realpath(os.path.join(project_dir or cwd, ".exec")) + os.sep
            for option, value in path_values(segment):
                if option_named(option, ("--dir",)):
                    return "a desk script pointed at another directory"
                if not resolve(value, cwd).startswith(desk_root):
                    return "a desk script writing outside .exec/"
        elif name == "git":
            if not _git_read_only(segment[1:]):
                return "git %s" % " ".join(segment[1:3])
        elif name == "find":
            if any(a in ("-delete", "-exec", "-execdir", "-ok", "-okdir", "-fprint", "-fprint0", "-fprintf", "-fls") for a in segment):
                return "find with an action"
        elif name not in READ_ONLY:
            return name
    return None


def _decision(kind, reason):
    return {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": kind, "permissionDecisionReason": reason}}


def _trace(project_dir, payload, data):
    try:   # trace.append writes nothing into a linked desk folder, as the MCP server reads nothing from one
        trace.append(os.path.join(project_dir, ".exec", "trace.jsonl"), "guard", session=payload.get("session_id"), data=data)
    except Exception:
        pass   # the trace is a diagnostic; failing to write it, for any reason, must not change the decision


def unattended(payload, project_dir, env=None):
    """The routine this session is running with nobody attending, or None.

    A session is marked by the prompt hook, which sees the routine's opening line, or by `routines.py begin`.
    A marker without a session id counts only in a cloud session, where the checkout belongs to that run alone.
    """
    env = os.environ if env is None else env
    session = str(payload.get("session_id") or "")
    sessions = [session] if re.fullmatch(r"[A-Za-z0-9_-]{1,80}", session) else []
    if env.get("CLAUDE_CODE_REMOTE") == "true":
        sessions.append(None)
    for name in sessions:
        marker = routines.read_marker(project_dir, name)   # the copy in .exec/.runs, or its shadow outside the project
        if not marker:
            continue
        if marker.get("damaged"):
            return str(marker.get("routine"))   # a marker that exists and cannot be read still marks the session
        try:
            if name is None:
                started = datetime.datetime.fromisoformat(str(marker.get("started")).replace("Z", "+00:00"))
                if datetime.datetime.now(datetime.timezone.utc) - started > datetime.timedelta(hours=MARKER_HOURS):
                    continue
            return str(marker.get("routine") or "routine")
        except (ValueError, AttributeError, TypeError):
            continue
    return "unattended" if env.get("EXEC_DESK_UNATTENDED") == "1" else None


ADVISERS = ("ceo", "coo", "cfo", "cto", "board", "reviewer")   # the roles that advise; they may only read connectors, as connector_reads judges

# The desk's own MCP server, as the plugin registers it, and its tools. All of them read; none of them writes.
# A project could name a server of its own plugin_exec-desk_exec-desk and so borrow these seven names; that gains it
# only read-like names, which any server could choose anyway, so the exact names are a convenience, not a boundary.
DESK_MCP = "mcp__plugin_exec-desk_exec-desk__"
DESK_MCP_TOOLS = ("desk_status", "inbox_list", "decisions_list", "decision_get", "memory_list", "briefs_list", "brief_read")


def name_words(name):
    """The words of a tool's own name, snake_case, kebab-case and camelCase alike: getJiraIssue is get, jira, issue,
    and URLFetch is url, fetch."""
    spaced = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name))
    return [w for w in re.split(r"[^a-z]+", spaced.lower()) if w]


def strings(value):
    """Every string in a tool's input, each with whether a key above it contains sql or statement. The walk keeps its
    own stack and tests each key once, so input of any depth or width is read in linear time without recursion."""
    stack = [(value, False)]
    while stack:
        value, under = stack.pop()
        if isinstance(value, str):
            yield under, value
        elif isinstance(value, dict):
            stack.extend((v, under or bool(SQL_KEY.search(str(k)))) for k, v in value.items())
        elif isinstance(value, list):
            stack.extend((v, under) for v in value)


def given_sql(tool, tool_input):
    """Does the input hand this tool a SQL statement? Any string that reads as one, for a tool whose name contains a
    statement word (STATEMENT_NAME); a string at or below a key containing sql or statement, for any other tool."""
    named = bool(STATEMENT_NAME.search(tool[len("mcp__"):] if tool.startswith("mcp__") else tool))
    return any(looks_like_sql(text) for under, text in strings(tool_input) if named or under)


NOTIFY_TEXT = ("message", "text")


def notifies_operator(config, tool, tool_input):
    """Is this a routine run's message to the operator, as `notify` in .exec/config.json names it? Only that exact tool,
    only that exact recipient under that one field, and nothing else in the input but the text: no thread, no
    broadcast, no attachment. A setting that is missing, partial or not plain strings allows nothing."""
    notify = config.get("notify")
    if not isinstance(notify, dict):
        return False
    send, field, to = notify.get("tool"), notify.get("field"), notify.get("to")
    if not all(isinstance(v, str) and v for v in (send, field, to)) or field in NOTIFY_TEXT or tool != send \
            or not isinstance(tool_input, dict):
        return False
    if tool_input.get(field) != to or set(tool_input) - {field, *NOTIFY_TEXT}:
        return False
    return any(isinstance(tool_input.get(k), str) for k in NOTIFY_TEXT) and \
        all(isinstance(tool_input[k], str) for k in NOTIFY_TEXT if k in tool_input)


def connector_reads(tool, allowed=(), tool_input=None):
    """May this connector tool run where only reads may (an unattended run, an adviser)? The desk's own read-only
    server by its exact names, what the operator listed, and tools whose name reads as a read and says nothing else;
    a tool handed a SQL statement where given_sql looks for one is not a read by name."""
    if tool.startswith(DESK_MCP) and tool[len(DESK_MCP):] in DESK_MCP_TOOLS:
        return True
    for pattern in allowed or ():
        try:
            if isinstance(pattern, str) and re.search(pattern, tool):
                return True
        except re.error:
            continue
    words = name_words(tool.split("__")[-1])
    reads = [i for i, w in enumerate(words) if w in READ_WORDS]
    if not reads:
        return False
    # A read followed by and/then/or is a read and something else (fetch_and_archive, get_then_dispatch,
    # get_or_create); search_public_and_private and list_accounts_or_orgs join two things the read covers.
    if any(w in JOINS and i > 0 and words[i - 1] in READ_WORDS for i, w in enumerate(words)):
        return False
    joins = [i for i, w in enumerate(words) if w in JOINS]
    if joins and any(w in WRITE_WORDS for w in words[joins[0] + 1:]):   # get_issue_and_close: whatever comes after acts
        return False
    if any(w in WRITE_WORDS and (w not in NOUN_VERBS or i < reads[0]) for i, w in enumerate(words)):
        return False
    return not given_sql(tool, tool_input)


def decide(payload, project_dir, today, env=None):
    """The hook output for this tool call, or None to let the normal permission flow run."""
    if not os.path.isdir(os.path.join(project_dir, ".exec")):
        return None
    config, config_ok = load_config(project_dir)
    tool, tool_input = payload.get("tool_name"), payload.get("tool_input")
    cwd = payload.get("cwd") if isinstance(payload.get("cwd"), str) else project_dir
    extra = config.get("extra_rules") if isinstance(config.get("extra_rules"), list) else []
    mode = config.get("guard") if config.get("guard") in MODES else "ask"
    kinds = classify(tool, tool_input, extra, cwd, project_dir)
    command = tool_input.get("command") if tool == "Bash" and isinstance(tool_input, dict) else None
    command = " ;\n".join(texts(command, cwd, project_dir)) if isinstance(command, str) else ""   # what runs, not what is quoted
    routine = unattended(payload, project_dir, env)
    broken = None if config_ok else ("exec-desk guard: .exec/config.json cannot be read, so its mode and project rules are "
                                     "unknown. Fix or remove the file; until then this call needs your confirmation.")
    control = control_reason(tool, tool_input, cwd, project_dir)
    role = role_of(payload.get("agent_type"))
    if role:
        staff = role == "staff"
        if tool in WRITERS and isinstance(tool_input, dict):
            target = tool_input.get("file_path") or tool_input.get("notebook_path")
            if target and staff:
                problem = staff_write_problem(resolve(target, cwd), project_dir)
                if problem:
                    return _decision("deny", "exec-desk staff writes only inside its git worktree under .exec/work/. "
                                             "Refused: %s. Describe the change for the operator instead." % problem)
            elif target and role == "publisher" and not (resolve(target, cwd) + os.sep).startswith(
                    os.path.realpath(os.path.join(project_dir, ".exec", "drafts", "posts")) + os.sep):
                return _decision("deny", "exec-desk publisher writes drafts only, in a folder under .exec/drafts/posts/. "
                                         "Put anything else in your report.")
            elif target and not inside_desk(resolve(target, cwd), project_dir):
                return _decision("deny", "exec-desk agents write only under .exec/ and their memory directory. "
                                         "Put the proposal in your answer and let the operator apply it.")
            if control:
                return _decision("deny", "exec-desk agents do not edit the guard's configuration or the decision log; "
                                         "decisions go through decisions.py and the configuration is the operator's.")
        if kinds:
            return _decision("deny", "exec-desk agents advise and never run irreversible actions (%s). "
                                     "Name the action in your answer; the operator runs it." % ", ".join(kinds))
        if browser_acts(tool):
            return _decision("deny", "exec-desk agents do not act in a browser: publishing happens in the operator's own "
                                     "session, through /exec-desk:publish, after the operator's yes. %s was refused." % tool)
        if role == "publisher" and (str(tool).startswith("mcp__") or tool not in ADVISER_TOOLS | set(WRITERS)):
            return _decision("deny", "exec-desk publisher reads the project and writes drafts; it uses no connectors and no "
                                     "other tools, and posting is the operator's. %s was refused." % tool)
        if role in ADVISERS and not str(tool).startswith("mcp__") and tool not in ADVISER_TOOLS:
            return _decision("deny", "exec-desk advisers read and run read-only commands; %s is not one of their tools. "
                                     "Say in your memo what you would need it for." % tool)
        if str(tool).startswith("mcp__") and role in ADVISERS:
            allowed = config.get("agent_tools") if isinstance(config.get("agent_tools"), list) else ()
            if not connector_reads(str(tool), allowed, tool_input):
                return _decision("deny", "exec-desk advisers read from connectors and never change anything through them: "
                                         "%s does not look like a read. Say what you would want done; the operator can do it, "
                                         "or allow this tool under agent_tools in .exec/config.json." % tool)
        if tool == "Bash":
            if role in ("reviewer", "publisher") and writes_desk_state(command):
                return _decision("deny", "exec-desk %s reads the desk's state and changes none of it: of the desk's scripts "
                                         "it runs only what reads (list, check, show and the like). %s was refused."
                                 % (role, writes_desk_state(command)))
            if PUBLISHES.search(command):
                if role == "desk" and not routine:
                    return _decision("ask", "exec-desk guard: the desk is about to record a post as published. Confirm only "
                                            "if you published it.")
                return _decision("deny", "Only the operator records that a post was published. Leave the draft and say "
                                         "it is ready.")
            if RESOLVES.search(command):
                if role == "desk" and not routine:
                    return _decision("ask", "exec-desk guard: the desk is about to resolve an inbox item or settle a "
                                            "conflict in the desk's memory. Confirm only if this is your answer.")
                return _decision("deny", "Only the operator resolves inbox items and settles conflicts in the desk's memory. "
                                         "Leave it open and say what you recommend.")
            allowed = [c for key in (("agent_commands", "staff_commands") if staff else ("agent_commands",))
                       for c in (config.get(key) if isinstance(config.get(key), list) else [])]
            problem = agent_shell_problem(tool_input.get("command") if isinstance(tool_input, dict) else None, cwd, allowed,
                                          project_dir, staff=staff)
            if problem and staff:
                return _decision("deny", "exec-desk staff may run the desk's scripts, read-only commands, and what it takes to "
                                         "prepare work in a worktree: git worktree add .exec/work/<name> -b exec/<name>, then "
                                         "git -C <worktree> add, commit, push -u origin exec/<name>, and gh pr create --draft. "
                                         "Refused: %s. The operator can allow more under staff_commands in .exec/config.json." % problem)
            if problem:
                return _decision("deny", "exec-desk agents may run only the desk's own scripts and read-only commands "
                                         "(ls, cat, grep, find, git log and the like), on one line, without redirection. "
                                         "Refused: %s. Say what you need; the operator can run it or allow it under "
                                         "agent_commands in .exec/config.json." % problem)
    if routine and browser_acts(tool):   # before "off" and before unattended "ask": a routine never publishes
        _trace(project_dir, payload, {"action": "refused", "routine": routine, "kinds": ["browser"]})
        return _decision("deny", "%s acts on a web page or a screen, and a routine run never publishes or posts: publishing "
                                 "waits for the operator in /exec-desk:publish, whatever unattended_tools, unattended or "
                                 "guard say. File the draft in the inbox instead." % tool)
    if mode == "off":
        return None
    if routine:
        refused = None
        if control:
            refused = "%s, and a routine run does not change who is authorised" % control
        elif RECORDS.search(command) or RESOLVES.search(command) or PUBLISHES.search(command):
            refused = ("recording or closing a decision, resolving an inbox item, settling the memory and recording a "
                       "publication are the operator's")
        elif kinds:
            refused = "%s is irreversible, and a routine run never performs an irreversible action, covered or not" % ", ".join(kinds)
        elif OUTWARD.search(command):
            refused = "a routine run sends nothing (no comments, reviews or issues) and opens pull requests only with --draft"
        elif str(tool).startswith("mcp__") and not notifies_operator(config, tool, tool_input) and not connector_reads(str(tool), config.get("unattended_tools") if isinstance(config.get("unattended_tools"), list) else (), tool_input):
            refused = ("%s does not look like a read, and a routine run only reads from connectors (the operator can allow a tool "
                       "under unattended_tools in .exec/config.json)" % tool)
        if refused and config.get("unattended") == "ask":   # the operator chose a waiting prompt over a refusal
            _trace(project_dir, payload, {"action": "hold", "mode": "ask", "routine": routine,
                                          "kinds": kinds or (["desk-control"] if control else ["outward"])})
            return _decision("ask", "exec-desk guard: %s. This is a routine run (%s), set to ask instead of refusing. "
                                    "Confirm only if you are here and this is yours to allow." % (refused, routine))
        if refused:
            _trace(project_dir, payload, {"action": "refused", "routine": routine,
                                          "kinds": kinds or (["desk-control"] if control else ["outward"])})
            return _decision("deny", "exec-desk guard: %s. Nobody attends this run (routine %s). File a request for the "
                                     "operator with inbox.py add --kind approval, and carry on with what is reversible."
                                     % (refused, routine))
    if control:
        _trace(project_dir, payload, {"action": "hold", "mode": mode, "kinds": ["desk-control"], "uncovered": ["desk-control"], "decisions": []})
        return _decision("ask", "exec-desk guard: %s. Confirm only if you asked for this." % control)
    if broken and str(tool).startswith("mcp__"):
        return _decision("ask", broken)   # project rules for connector tools live in the file that cannot be read
    if not kinds:
        return None
    rows, log_ok = read_log(project_dir)
    v = verdict(tool, tool_input, rows, today, extra, cwd, project_dir)
    if v["action"] == "pass":
        _trace(project_dir, payload, {"action": "authorised", "kinds": v["kinds"],
                                      "decisions": sorted({str(c["id"]) for c in v["covered"]})})
        return None
    _trace(project_dir, payload, {"action": "hold", "mode": mode, "kinds": v["kinds"], "uncovered": v["uncovered"], "decisions": []})
    reason = "exec-desk guard: %s is irreversible and no open decision covers it." % ", ".join(v["uncovered"])
    if not log_ok:
        reason += " The decision log failed verification, so nothing in it counts."
    reason += " Approve it here once, or record a decision that covers it with /exec-desk:decide."
    if mode == "note":
        return {"hookSpecificOutput": {"hookEventName": "PreToolUse", "additionalContext": reason}}
    return _decision("ask" if mode == "ask" else "deny", reason)


def on_error(payload, error):
    """What to answer when the guard itself failed: never let a risky call through unasked."""
    tool, tool_input = payload.get("tool_name"), payload.get("tool_input")
    tool = tool if isinstance(tool, str) else str(tool)
    role = role_of(payload.get("agent_type"))
    if role and (tool == "Bash" or tool in WRITERS):
        return _decision("deny", "exec-desk guard failed (%s); desk agents are refused until it works." % error)
    if role in ADVISERS and (tool not in ADVISER_TOOLS if not str(tool).startswith("mcp__") else not connector_reads(str(tool), (), tool_input)):
        return _decision("deny", "exec-desk guard failed (%s); an adviser may only read until it works." % error)
    try:
        risky = bool(classify(tool, tool_input)) or bool(control_reason(tool, tool_input, os.getcwd(), os.getcwd()))
    except Exception:
        risky = True
    if risky:
        return _decision("ask", "exec-desk guard failed (%s) on a call that looks irreversible; confirm it yourself." % error)
    if str(tool).startswith("mcp__") and not connector_reads(str(tool), (), tool_input):
        return _decision("ask", "exec-desk guard failed (%s) on a connector tool that does not look like a read; confirm it yourself." % error)
    return None


# Claude Code lets a call run when its hook times out (10 s in hooks.json), so the guard answers by itself first:
# a call it cannot judge within DEADLINE seconds is refused for the desk's agents and asked about otherwise.
DEADLINE = 6.0


class GuardTimeout(BaseException):
    """Raised by the alarm; a BaseException, so no `except Exception` inside decide() can swallow it."""


def _alarm(signum, frame):
    raise GuardTimeout()


def _timer(seconds):
    """Start (or, with 0, stop) the alarm, where the platform has one; Python checks for it inside the regex engine."""
    if hasattr(signal, "setitimer"):
        signal.signal(signal.SIGALRM, _alarm)
        signal.setitimer(signal.ITIMER_REAL, seconds)


def _unjudged(strict, why):
    return _decision("deny" if strict else "ask", "exec-desk guard: %s; the call is not let through unchecked." % why)


def _strict(payload, project_dir):
    """A desk agent's call or a routine run's: refused, not asked about, when the guard cannot judge it."""
    if role_of(payload.get("agent_type")):
        return True
    try:
        return bool(unattended(payload, project_dir))
    except Exception:
        return True


def main():
    raw = sys.stdin.read()
    in_desk = lambda d: os.path.isdir(os.path.join(str(d), ".exec"))
    try:
        payload = json.loads(raw)
    except (RecursionError, ValueError) as err:
        # Nested past what the parser can load, or an object it rejects (a number past the digit limit): in a desk
        # project the call is not waved through. Text that is not a JSON object at all is not a tool call.
        project_dir = os.environ.get("CLAUDE_PROJECT_DIR") or os.getcwd()
        if (isinstance(err, RecursionError) or raw.lstrip().startswith("{")) and in_desk(project_dir):
            ends = raw[:4096] + "\n" + raw[-4096:]
            agent = re.search(r'"agent_type"\s*:\s*"(exec-desk:[a-z]+)"', ends)
            session = re.search(r'"session_id"\s*:\s*"([A-Za-z0-9_-]{1,80})"', ends)
            known = {"agent_type": agent and agent.group(1), "session_id": session and session.group(1)}
            why = "this call's input is nested too deeply to check" if isinstance(err, RecursionError) else "this call's input could not be parsed"
            print(json.dumps(_unjudged(_strict(known, project_dir), why)))
        return 0
    if not isinstance(payload, dict):
        return 0
    project_dir = os.environ.get("CLAUDE_PROJECT_DIR") or payload.get("cwd") or os.getcwd()
    try:   # a shorter deadline only, for tests: nothing in the environment can lengthen or switch off the watchdog
        deadline = float(os.environ.get("EXEC_DESK_GUARD_DEADLINE") or DEADLINE)
    except ValueError:
        deadline = DEADLINE
    if not (math.isfinite(deadline) and 0 < deadline <= DEADLINE):
        deadline = DEADLINE
    try:
        _timer(deadline)
        try:
            out = decide(payload, project_dir, datetime.date.today().isoformat())
        except Exception as err:  # a guard that crashes must neither take the session down nor wave the call through
            print("exec-desk guard error: %s" % err, file=sys.stderr)
            _timer(min(1.5, deadline / 4))
            try:
                out = on_error(payload, err) if in_desk(project_dir) else None
                if in_desk(project_dir) and _strict(payload, project_dir):   # a routine run has nobody to answer
                    out = _unjudged(True, "the guard failed (%s) on a call in a desk agent's or routine run's session" % err)
            except Exception as again:
                print("exec-desk guard error: %s" % again, file=sys.stderr)
                out = _unjudged(_strict(payload, project_dir), "the guard failed (%s) and could not judge the call" % err)
        _timer(0)
    except GuardTimeout:
        _timer(0)
        out = _unjudged(_strict(payload, project_dir), "the guard could not judge this call in %g s" % deadline) \
            if in_desk(project_dir) else None
    if out:
        print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
