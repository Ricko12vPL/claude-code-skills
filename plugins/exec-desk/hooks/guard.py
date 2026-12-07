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

For the desk's own agents, which advise and do not act:
3. They never run an irreversible action, covered or not.
4. Their file tools write only under .exec/ and their memory directory, never to the guard's
   configuration or the log.
5. Their shell is an allowlist: the desk's own scripts and read-only commands, no redirection.

This is a seat belt, not a sandbox. It recognises commands by pattern; see SECURITY.md.
"""
import datetime, json, os, re, shlex, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PLUGIN_ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PLUGIN_ROOT, "skills", "exec-desk", "scripts"))
import decisions, trace  # noqa: E402

GIT = r"\bgit(?:\s+(?:-[cC]\s+\S+|-\S+))*\s+"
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
AGENT = re.compile(r"exec-desk:(desk|ceo|coo|cfo|cto|board)")   # plugin agents report the plugin-scoped name
AUTHORISES = re.compile(r"\bdecisions\.py\b.*\sadd\s.*--covers\b", re.S)
CONTROL_FILE = re.compile(r"\bdecisions\.jsonl\b|\.exec\b.*\bconfig\.json\b|\bconfig\.json\b.*\.exec\b", re.S)
CONTROL_NAME = re.compile(r"\bdecisions\.jsonl\b|\bconfig\.json\b")
PATH_OPTIONS = ("--out", "--trace", "--log")   # options of the desk's scripts that name a file to write
DESK_SCRIPTS = ("skills/exec-desk/scripts/finance.py", "skills/exec-desk/scripts/decisions.py",
                "skills/exec-desk/scripts/memo.py", "skills/exec-desk/scripts/trace.py",
                "skills/exec-desk/scripts/profile_project.py", "scripts/install_launcher.py")
READ_ONLY = {"ls", "cat", "head", "tail", "wc", "grep", "egrep", "rg", "find", "date", "pwd", "echo", "sort", "uniq",
             "cut", "tr", "jq", "du", "stat", "file", "tree", "cd", "test", "true", "basename", "dirname", "realpath",
             "which", "nl", "column", "diff", "cmp", "comm"}
GIT_READ = {"log", "status", "diff", "show", "shortlog", "rev-parse", "rev-list", "ls-files", "blame", "describe",
            "cat-file", "grep"}
GIT_LIST = {"branch": {"--show-current", "-a", "-r", "-v", "-vv", "--list"}, "tag": {"-l", "--list"}, "remote": {"-v"}}
OPERATORS = {"&&", "||", ";", "|"}
WRITES_FILES = {"sort": ("-o", "--output"), "tree": ("-o",), "git": ("--output",)}   # options that make a reader write


def role_of(agent_type):
    match = AGENT.fullmatch(str(agent_type or ""))
    return match.group(1) if match else None


def classify(tool_name, tool_input, extra_rules=()):
    """Which irreversible kinds does this tool call fall under? [] for everything else."""
    kinds = []
    if tool_name == "Bash" and isinstance(tool_input, dict) and isinstance(tool_input.get("command"), str):
        command = tool_input["command"].replace("\\\r\n", " ").replace("\\\n", " ")
        if desk_script_call(command):
            pass   # one call to a desk script: its arguments are text to record, not commands to run
        elif len(command) > SCAN_LIMIT:
            kinds.append("other")   # too long to scan: treat as irreversible rather than wave it through
        else:
            for kind, pattern in RULES:
                if kind not in kinds and pattern.search(command):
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


def verdict(tool_name, tool_input, rows, today, extra_rules=()):
    kinds = classify(tool_name, tool_input, extra_rules)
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
        with open(path, encoding="utf-8") as fh:
            config = json.load(fh)
        return (config, True) if isinstance(config, dict) else ({}, False)
    except (OSError, ValueError):
        return {}, False


def read_config(project_dir):
    return load_config(project_dir)[0]


def _tokens(command):
    lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    return list(lexer)


def desk_script_call(command, cwd=None):
    """The desk script this command runs, when the whole command is one plain call to it; otherwise None."""
    if "\n" in command or "`" in command or "$(" in command or len(command) > SCAN_LIMIT:
        return None
    try:
        tokens = _tokens(command)
    except ValueError:
        return None
    if len(tokens) < 2 or tokens[0] not in ("python3", "python") or any(t and set(t) <= set("();<>|&") for t in tokens):
        return None
    script = resolve(tokens[1], cwd or os.getcwd())
    for rel in DESK_SCRIPTS:
        if script == os.path.realpath(os.path.join(PLUGIN_ROOT, rel)):
            return os.path.basename(rel)
    return None


def read_log(project_dir):
    """Rows of the decision log and whether its hash chain verified. A broken log covers nothing."""
    try:
        events = decisions.load(os.path.join(project_dir, ".exec", "decisions.jsonl"))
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
    return any(path.startswith(os.path.realpath(root) + os.sep) for root in roots)


def control_reason(tool, tool_input, cwd, project_dir):
    """Does this call change who is authorised, or the guard itself? Returns why, or None."""
    if not isinstance(tool_input, dict):
        return None
    if tool == "Bash" and isinstance(tool_input.get("command"), str):
        command = tool_input["command"]
        if AUTHORISES.search(command):
            return "it records a decision that authorises irreversible actions"
        in_desk = (resolve(".", cwd) + os.sep).startswith(os.path.realpath(os.path.join(project_dir, ".exec")) + os.sep)
        if CONTROL_FILE.search(command) or (in_desk and CONTROL_NAME.search(command)):
            return "it touches the guard's configuration or the decision log directly"
    if tool in WRITERS:
        target = tool_input.get("file_path") or tool_input.get("notebook_path")
        if target:
            path = resolve(target, cwd)
            if path == os.path.realpath(os.path.join(project_dir, ".exec", "decisions.jsonl")):
                return "it writes the decision log directly instead of through decisions.py"
            if path == os.path.realpath(os.path.join(project_dir, ".exec", "config.json")):
                return "it creates or changes the guard's configuration"
    return None


def _git_read_only(args):
    while args and args[0].startswith("-"):
        args = args[2:] if args[0] in ("-C", "-c") else args[1:]
    if not args:
        return False
    if args[0] in GIT_READ:
        return True
    return args[0] in GIT_LIST and all(a in GIT_LIST[args[0]] for a in args[1:])


def agent_shell_problem(command, cwd, extra_prefixes=(), project_dir=None):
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
    for segment in segments:
        while segment and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", segment[0]):
            segment = segment[1:]
        if not segment:
            continue
        name = segment[0]
        if any(segment[:len(p)] == p for p in prefixes):
            continue
        if any(arg.startswith(WRITES_FILES.get(name, ())) for arg in segment[1:] if name in WRITES_FILES):
            return "%s writing a file" % name
        if name == "uniq" and any(not arg.startswith("-") for arg in segment[1:]):
            return "uniq with file arguments"
        if name in ("python3", "python"):
            script = resolve(segment[1], cwd) if len(segment) > 1 else ""
            if script not in {os.path.realpath(os.path.join(PLUGIN_ROOT, rel)) for rel in DESK_SCRIPTS}:
                return "python outside the desk's own scripts"
            desk_root = os.path.realpath(os.path.join(project_dir or cwd, ".exec")) + os.sep
            for i, arg in enumerate(segment[2:], 2):
                option, _, inline = arg.partition("=")
                if option == "--dir":
                    return "a desk script pointed at another directory"
                if option in PATH_OPTIONS:
                    value = inline if "=" in arg else (segment[i + 1] if i + 1 < len(segment) else "")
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
    try:
        trace.append(os.path.join(project_dir, ".exec", "trace.jsonl"), "guard", session=payload.get("session_id"), data=data)
    except OSError:
        pass   # the trace is a diagnostic; failing to write it must not change the decision


def decide(payload, project_dir, today):
    """The hook output for this tool call, or None to let the normal permission flow run."""
    if not os.path.isdir(os.path.join(project_dir, ".exec")):
        return None
    config, config_ok = load_config(project_dir)
    tool, tool_input = payload.get("tool_name"), payload.get("tool_input")
    cwd = payload.get("cwd") if isinstance(payload.get("cwd"), str) else project_dir
    extra = config.get("extra_rules") if isinstance(config.get("extra_rules"), list) else []
    mode = config.get("guard") if config.get("guard") in MODES else "ask"
    kinds = classify(tool, tool_input, extra)
    broken = None if config_ok else ("exec-desk guard: .exec/config.json cannot be read, so its mode and project rules are "
                                     "unknown. Fix or remove the file; until then this call needs your confirmation.")
    control = control_reason(tool, tool_input, cwd, project_dir)
    role = role_of(payload.get("agent_type"))
    if role:
        if tool in WRITERS and isinstance(tool_input, dict):
            target = tool_input.get("file_path") or tool_input.get("notebook_path")
            if target and not inside_desk(resolve(target, cwd), project_dir):
                return _decision("deny", "exec-desk agents write only under .exec/ and their memory directory. "
                                         "Put the proposal in your answer and let the operator apply it.")
            if control:
                return _decision("deny", "exec-desk agents do not edit the guard's configuration or the decision log; "
                                         "decisions go through decisions.py and the configuration is the operator's.")
        if kinds:
            return _decision("deny", "exec-desk agents advise and never run irreversible actions (%s). "
                                     "Name the action in your answer; the operator runs it." % ", ".join(kinds))
        if tool == "Bash":
            allowed = config.get("agent_commands") if isinstance(config.get("agent_commands"), list) else []
            problem = agent_shell_problem(tool_input.get("command") if isinstance(tool_input, dict) else None, cwd, allowed, project_dir)
            if problem:
                return _decision("deny", "exec-desk agents may run only the desk's own scripts and read-only commands "
                                         "(ls, cat, grep, find, git log and the like), on one line, without redirection. "
                                         "Refused: %s. Say what you need; the operator can run it or allow it under "
                                         "agent_commands in .exec/config.json." % problem)
    if mode == "off":
        return None
    if control:
        _trace(project_dir, payload, {"action": "hold", "mode": mode, "kinds": ["desk-control"], "uncovered": ["desk-control"], "decisions": []})
        return _decision("ask", "exec-desk guard: %s. Confirm only if you asked for this." % control)
    if broken and str(tool).startswith("mcp__"):
        return _decision("ask", broken)   # project rules for connector tools live in the file that cannot be read
    if not kinds:
        return None
    rows, log_ok = read_log(project_dir)
    v = verdict(tool, tool_input, rows, today, extra)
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
    if role_of(payload.get("agent_type")) and (tool == "Bash" or tool in WRITERS):
        return _decision("deny", "exec-desk guard failed (%s); desk agents are refused until it works." % error)
    try:
        risky = bool(classify(tool, tool_input)) or bool(control_reason(tool, tool_input, os.getcwd(), os.getcwd()))
    except Exception:
        risky = True
    if risky:
        return _decision("ask", "exec-desk guard failed (%s) on a call that looks irreversible; confirm it yourself." % error)
    return None


def main():
    try:
        payload = json.load(sys.stdin)
    except ValueError:
        return 0
    if not isinstance(payload, dict):
        return 0
    project_dir = os.environ.get("CLAUDE_PROJECT_DIR") or payload.get("cwd") or os.getcwd()
    try:
        out = decide(payload, project_dir, datetime.date.today().isoformat())
    except Exception as err:  # a guard that crashes must neither take the session down nor wave the call through
        print("exec-desk guard error: %s" % err, file=sys.stderr)
        out = on_error(payload, err) if os.path.isdir(os.path.join(str(project_dir), ".exec")) else None
    if out:
        print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
