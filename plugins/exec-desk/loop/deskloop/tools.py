"""The tools a loop can call: each one a name, a description, a JSON schema and a function.

The registry checks arguments against the schema before anything runs, asks the gate (the desk's guard) about every
call, and turns every outcome, including a refusal or an exception, into a `tool_result` block the model can read.
A tool never raises into the loop.

The file tools work inside one project directory: once the gate has allowed a call, a path that leads outside the
project, by `..`, an absolute path or a link, is refused, and grep skips any file that is not a regular file inside
it. The shell is not confined this way: a command runs as the person running the loop, with what they can read. That
is why the gate asks before any command it has no rule for, and why the shell gets an environment without the API
key or other credentials (`clean_environment`).
"""
import json, os, re, stat, subprocess, sys

# What the shell keeps of the loop's environment. Everything else, the API key and any other credential the person
# has exported among it, is not passed to a command the model writes. (A command the person approves runs as them
# and could still read the loop's own environment from /proc; that is what the question is for.)
KEEP = {"PATH", "HOME", "USER", "LOGNAME", "SHELL", "LANG", "TERM", "TMPDIR", "TZ", "PWD", "COLUMNS", "LINES"}


def clean_environment(root):
    env = {k: v for k, v in os.environ.items() if k in KEEP or k.startswith("LC_")}
    env["CLAUDE_PROJECT_DIR"] = root
    return env

OUTPUT_LIMIT = 30_000   # characters of one result the model sees; the rest is cut with a note
TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "object": dict, "array": list}

HERE = os.path.dirname(os.path.abspath(__file__))
PLUGIN = os.path.dirname(os.path.dirname(HERE))
SCRIPTS = os.path.join(PLUGIN, "skills", "exec-desk", "scripts")


class Problem(Exception):
    """A call that cannot run as asked; the message goes back to the model as the tool's error."""


class Tool:
    def __init__(self, name, description, schema, run, reads_only=True, guard_name=None, guard_input=None):
        self.name, self.description, self.schema, self.run, self.reads_only = name, description, schema, run, reads_only
        self.guard_name = guard_name or name                      # the tool name the guard knows, such as Bash or Write
        self.guard_input = guard_input or (lambda arguments: arguments)

    def spec(self):
        return {"name": self.name, "description": self.description, "input_schema": self.schema}


def check(arguments, schema, where="input"):
    """Problems with arguments against the subset of JSON Schema the tools use; an empty list when they fit."""
    found = []
    if schema.get("type") and not isinstance(arguments, TYPES[schema["type"]]) or (schema.get("type") in ("integer", "number") and isinstance(arguments, bool)):
        return ["%s must be %s" % (where, schema["type"])]
    if schema.get("type") == "object":
        properties = schema.get("properties", {})
        for key in schema.get("required", []):
            if key not in arguments:
                found.append("%s is missing %s" % (where, key))
        for key, value in arguments.items():
            if key not in properties:
                if schema.get("additionalProperties") is False:
                    found.append("%s has an unknown field %s" % (where, key))
                continue
            found += check(value, properties[key], key)
    else:
        if "enum" in schema and arguments not in schema["enum"]:
            found.append("%s must be one of %s" % (where, ", ".join(map(str, schema["enum"]))))
        if isinstance(arguments, (int, float)) and not isinstance(arguments, bool):
            if "minimum" in schema and arguments < schema["minimum"] or "maximum" in schema and arguments > schema["maximum"]:
                found.append("%s is out of range" % where)
        if isinstance(arguments, str) and "maxLength" in schema and len(arguments) > schema["maxLength"]:
            found.append("%s is longer than %d characters" % (where, schema["maxLength"]))
    return found


def clip(text):
    if len(text) <= OUTPUT_LIMIT:
        return text
    return text[:OUTPUT_LIMIT] + "\n[cut: %d more characters]" % (len(text) - OUTPUT_LIMIT)


class Registry:
    """The tools of one loop. `call` runs a tool_use block and returns its tool_result block."""

    def __init__(self, tools, gate=None, events=None):
        self.tools = {t.name: t for t in tools}
        self.gate, self.events = gate, events or (lambda kind, data: None)

    def specs(self):
        return [t.spec() for t in self.tools.values()]

    def call(self, block):
        ident, name, arguments = block.get("id"), block.get("name"), block.get("input")
        result = lambda content, error=False: {"type": "tool_result", "tool_use_id": ident, "content": content, "is_error": error}
        tool = self.tools.get(name)
        if tool is None:
            self.events("tool_unknown", {"tool": name})
            return result("There is no tool called %s. The tools are: %s." % (name, ", ".join(self.tools)), True)
        problems = check(arguments, tool.schema)
        if problems:
            self.events("tool_invalid", {"tool": name, "problems": problems})
            return result("The arguments do not fit the tool's schema: %s." % "; ".join(problems), True)
        if self.gate:
            try:
                verdict, reason = self.gate.check(tool.guard_name, tool.guard_input(arguments), reads=tool.reads_only)
            except Exception as error:   # a guard that fails refuses; it never lets the call through or ends the run
                verdict, reason = "deny", "the guard failed: %s: %s" % (type(error).__name__, error)
            if verdict != "allow":
                self.events("tool_refused", {"tool": name, "verdict": verdict, "reason": reason})
                return result("Refused by the desk's guard (%s): %s" % (verdict, reason), True)
        try:
            output = tool.run(**arguments)
        except Problem as problem:
            self.events("tool_failed", {"tool": name, "error": str(problem)})
            return result(str(problem), True)
        except Exception as error:   # a broken tool must not end the run; the model reads what went wrong
            self.events("tool_failed", {"tool": name, "error": "%s: %s" % (type(error).__name__, error)})
            return result("The tool failed: %s: %s" % (type(error).__name__, error), True)
        output = output if isinstance(output, str) else json.dumps(output, ensure_ascii=False, indent=1)
        self.events("tool_done", {"tool": name, "characters": len(output)})
        return result(clip(output))


def confined(root, path):
    """The real path of `path` inside `root`, or a Problem: no `..`, absolute path or link leads out."""
    full = os.path.realpath(os.path.join(root, path))
    base = os.path.realpath(root)
    if full != base and not full.startswith(base + os.sep):
        raise Problem("%s is outside the project; tools work only inside %s" % (path, base))
    return full


def project_tools(root, shell=True, writes=False, timeout=120):
    """The built-in tools for one project: reading always; the shell and writing when asked for."""
    def read_file(path, offset=1, limit=2000):
        full = confined(root, path)
        if not os.path.isfile(full) or not stat.S_ISREG(os.stat(full).st_mode):
            raise Problem("%s is not a file" % path)
        with open(full, encoding="utf-8", errors="replace") as fh:
            lines = fh.read().splitlines()
        part = lines[offset - 1:offset - 1 + limit]
        return "\n".join("%6d  %s" % (offset + i, line) for i, line in enumerate(part)) or "(empty)"

    def list_dir(path="."):
        full = confined(root, path)
        if not os.path.isdir(full):
            raise Problem("%s is not a directory" % path)
        return "\n".join(name + ("/" if os.path.isdir(os.path.join(full, name)) else "") for name in sorted(os.listdir(full)))

    def grep(pattern, path=".", limit=200):
        try:
            rx = re.compile(pattern)
        except re.error as error:
            raise Problem("not a regular expression: %s" % error)
        full, hits = confined(root, path), []
        for folder, dirs, files in os.walk(full):
            dirs[:] = sorted(d for d in dirs if d not in (".git", "node_modules", "__pycache__", ".runs", "work"))
            for name in sorted(files):
                file = os.path.join(folder, name)
                try:
                    confined(root, os.path.relpath(file, root))          # a link out of the project is not followed
                    if not stat.S_ISREG(os.stat(file).st_mode):          # nor a pipe or a device, which could hang
                        continue
                except (Problem, OSError):
                    continue
                try:
                    with open(file, encoding="utf-8") as fh:
                        for number, line in enumerate(fh, 1):
                            if rx.search(line):
                                hits.append("%s:%d: %s" % (os.path.relpath(file, root), number, line.rstrip()[:300]))
                                if len(hits) >= limit:
                                    return "\n".join(hits) + "\n[stopped at %d matches]" % limit
                except (UnicodeDecodeError, OSError):
                    continue
        return "\n".join(hits) or "no match"

    def bash(command, timeout_seconds=timeout):
        try:
            done = subprocess.run(["bash", "-c", command], cwd=root, capture_output=True, text=True, timeout=timeout_seconds,
                                  stdin=subprocess.DEVNULL, env=clean_environment(root))
        except subprocess.TimeoutExpired:
            raise Problem("the command did not finish in %d seconds" % timeout_seconds)
        out = done.stdout + (("\n[stderr]\n" + done.stderr) if done.stderr.strip() else "")
        return "exit %d\n%s" % (done.returncode, out)

    def write_file(path, content):
        full = confined(root, path)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "w", encoding="utf-8") as fh:
            fh.write(content)
        return "wrote %d characters to %s" % (len(content), path)

    rel = lambda arguments: dict(arguments, file_path=os.path.join(root, arguments.get("path", "")))
    tools = [
        Tool("read_file", "Read a text file in the project, with line numbers.",
             {"type": "object", "properties": {"path": {"type": "string"}, "offset": {"type": "integer", "minimum": 1},
                                               "limit": {"type": "integer", "minimum": 1, "maximum": 5000}},
              "required": ["path"], "additionalProperties": False}, read_file, guard_name="Read", guard_input=rel),
        Tool("list_dir", "List a directory in the project.",
             {"type": "object", "properties": {"path": {"type": "string"}}, "additionalProperties": False}, list_dir,
             guard_name="LS"),
        Tool("grep", "Search the project's text files for a regular expression; returns file:line: text.",
             {"type": "object", "properties": {"pattern": {"type": "string"}, "path": {"type": "string"},
                                               "limit": {"type": "integer", "minimum": 1, "maximum": 1000}},
              "required": ["pattern"], "additionalProperties": False}, grep, guard_name="Grep"),
    ]
    if shell:
        # The scripts' folder is written out in full, not passed as a variable: the guard then reads exactly the text
        # the shell runs, and cannot be told one path while the shell resolves another.
        tools.append(Tool("bash", "Run one shell command in the project directory and return its exit code and output. "
                          "The desk's scripts are in %s (finance.py for any arithmetic, decisions.py, inbox.py, "
                          "memory.py); call them with python3 and that full path. The desk's guard checks every command "
                          "first." % SCRIPTS,
                          {"type": "object", "properties": {"command": {"type": "string", "maxLength": 20000},
                                                            "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 600}},
                           "required": ["command"], "additionalProperties": False},
                          bash, reads_only=False, guard_name="Bash", guard_input=lambda a: {"command": a["command"]}))
    if writes:
        tools.append(Tool("write_file", "Write a text file in the project, replacing it if it exists.",
                          {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                           "required": ["path", "content"], "additionalProperties": False},
                          write_file, reads_only=False, guard_name="Write", guard_input=rel))
    return tools


def desk_tools(root):
    """The desk's state, read-only, from the same functions the MCP server serves."""
    sys.path.insert(0, SCRIPTS)
    sys.path.insert(0, os.path.join(PLUGIN, "hooks"))
    import desk_mcp

    def runner(name):
        def run(**arguments):
            try:
                return desk_mcp.call({"name": name, "arguments": arguments}, project=root)
            except desk_mcp.Refused as refusal:
                raise Problem(str(refusal))
        return run

    import guard   # the guard knows the desk's server by the name the plugin gives it; the loop uses the same name
    return [Tool(name, text, spec, runner(name), guard_name=guard.DESK_MCP + name)
            for name, (_, text, spec) in desk_mcp.TOOLS.items()]
