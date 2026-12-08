#!/usr/bin/env python3
"""The desk's state as an MCP server: read-only, over stdio, standard library only.

Any MCP client (Claude Code, the Claude app, another agent) can see what the desk holds without running its
scripts: the profile, the decision log, the inbox and the briefs routines wrote. Nothing here writes. Recording a
decision, closing one and resolving an inbox item stay with the scripts and the operator, under the guard.

The project is the nearest directory with a `.exec/` at or above $CLAUDE_PROJECT_DIR (or the working directory).
Messages are JSON-RPC 2.0, one per line (the MCP stdio transport).
"""
import contextlib, datetime, errno, io, json, os, stat, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import decisions, inbox, memory  # noqa: E402

VERSION = "0.4.0"
PROTOCOLS = ("2025-06-18", "2025-03-26", "2024-11-05")
BRIEF_LIMIT = 200_000   # characters of one brief returned at most

INSTRUCTIONS = ("Read-only view of this project's Exec Desk: its profile, decision log, inbox, memory and routine briefs. "
                "Start with desk_status. Nothing here changes the desk: decisions are recorded and inbox items "
                "resolved by the operator, through the desk's own commands.")


class Refused(Exception):
    """A tool call that cannot be answered; its message goes back to the model as a tool error."""


def desk_dir(project=None):
    start = os.path.realpath(project or os.environ.get("CLAUDE_PROJECT_DIR") or os.getcwd())
    here = start
    while True:
        desk = os.path.join(here, ".exec")
        if os.path.islink(desk):   # .exec/ travels with the repository; a link could make it any folder on the machine
            raise Refused("%s is a link. The desk reads only a real .exec/ folder in the project." % desk)
        if os.path.isdir(desk):
            return desk
        if os.path.lexists(desk):   # the project has a .exec that is not a folder: never fall through to a parent's desk
            raise Refused("%s is not a folder. The desk reads only a real .exec/ folder in the project." % desk)
        parent = os.path.dirname(here)
        if parent == here:
            raise Refused("No Exec Desk in %s or above it. Run /exec-desk:init in the project first." % start)
        here = parent


def today():
    return os.environ.get("EXEC_DESK_TODAY") or datetime.date.today().isoformat()


NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)


@contextlib.contextmanager
def own(desk, name):
    """One of the desk's own files, open for reading, and nothing else.

    The file is opened once without following a link (a link committed in .exec/ could point at any file on the
    machine, and this server would read it out to whoever asks) and without blocking (a FIFO would hang the server),
    then checked to be a regular file. The loaders read that open file, never the name again, so the name cannot be
    swapped for a link between the check and the read. A file that does not exist reads as empty."""
    path = os.path.join(desk, name)
    try:
        fd = os.open(path, os.O_RDONLY | NOFOLLOW | getattr(os, "O_NONBLOCK", 0))
    except FileNotFoundError:
        yield io.StringIO("")
        return
    except OSError as error:
        if error.errno in (errno.ELOOP, errno.EMLINK) or os.path.islink(path):
            raise Refused(".exec/%s is a link. The desk reads only its own files." % name)
        raise Refused(".exec/%s cannot be read: %s" % (name, error.strerror))
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise Refused(".exec/%s is not a regular file. The desk reads only its own files." % name)
        handle = os.fdopen(fd, encoding="utf-8", errors="replace")
    except BaseException:
        os.close(fd)
        raise
    with handle:
        yield handle


def read(desk, name, loader):
    with own(desk, name) as fh:
        return loader(fh)


def log_rows(desk):
    try:
        with own(desk, "decisions.jsonl") as fh:
            events = decisions.load(fh)
    except (OSError, ValueError) as error:
        raise Refused("The decision log cannot be read: %s" % error)
    return events, decisions.state(events)


# Windows cannot open a folder as a descriptor, so there the briefs are listed and read by path, each one checked with
# lstat first: a link or other reparse point is never listed or read. A brief or its folder swapped for a link between
# that check and the read is caught after opening: the file opened must be the very file that was checked (the same
# device and file index), or nothing is read. Elsewhere every read goes through the folder's descriptor.
DIR_FD = os.open in os.supports_dir_fd and os.stat in os.supports_dir_fd and os.name != "nt"
REPARSE = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)


def plain(info):
    """A regular file or folder, not a link and not a Windows reparse point (a junction or a symbolic link)."""
    return not stat.S_ISLNK(info.st_mode) and not (getattr(info, "st_file_attributes", 0) & REPARSE)


def briefs_by_path(desk):
    folder = os.path.join(desk, "briefs")
    try:
        if not plain(os.lstat(folder)) or not os.path.isdir(folder):
            return []
        names = os.listdir(folder)
    except OSError:
        return []
    found = []
    for name in names:
        if not name.endswith(".md"):
            continue
        try:
            info = os.lstat(os.path.join(folder, name))
        except OSError:
            continue
        if plain(info) and stat.S_ISREG(info.st_mode):
            found.append((name, info.st_size))
    return found


def briefs_folder(desk):
    """A descriptor for .exec/briefs/, opened without following a link, or None when there is no such folder.
    Listing and reading both go through it, so the folder cannot be swapped for another between the two."""
    try:
        return os.open(os.path.join(desk, "briefs"), os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | NOFOLLOW)
    except OSError:
        return None


def briefs(desk, sizes=False):
    """The briefs, newest first: regular files in .exec/briefs/ itself. A link, a folder or anything else is left out,
    since .exec/ travels with the repository and a link in it could point anywhere on the machine."""
    if not DIR_FD:
        found = briefs_by_path(desk)
        found.sort(reverse=True)
        return found if sizes else [name for name, _ in found]
    folder = briefs_folder(desk)
    if folder is None:
        return []
    found = []
    try:
        for name in os.listdir(folder):
            if not name.endswith(".md"):
                continue
            try:
                info = os.stat(name, dir_fd=folder, follow_symlinks=False)
            except OSError:
                continue
            if stat.S_ISREG(info.st_mode):
                found.append((name, info.st_size))
    finally:
        os.close(folder)
    found.sort(reverse=True)   # named <date>-<routine>.md, so the newest comes first
    return found if sizes else [name for name, _ in found]


def desk_status(desk, args):
    try:
        with own(desk, "profile.json") as fh:
            human = json.load(fh).get("human") or {}
        profile = {"project_type": human.get("project_type"), "stage": human.get("stage"), "confirmed": bool(human.get("confirmed"))}
    except (OSError, ValueError, AttributeError):
        profile = None
    events, rows = log_rows(desk)
    due = [r["id"] for r in rows if r["status"] == "open" and r["review"] <= today()]
    facts = memory_list(desk, {})
    return {"profile": profile,
            "decisions": {"open": sum(r["status"] == "open" for r in rows), "closed": sum(r["status"] == "closed" for r in rows),
                          "due_for_review": due, "log_ok": decisions.verify(events) is None},
            "inbox": inbox.count(read(desk, "inbox.jsonl", inbox.load)),
            "latest_briefs": briefs(desk)[:5],
            "memory": {"keys": len(facts), "conflicts": [r["key"] for r in facts if r["status"] == "conflict"],
                       "due_for_review": [r["key"] for r in facts if r["due"]]}}


def inbox_list(desk, args):
    items = read(desk, "inbox.jsonl", inbox.load)
    status = args.get("status", "open")
    return [i for i in items if status == "all" or (i["status"] == "open") == (status == "open")]


def decisions_list(desk, args):
    status = args.get("status", "open")
    rows = log_rows(desk)[1]
    if status == "due":
        rows = [r for r in rows if r["status"] == "open" and r["review"] <= today()]
    elif status != "all":
        rows = [r for r in rows if r["status"] == status]
    keys = ("id", "date", "title", "owner", "reversible", "confidence", "review", "status", "outcome", "board")
    return [{k: r.get(k) for k in keys} for r in rows]


def decision_get(desk, args):
    for row in log_rows(desk)[1]:
        if row["id"] == args.get("id"):
            return {k: v for k, v in row.items() if k not in ("prev", "hash", "type")}
    raise Refused("No decision %s in the log." % args.get("id"))


def briefs_list(desk, args):
    return [{"name": n, "bytes": size} for n, size in briefs(desk, sizes=True)[:args.get("limit", 20)]]


def brief_read(desk, args):
    names = briefs(desk)
    name = args["name"] if "name" in args else (names[0] if names else None)   # an empty name is not "the newest"
    if name is None:
        raise Refused("No brief has been written yet.")
    if name not in names:   # only a file listed in the briefs folder: no path, no `..`, nothing else under .exec/
        raise Refused("No brief named %r; briefs_list gives the names." % name)
    if not DIR_FD:   # by path; then the file opened must be the one checked
        path = os.path.join(desk, "briefs", name)
        try:
            checked = os.lstat(path)
            if not plain(checked) or not stat.S_ISREG(checked.st_mode) or not plain(os.lstat(os.path.dirname(path))):
                raise Refused("The brief %r is not a regular file in the briefs folder." % name)
            fd = os.open(path, os.O_RDONLY | NOFOLLOW)
        except OSError as error:
            raise Refused("The brief %r cannot be read: %s" % (name, error.strerror))
        opened = os.fstat(fd)
        if (opened.st_dev, opened.st_ino) != (checked.st_dev, checked.st_ino):
            os.close(fd)
            raise Refused("The brief %r changed while it was being opened; nothing was read." % name)
        return read_brief(fd, name)
    folder = briefs_folder(desk)
    if folder is None:
        raise Refused("The briefs folder cannot be opened.")
    try:   # without following a link, and without waiting on a pipe; then it must still be a regular file
        fd = os.open(name, os.O_RDONLY | NOFOLLOW | getattr(os, "O_NONBLOCK", 0), dir_fd=folder)
    except OSError as error:
        raise Refused("The brief %r cannot be read: %s" % (name, error.strerror))
    finally:
        os.close(folder)
    return read_brief(fd, name)


def read_brief(fd, name):
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise Refused("The brief %r is not a regular file." % name)
    with os.fdopen(fd, encoding="utf-8", errors="replace") as fh:
        text = fh.read(BRIEF_LIMIT + 1)
    return {"name": name, "text": text[:BRIEF_LIMIT], "truncated": len(text) > BRIEF_LIMIT}


def memory_list(desk, args):
    held = memory.state(read(desk, "memory.jsonl", memory.load))
    rows = [memory.row(key, facts, today()) for key, facts in sorted(held.items()) if key.startswith(args.get("key_prefix", ""))]
    kind = args.get("filter", "all")
    return [r for r in rows if kind == "all" or (kind == "conflicts" and r["status"] == "conflict") or (kind == "due" and r["due"])]


def schema(properties=None, required=()):
    return {"type": "object", "properties": properties or {}, "required": list(required), "additionalProperties": False}


TOOLS = {
    "desk_status": (desk_status, "The desk at a glance: profile, open and closed decisions, which are due for review, "
                    "whether the log's hash chain holds, open inbox items by kind, and the newest briefs.", schema()),
    "inbox_list": (inbox_list, "Inbox items routines and agents filed for the operator. Only the operator resolves them.",
                   schema({"status": {"type": "string", "enum": ["open", "resolved", "all"], "default": "open"}})),
    "decisions_list": (decisions_list, "Decisions in the log, one row each. `due` lists open decisions whose review date has come.",
                       schema({"status": {"type": "string", "enum": ["open", "closed", "due", "all"], "default": "open"}})),
    "decision_get": (decision_get, "One decision in full: what was decided, the expected outcome, each role's position, "
                     "the board's verdict, any dissent, and the outcome once closed.",
                     schema({"id": {"type": "string", "pattern": "^D-[0-9]{4,}$"}}, ["id"])),
    "briefs_list": (briefs_list, "Briefs routines wrote under .exec/briefs/, newest first.",
                    schema({"limit": {"type": "integer", "minimum": 1, "maximum": 200, "default": 20}})),
    "memory_list": (memory_list, "What the desk remembers: each fact with its source, the date it was learnt and when to "
                    "check it again. A key whose facts contradict each other is a conflict; both are shown until the operator settles it.",
                    schema({"filter": {"type": "string", "enum": ["all", "conflicts", "due"], "default": "all"},
                            "key_prefix": {"type": "string"}})),
    "brief_read": (brief_read, "The text of one brief by its name from briefs_list; without a name, the newest.",
                   schema({"name": {"type": "string"}})),
}


def check(arguments, spec):
    """Enough of JSON Schema for these tools: known keys, required keys, types, enums, bounds, patterns."""
    import re
    if not isinstance(arguments, dict):
        raise Refused("arguments must be an object")
    for key in spec["required"]:
        if key not in arguments:
            raise Refused("missing argument: " + key)
    for key, value in arguments.items():
        rule = spec["properties"].get(key)
        if rule is None:
            raise Refused("unknown argument: " + key)
        kind = {"string": str, "integer": int}[rule["type"]]
        if not isinstance(value, kind) or isinstance(value, bool):
            raise Refused("%s must be a %s" % (key, rule["type"]))
        if "enum" in rule and value not in rule["enum"]:
            raise Refused("%s must be one of %s" % (key, ", ".join(rule["enum"])))
        if not rule.get("minimum", value) <= value <= rule.get("maximum", value):
            raise Refused("%s is out of range" % key)
        if "pattern" in rule and not re.match(rule["pattern"], value):
            raise Refused("%s is not in the expected form" % key)


def call(params, project=None):
    name = params.get("name")
    if name not in TOOLS:
        raise Refused("No tool named %r." % name)
    run, _, spec = TOOLS[name]
    arguments = params.get("arguments") or {}
    check(arguments, spec)
    return run(desk_dir(project), arguments)


def tool_result(params):
    try:
        data = call(params)
    except Refused as refusal:
        return {"content": [{"type": "text", "text": str(refusal)}], "isError": True}
    text = json.dumps(data, ensure_ascii=False, indent=2)
    result = {"content": [{"type": "text", "text": text}], "isError": False}
    if isinstance(data, dict):
        result["structuredContent"] = data
    return result


def answer(message):
    """The reply to one message, or None for a notification."""
    method, params, ident = message.get("method"), message.get("params") or {}, message.get("id")
    if "id" not in message:
        return None   # notifications/initialized and the like need no reply
    if not isinstance(params, dict):
        return {"jsonrpc": "2.0", "id": ident, "error": {"code": -32602, "message": "Invalid params: params must be an object"}}
    if method == "initialize":
        asked = params.get("protocolVersion")
        result = {"protocolVersion": asked if asked in PROTOCOLS else PROTOCOLS[0], "capabilities": {"tools": {}},
                  "serverInfo": {"name": "exec-desk", "version": VERSION}, "instructions": INSTRUCTIONS}
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {"tools": [{"name": name, "description": text, "inputSchema": spec,
                             "annotations": {"readOnlyHint": True, "destructiveHint": False, "openWorldHint": False}}
                            for name, (_, text, spec) in TOOLS.items()]}
    elif method == "tools/call":
        result = tool_result(params)
    else:
        return {"jsonrpc": "2.0", "id": ident, "error": {"code": -32601, "message": "Method not found: %s" % method}}
    return {"jsonrpc": "2.0", "id": ident, "result": result}


def main(stdin=sys.stdin, stdout=sys.stdout):
    for line in stdin:
        if not line.strip():
            continue
        try:
            message = json.loads(line)
        except ValueError:
            reply = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}
        else:
            reply = None if isinstance(message, dict) else {"jsonrpc": "2.0", "id": None,
                                                            "error": {"code": -32600, "message": "Invalid Request: not an object"}}
        if reply is not None:
            stdout.write(json.dumps(reply) + "\n")
            stdout.flush()
            continue
        try:
            reply = answer(message)
        except Exception as error:   # one bad request must not end the server the client relies on
            reply = {"jsonrpc": "2.0", "id": message.get("id"), "error": {"code": -32603, "message": "Internal error: %s" % error}}
        if reply is not None:
            stdout.write(json.dumps(reply, ensure_ascii=False) + "\n")
            stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
