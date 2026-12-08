#!/usr/bin/env python3
"""Routines: what the desk does on its own, and when. Kept in .exec/routines.json.

A routine is a schedule plus a task. This script keeps the list and writes the prompt for each one;
the schedule itself is run by Claude Code (a cloud scheduled task, a desktop scheduled task, or /loop
inside one session). /exec-desk:routines creates and updates those from `plan`.

  python3 routines.py init --timezone Europe/Warsaw      the built-in routines, once
  python3 routines.py list
  python3 routines.py add --id churn-watch --title "Churn watch" --cron "17 8 * * 1" --prompt "..."
  python3 routines.py set --id morning-brief --cron "5 6 * * 1-5" --enabled yes
  python3 routines.py remove --id weekly-review
  python3 routines.py timezone Europe/Warsaw
  python3 routines.py prompt --id morning-brief          the text a scheduled task is given
  python3 routines.py plan                               every enabled routine, ready to schedule
  python3 routines.py begin --id morning-brief           first step of a run; `end` is the last

Standard library only.
"""
import argparse, datetime, hashlib, json, os, re, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import trace  # noqa: E402

PLUGIN_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
PLAYBOOKS = os.path.join(os.path.dirname(HERE), "references", "routines")
EMBEDDED = os.path.join(".claude", "skills", "exec-desk")
WHERE = ("cloud", "desktop", "session")
MARK = "[exec-desk routine: %s]"
ID = re.compile(r"[a-z][a-z0-9-]{1,39}")
SESSION = re.compile(r"[A-Za-z0-9_-]{1,80}")
ZONE = re.compile(r"[A-Za-z][A-Za-z0-9_+-]*(/[A-Za-z0-9_+-]+){0,2}")
FIELD = re.compile(r"[0-9*/,-]+")
DEFAULTS = [
    {"id": "review-due", "title": "Decisions due for review", "cron": "23 7 * * *", "playbook": "review-due"},
    {"id": "morning-brief", "title": "Morning brief", "cron": "37 7 * * 1-5", "playbook": "morning-brief"},
    {"id": "weekly-review", "title": "Weekly operating review", "cron": "41 15 * * 5", "playbook": "weekly-review"},
    {"id": "finance-review", "title": "Monthly finance review", "cron": "13 9 1 * *", "playbook": "finance-review"},
    # proposes new routines and skills, so the operator switches it on
    {"id": "automation-scout", "title": "Work worth automating", "cron": "29 16 * * 5", "playbook": "automation-scout", "enabled": False},
]


class Refused(Exception):
    pass


def cron_problem(cron, where):
    """Why this schedule cannot be used, or None. Cloud and desktop tasks run at most once an hour."""
    fields = str(cron).split()
    if len(fields) != 5 or not all(FIELD.fullmatch(f) for f in fields):
        return "the schedule must be five cron fields of digits and * / , - (minute hour day month weekday)"
    if where != "session" and not fields[0].isdigit():
        return "a %s routine runs at most once an hour: the minute field must be one number" % where
    return None


def problem(routine):
    if not isinstance(routine, dict) or not ID.fullmatch(str(routine.get("id", ""))):
        return "the id must be 2 to 40 lowercase letters, digits or hyphens, starting with a letter"
    title = routine.get("title")
    if not isinstance(title, str) or not title.strip() or "\n" in title or len(title) > 80:
        return "the title must be one line of at most 80 characters"
    if routine.get("where") not in WHERE:
        return "where must be one of " + ", ".join(WHERE)
    playbook, prompt = routine.get("playbook"), routine.get("prompt")
    if bool(playbook) == bool(prompt):
        return "a routine has either a playbook or a prompt"
    if playbook and not (ID.fullmatch(str(playbook)) and os.path.exists(os.path.join(PLAYBOOKS, playbook + ".md"))):
        return "there is no playbook called %s" % playbook
    if prompt and (not isinstance(prompt, str) or len(prompt) > 4000):
        return "the prompt must be text of at most 4000 characters"
    return cron_problem(routine.get("cron"), routine["where"])


def load(path):
    if not os.path.exists(path):
        return {"version": 1, "timezone": "UTC", "routines": []}
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError) as err:
        raise Refused("%s cannot be read (%s); fix or remove it" % (path, err))
    if not isinstance(data, dict) or not isinstance(data.get("routines"), list):
        raise Refused("%s is not a routines file; fix or remove it" % path)
    data.setdefault("timezone", "UTC")
    return data


def save(path, data):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    os.replace(tmp, path)


def find(data, routine_id):
    for routine in data["routines"]:
        if isinstance(routine, dict) and routine.get("id") == routine_id:
            return routine
    raise Refused("there is no routine called %s" % routine_id)


def checked(routine):
    why = problem(routine)
    if why:
        raise Refused(why)
    return routine


def desk_root(project_dir, given=None):
    """Where a run finds the desk, relative to the project, or None when it is not in the repository."""
    if given:
        return given.rstrip("/")
    if os.path.exists(os.path.join(project_dir, EMBEDDED, ".claude-plugin", "plugin.json")):
        return EMBEDDED.replace(os.sep, "/")
    inside = os.path.relpath(PLUGIN_ROOT, project_dir)
    return None if inside.startswith("..") or os.path.isabs(inside) else inside.replace(os.sep, "/")


def render(routine, root):
    """The whole text a scheduled task is given. It starts with a marker the prompt hook recognises."""
    rid = routine["id"]
    if root:
        refs, scripts = root + "/skills/exec-desk/references", root + "/skills/exec-desk/scripts"
        where = "Exec Desk is in this repository at `%s`." % root
    else:
        refs, scripts = "<the exec-desk skill's references directory>", "<the exec-desk skill's scripts directory>"
        where = ("Exec Desk is not in this repository. Load the exec-desk skill of the exec-desk plugin and use its "
                 "references and scripts directories wherever a path below names them. If the plugin is not available, "
                 "say so in one line and stop.")
    lines = [MARK % rid,
             'You are running the Exec Desk routine "%s" for this repository. Nobody is here to answer questions: '
             "take the most reasonable reading, say which one you took, and never wait for a reply." % routine["title"], "",
             where, "",
             "1. Run `python3 %s/routines.py begin --id %s`." % (scripts, rid),
             "2. Read `%s/routines/_shared.md` and follow it throughout. It says what a routine may and may not do." % refs]
    if routine.get("playbook"):
        lines.append("3. Read `%s/routines/%s.md` and carry it out." % (refs, routine["playbook"]))
    else:
        lines += ["3. Carry out the task the operator wrote for this routine, within the rules of step 2:", "",
                  "<operator-task>", routine["prompt"].strip(), "</operator-task>", ""]
    lines += ["4. Run `python3 %s/routines.py end --id %s`." % (scripts, rid),
              "5. Finish with the short final message `_shared.md` describes: it is what the operator is notified with."]
    return "\n".join(lines) + "\n"


def plan(data, project_dir, given_root=None):
    root, rows = desk_root(project_dir, given_root), []
    repository = os.path.basename(os.path.realpath(project_dir))   # two projects both have a "Morning brief"
    for routine in data["routines"]:
        if problem(routine) or not routine.get("enabled", True):
            continue
        warning = None
        if routine["where"] == "cloud" and not root:
            warning = ("a cloud run sees only the repository: embed the desk with /exec-desk:embed, or turn the exec-desk "
                       "plugin on for your Claude account")
        cron = routine["cron"] if routine["where"] == "session" else "CRON_TZ=%s %s" % (data["timezone"], routine["cron"])
        rows.append({"id": routine["id"], "repository": repository, "name": "Exec Desk: %s (%s)" % (routine["title"], repository),
                     "where": routine["where"], "cron": cron,
                     "embedded": bool(root), "warning": warning, "prompt": render(routine, root)})
    return rows


def session_of(given):
    value = given or os.environ.get("CLAUDE_CODE_SESSION_ID") or os.environ.get("CLAUDE_SESSION_ID") or None
    if value is not None and not SESSION.fullmatch(value):
        raise Refused("the session id may hold only letters, digits, hyphens and underscores")
    return value


def shadow_marker(project_dir, session):
    """A second copy of a run marker, outside the project, so deleting the first does not unmark the session."""
    key = hashlib.sha256(os.path.realpath(project_dir).encode("utf-8")).hexdigest()[:16]
    return os.path.join(tempfile.gettempdir(), "exec-desk-run-%s-%s.json" % (key, session or "unknown"))


def read_small(path, limit=1 << 20):
    """A small regular file's text. Refuses a pipe, a device or a folder (opened without blocking, so a pipe cannot
    hang the caller) and anything over `limit` bytes, since `.exec/` travels with the repository and a link in it
    could point at /dev/zero; a read done in C would hold up the guard's deadline until it ended."""
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0))
    try:
        import stat
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError("not a regular file: %s" % path)
        chunks, size = [], 0
        while size <= limit:
            chunk = os.read(fd, limit + 1 - size)
            if not chunk:
                break
            chunks.append(chunk)
            size += len(chunk)
        if size > limit:
            raise ValueError("over %d bytes: %s" % (limit, path))
        return b"".join(chunks).decode("utf-8")
    finally:
        os.close(fd)


def marker_paths(project_dir, session):
    return [os.path.join(project_dir, ".exec", ".runs", (session or "unknown") + ".json"), shadow_marker(project_dir, session)]


def read_marker(project_dir, session):
    """The marker for this session, the more recent of the copies that can be read; None only when there is no copy at all.

    A copy that exists and cannot be read still marks the session: a write cut short must not unmark a run.
    """
    found, damaged = [], False
    for path in marker_paths(project_dir, session):
        try:
            marker = json.loads(read_small(path))
            if isinstance(marker, dict):
                found.append(marker)
            else:
                damaged = True
        except (FileNotFoundError, NotADirectoryError):
            continue
        except (OSError, ValueError):
            damaged = True
    if found:   # the two copies can differ when only one could be written: the later start is the current run
        return max(found, key=lambda marker: str(marker.get("started") or ""))
    return {"routine": "unreadable-marker", "damaged": True} if damaged else None


def _swap_in(path, text):
    """Write the whole file under another name and rename it into place: a reader sees the old marker or the new one."""
    directory = os.path.dirname(path)
    os.makedirs(directory, exist_ok=True)
    handle, tmp = tempfile.mkstemp(prefix=".marker-", dir=directory)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def write_marker(project_dir, marker):
    """Write both copies. Either one marks the session, so one failure is tolerated; with neither written, raise."""
    text = json.dumps(marker)   # serialised before any file is touched
    errors = []
    for path in marker_paths(project_dir, marker.get("session")):
        try:
            _swap_in(path, text)
        except OSError as err:
            errors.append(err)
    if len(errors) == 2:
        raise errors[0]


def mark_run(exec_dir, routine_id, session, event):
    """Record that a routine run started or ended. The guard treats a marked session as unattended."""
    now = trace.now_iso()
    project_dir = os.path.dirname(exec_dir)
    marker = {"routine": routine_id, "session": session, "started": now}
    if event == "routine_end":   # ending a run stamps the marker; it never removes it
        earlier = read_marker(project_dir, session)
        marker = dict(marker if not earlier or earlier.get("damaged") else earlier, ended=now)
    marked = True
    try:
        write_marker(project_dir, marker)
    except OSError as err:
        if os.environ.get("EXEC_DESK_UNATTENDED") != "1":
            raise Refused("this run could not be marked as unattended (%s); a routine does not go on without its mark" % err)
        marked = False   # the environment marks every session here, so the guard needs no file
    try:
        trace.append(os.path.join(exec_dir, "trace.jsonl"), event, session=session, data={"routine": routine_id}, now=now)
    except OSError:
        pass   # the trace is a diagnostic
    return {"routine": routine_id, "session": session, "cloud": os.environ.get("CLAUDE_CODE_REMOTE") == "true", "at": now,
            "marked": marked}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--file", default=".exec/routines.json")
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("init")
    i.add_argument("--timezone", default=None)
    sub.add_parser("list")
    a = sub.add_parser("add")
    for parser, required in ((a, True), (sub.add_parser("set"), False)):
        parser.add_argument("--id", required=True)
        parser.add_argument("--title", required=required)
        parser.add_argument("--cron", required=required)
        parser.add_argument("--where", choices=WHERE, default="cloud" if required else None)
        parser.add_argument("--prompt", default=None)
        parser.add_argument("--playbook", default=None)
        parser.add_argument("--enabled", choices=("yes", "no"), default=None)
    sub.add_parser("remove").add_argument("--id", required=True)
    sub.add_parser("timezone").add_argument("zone")
    for name in ("prompt", "plan"):
        p = sub.add_parser(name)
        p.add_argument("--root", default=None, help="where the desk is, relative to the project; found automatically")
        if name == "prompt":
            p.add_argument("--id", required=True)
    for name in ("begin", "end"):
        p = sub.add_parser(name)
        p.add_argument("--id", required=True)
        p.add_argument("--session", default=None)
    args = ap.parse_args(argv)
    try:
        out = run(args)
    except Refused as err:
        print("routines: %s" % err, file=sys.stderr)
        return 2
    print(out if isinstance(out, str) else json.dumps(out, indent=2, ensure_ascii=False))
    return 0


def run(args):
    data = load(args.file)
    exec_dir = os.path.dirname(os.path.abspath(args.file))
    project_dir = os.path.dirname(exec_dir)
    if args.cmd == "init":
        if args.timezone and not ZONE.fullmatch(args.timezone):
            raise Refused("that does not look like a time zone name such as Europe/Warsaw")
        if not os.path.exists(args.file):
            data = {"version": 1, "timezone": args.timezone or "UTC",
                    "routines": [dict(r, where="cloud", enabled=r.get("enabled", True)) for r in DEFAULTS]}
            save(args.file, data)
        return {"file": args.file, "timezone": data["timezone"], "routines": [r.get("id") for r in data["routines"]]}
    if args.cmd == "list":
        return [dict(r, enabled=bool(r.get("enabled", True)), problem=problem(r)) if isinstance(r, dict)
                else {"id": None, "problem": "not a routine"} for r in data["routines"]]
    if args.cmd == "add":
        if any(isinstance(r, dict) and r.get("id") == args.id for r in data["routines"]):
            raise Refused("there is already a routine called %s; change it with set" % args.id)
        routine = {"id": args.id, "title": args.title, "cron": args.cron, "where": args.where, "enabled": args.enabled != "no"}
        routine.update({k: v for k, v in (("playbook", args.playbook), ("prompt", args.prompt)) if v})
        data["routines"].append(checked(routine))
    elif args.cmd == "set":
        routine = find(data, args.id)
        changed = dict(routine)
        for key in ("title", "cron", "where"):
            if getattr(args, key) is not None:
                changed[key] = getattr(args, key)
        if args.enabled is not None:
            changed["enabled"] = args.enabled == "yes"
        if args.prompt:
            changed.pop("playbook", None)
            changed["prompt"] = args.prompt
        if args.playbook:
            changed.pop("prompt", None)
            changed["playbook"] = args.playbook
        routine.clear()
        routine.update(checked(changed))
    elif args.cmd == "remove":
        data["routines"].remove(find(data, args.id))
    elif args.cmd == "timezone":
        if not ZONE.fullmatch(args.zone):
            raise Refused("that does not look like a time zone name such as Europe/Warsaw")
        data["timezone"] = args.zone
    elif args.cmd == "prompt":
        return render(checked(find(data, args.id)), desk_root(project_dir, args.root)).rstrip("\n")
    elif args.cmd == "plan":
        return plan(data, project_dir, args.root)
    elif args.cmd in ("begin", "end"):
        find(data, args.id) if data["routines"] else None
        if not ID.fullmatch(args.id):
            raise Refused("that is not a routine id")
        return mark_run(exec_dir, args.id, session_of(args.session), "routine_start" if args.cmd == "begin" else "routine_end")
    save(args.file, data)
    return {"file": args.file, "routines": [r.get("id") for r in data["routines"] if isinstance(r, dict)]}


if __name__ == "__main__":
    sys.exit(main())
