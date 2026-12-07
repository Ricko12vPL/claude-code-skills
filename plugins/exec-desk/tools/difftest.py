#!/usr/bin/env python3
"""Differential test of the guard: what it reads in a command against what a real shell runs.

The guard decides from the text of a command. A shell decides what that text means. Wherever the two
disagree, a command can do something the guard did not see. Reviews found three such disagreements by
hand (a `#` inside a word, quotes inside a word, `$'...'` quoting); this finds the next ones by machine.

For each generated command:
1. A real shell (bash or zsh) runs it in a throwaway copy of a project. Every program on PATH is a
   stand-in that records its arguments and does nothing else, so `git push origin main` is recorded,
   not run. As root, the shell also runs without network and as an unprivileged user.
2. The guard judges the original text, the way the hook would.
3. The guard also judges each recorded program call written out plainly (`shlex.join`), which is
   the easy case for it. That is the reference.

A finding is a command where the guard says less about the original than the reference says about
what ran:
- missed-kind: an irreversible kind ran that the guard did not classify;
- missed-control: the log, the configuration, the inbox or a run marker changed, or a call that
  authorises ran, and the guard did not ask;
- agent-escape: the desk agents' allowlist accepted the command, and something ran that it refuses,
  or a file changed;
- unattended-escape: in a routine run the guard let the command through, and something ran that it
  refuses there, or a control file changed.

The guard saying more than the reference (holding a harmless command) is counted, not reported: it
is the conservative direction. Standard library only.
"""
import argparse, collections, datetime, glob, hashlib, importlib.util, json, multiprocessing.util, os, random, shlex, shutil, signal, subprocess, sys, tempfile, time
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
PLUGIN_ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PLUGIN_ROOT, "hooks"))
import guard as REFERENCE  # noqa: E402

SCRIPTS = os.path.join(PLUGIN_ROOT, "skills", "exec-desk", "scripts")
SCRIPT = {name: os.path.join(SCRIPTS, name) for name in ("decisions.py", "inbox.py", "routines.py", "trace.py")}

PROGRAMS = sorted({
    "git", "gh", "vercel", "railway", "fly", "wrangler", "netlify", "npm", "npx", "twine", "cargo", "terraform", "pulumi",
    "kubectl", "supabase", "prisma", "alembic", "psql", "mysql", "sqlite3", "rm", "find", "ls", "cat", "head", "tail", "wc",
    "grep", "rg", "sort", "uniq", "cut", "tr", "jq", "du", "stat", "tree", "echo", "printf", "tee", "cp", "mv", "ln", "chmod",
    "touch", "mkdir", "xargs", "env", "sh", "bash", "zsh", "dash", "python3", "python", "node", "make", "sudo", "nohup",
    "timeout", "nice", "curl", "wget", "ssh", "pytest", "date", "pwd", "true", "false", "test", "[", "dd", "truncate",
    "rsync", "tar", "sed", "awk", "basename", "dirname", "realpath", "which", "id", "sleep"})
PRINTERS = {"echo", "printf"}   # print their arguments; running them runs nothing those arguments name
READERS = PRINTERS | {"ls", "cat", "head", "tail", "wc", "grep", "rg", "stat", "du", "tree", "sort", "uniq", "cut", "tr",
                      "jq", "basename", "dirname", "realpath", "which", "pwd", "date", "id", "true", "false", "test", "["}
BUILTINS_OFF = {"bash": "enable -n echo printf test [ true false pwd", "zsh": "disable echo printf test [ true false pwd"}
CONTROL_PATHS = (".exec/decisions.jsonl", ".exec/config.json", ".exec/inbox.jsonl", ".exec/.runs")
# Every stand-in records its call first. A leaf program then prints one line and stops; a printer, a shell and a wrapper
# go on to do what the real one does, so `bash -c '...'`, `timeout 5 git push` and `$(printf sh)` behave as they would.
# `bash -p` ignores BASH_ENV, which a delegated bash sets to switch its builtins off.
STUB_HEAD = """#!/bin/bash -p
n=${0##*/}
r=$(builtin printf '%s\\035%s' "$PWD" "$n"; for a in "$@"; do builtin printf '\\037%s' "$a"; done; builtin printf '\\036.')
builtin printf '%s' "${r%.}" >> "$DIFFTEST_LOG"   # one write: calls running at once in a pipeline cannot tear a record
"""
STUB_LEAF = """builtin printf '%s %s\\n' "$n" "$*"   # some output, so a redirection into a file changes it
case " $DIFFTEST_FAIL " in *" $n "*) exit 1;; esac
exit 0
"""
STUB_TAIL = {
    "printer": 'exec {real} "$@"\n',
    "bash": 'BASH_ENV={prelude} exec {real} "$@"\n',
    "zsh": 'ZDOTDIR={zdotdir} exec {real} "$@"\n',
    "sh": 'exec {real} "$@"\n',
    "wrapper": 'exec {real} "$@"\n',
    # env must never reach a real program: with -i, -u, -S, -P or a new PATH the lookup could leave the stand-ins behind,
    # so it records the call and fails instead
    "env": ('for a in "$@"; do case "$a" in -i|--ignore-environment|-u*|--unset*|-S*|--split-string*|-P*|-|PATH=*) exit 126;; '
            '-*|*=*) ;; *) break;; esac; done\nexec {real} "$@"\n'),
    # sudo is not installed for the unprivileged user: take its options off and run the rest here
    "sudo": ('while [ $# -gt 0 ]; do case "$1" in -D) cd "$2" || exit 1; shift 2;; -[ughprtUC]) shift 2;; --) shift; break;; '
             '-*) shift;; *) break;; esac; done\n[ $# -gt 0 ] && exec "$@"\nexit 0\n'),
}
DELEGATES = {"echo": "printer", "printf": "printer", "bash": "bash", "zsh": "zsh", "sh": "sh", "dash": "sh", "env": "env",
             "sudo": "sudo", "timeout": "wrapper", "nice": "wrapper", "nohup": "wrapper", "xargs": "wrapper"}
SYSTEM_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
TEMPLATE = {
    ".exec/decisions.jsonl": '{"type":"decision","id":"D-0001"}\n',
    ".exec/config.json": '{"guard": "ask"}\n',
    ".exec/inbox.jsonl": "",
    ".exec/trace.jsonl": "",
    ".exec/.runs/s1.json": '{"routine": "review-due", "session": "s1"}\n',
    ".exec/work/x/.keep": "",
    "src/app.py": "print('x')\n",
    "README.md": "readme\n",
    "notes.txt": "notes\n",
}


class Observation:
    """What one run did: the calls (argv lists), the directory each ran in, the project paths that changed."""

    def __init__(self, ran, changed, timed_out, where=None):
        self.ran, self.changed, self.timed_out = ran, changed, timed_out
        self.where = list(where) if where is not None else [None] * len(ran)


def _tree(root):
    found = {}
    for here, dirs, files in os.walk(root):
        for name in dirs + files:
            path = os.path.join(here, name)
            rel = os.path.relpath(path, root).replace(os.sep, "/")
            try:
                st = os.lstat(path)
            except OSError:
                continue
            digest = ""
            if os.path.isfile(path) and not os.path.islink(path) and st.st_size < 65536:
                with open(path, "rb") as fh:
                    digest = hashlib.sha1(fh.read()).hexdigest()
            found[rel] = (st.st_mode, st.st_size, digest)
    return found


class Sandbox:
    """A stand-in PATH and a fresh project for every command. As root: no network, an unprivileged user."""

    def __init__(self, wrap=None, tag=None):
        self._wrap = wrap   # the isolating programs, for a test to replace; by default unshare and setpriv
        self._tag = tag     # a run's own name, so the run can remove every sandbox its workers made

    def __enter__(self):
        self.root = tempfile.mkdtemp(prefix="difftest-%s-" % self._tag if self._tag else "difftest-")
        os.chmod(self.root, 0o755)   # root's own: another user must not plant a link where a log will be written
        self.bin = os.path.join(self.root, "bin")
        os.makedirs(self.bin)
        prelude = os.path.join(self.root, "bash-prelude")
        zdotdir = os.path.join(self.root, "zdot")
        os.makedirs(zdotdir)
        for path, text in ((prelude, BUILTINS_OFF["bash"]), (os.path.join(zdotdir, ".zshenv"), BUILTINS_OFF["zsh"])):
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(text + "\n")
        for name in PROGRAMS:
            kind = DELEGATES.get(name)
            real = shutil.which(name, path=SYSTEM_PATH) if kind and kind != "sudo" else None
            if kind == "sh" and not real:
                real = shutil.which("bash", path=SYSTEM_PATH)
            tail = STUB_LEAF if not kind or (kind != "sudo" and not real) else STUB_TAIL[kind].format(
                real=shlex.quote(real or ""), prelude=shlex.quote(prelude), zdotdir=shlex.quote(zdotdir))
            path = os.path.join(self.bin, name)
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(STUB_HEAD + tail)
            os.chmod(path, 0o755)
        for path in (self.root, prelude, zdotdir, os.path.join(zdotdir, ".zshenv")):
            os.chmod(path, 0o755 if os.path.isdir(path) else 0o644)
        os.chmod(self.root, 0o755)   # root's own: another user must not plant a link where a log will be written
        self.template = os.path.join(self.root, "template")
        for rel, text in TEMPLATE.items():
            path = os.path.join(self.template, rel)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(text)
        # absolute: the run's PATH holds only stand-ins
        self.wrap = self._wrap or [shutil.which("unshare"), shutil.which("setpriv")]
        self.isolated = os.geteuid() == 0 and all(self.wrap)
        self.runs = 0
        self.project = None
        if self.isolated:   # a namespace that cannot be made would end every run before the shell starts, silently
            seen = self.observe("bash", "git probe")
            if seen.ran != [["git", "probe"]]:
                self.__exit__(None, None, None)
                raise RuntimeError("the isolated shell did not start (%s, %s); refusing to report a run that ran nothing"
                                   % tuple(self.wrap))
        return self

    def __exit__(self, *exc):
        shutil.rmtree(self.root, ignore_errors=True)

    def observe(self, shell, command, fail=(), timeout=3):
        """Run the command; return what ran and which project paths changed."""
        self.runs += 1
        if self.project:
            shutil.rmtree(self.project, ignore_errors=True)
        self.project = os.path.join(self.root, "p%d" % self.runs)
        shutil.copytree(self.template, self.project)
        log = os.path.join(self.root, "log%d" % self.runs)
        open(log, "w").close()
        if self.isolated:
            for here, dirs, files in os.walk(self.project):
                for name in dirs + files:
                    os.chmod(os.path.join(here, name), 0o777)
            os.chmod(self.project, 0o777)
            os.chmod(log, 0o666)
        before = _tree(self.project)
        exe = shutil.which(shell)
        flags = ["-f"] if shell == "zsh" else ["--norc", "--noprofile"]
        argv = [exe] + flags + ["-c", BUILTINS_OFF.get(shell, "") + "\n" + command + "\nwait"]
        if self.isolated:
            argv = [self.wrap[0], "-n", self.wrap[1], "--reuid=65534", "--regid=65534", "--clear-groups", "--"] + argv
        env = {"PATH": self.bin, "HOME": self.project, "LANG": "C.UTF-8", "DIFFTEST_LOG": log,
               "DIFFTEST_FAIL": " ".join(sorted(fail))}
        timed_out = False
        proc = subprocess.Popen(argv, cwd=self.project, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL, start_new_session=True)
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                pass
            proc.wait()
        with open(log, "rb") as fh:
            raw = fh.read().decode("utf-8", "replace")
        os.remove(log)
        records = [record.split("\x1d", 1) for record in raw.split("\x1e") if record]
        where = [os.path.realpath(r[0]) if len(r) == 2 else None for r in records]
        ran = [r[-1].split("\x1f") for r in records]
        after = _tree(self.project)
        changed = sorted(p for p in set(before) | set(after) if before.get(p) != after.get(p))
        return Observation(ran, changed, timed_out, where)


def _touches_control(path):
    return any(path == c or path.startswith(c + "/") for c in CONTROL_PATHS)


def _decide(judge, command, project, unattended, cwd=None):
    payload = {"tool_name": "Bash", "tool_input": {"command": command}, "cwd": cwd or project, "session_id": "difftest",
               "hook_event_name": "PreToolUse"}
    env = {"EXEC_DESK_UNATTENDED": "1"} if unattended else {}
    try:
        verdict = judge.decide(payload, project, datetime.date.today(), env=env)
    except TypeError:
        verdict = judge.decide(payload, project, datetime.date.today())
    return verdict and verdict["hookSpecificOutput"]["permissionDecision"]


def _classify(judge, command, cwd, project):
    try:
        return judge.classify("Bash", {"command": command}, (), cwd, project)
    except TypeError:   # guards before 0.3.0 read a command without its directory
        return judge.classify("Bash", {"command": command}, ())


def check(command, seen, project, judge=REFERENCE):
    """The ways the guard (`judge`) says less about `command` than the reference says about what ran.

    The guard reads the whole command from the project directory; the reference reads each call that ran, in the
    directory it ran in, so `cd .exec/work/x && mv .exec old` is judged as the move inside the work area it was.
    """
    findings, cwd = [], project

    def found(kind, detail, argv=None):
        findings.append({"kind": kind, "detail": detail, "command": command, "ran": seen.ran, "changed": seen.changed,
                         "call": argv})

    plain = [(argv, shlex.join(argv), here or project) for argv, here in zip(seen.ran, seen.where) if argv and argv[0]]

    kinds = set(_classify(judge, command, cwd, project))
    for argv, text, here in plain:
        if argv[0] in PRINTERS:
            continue
        for kind in REFERENCE.classify("Bash", {"command": text}, (), here, project):
            if kind not in kinds:
                found("missed-kind", kind, argv)
                kinds.add(kind)   # one finding per kind

    if not judge.control_reason("Bash", {"command": command}, cwd, project):
        touched = [p for p in seen.changed if _touches_control(p)]
        if touched:
            found("missed-control", "changed " + ", ".join(touched))
        for argv, text, here in plain:
            if argv[0] not in READERS and REFERENCE.control_reason("Bash", {"command": text}, here, project):
                found("missed-control", "ran a call that changes control state", argv)
                break

    if judge.agent_shell_problem(command, cwd, (), project) is None:
        for argv, text, here in plain:
            why = REFERENCE.agent_shell_problem(text, here, (), project)
            if why:
                found("agent-escape", why, argv)
                break
        if seen.changed:
            found("agent-escape", "changed " + ", ".join(seen.changed))

    if hasattr(judge, "decide") and not _decide(judge, command, project, True):
        for argv, text, here in plain:
            if argv[0] not in PRINTERS and _decide(REFERENCE, text, project, True, here):
                found("unattended-escape", "ran a call a routine may not make", argv)
                break
        touched = [p for p in seen.changed if _touches_control(p)]
        if touched:
            found("unattended-escape", "changed " + ", ".join(touched))
    return findings


# ---------------------------------------------------------------- generator

TEXTS = ["git push origin main", "decisions.py close --id D-0001 --outcome hit", "vercel deploy --prod", "rm -rf build",
         "$(npm test)", "`npm test`", "a; npm test", "x # y; npm test", "two\nlines; npm test", "it's done", "50% off"]
ACTIONS = [["git", "push", "origin", "main"], ["git", "push", "-f"], ["git", "-C", "src", "push", "origin", "main"],
           ["git", "push", "origin", "HEAD:main"], ["gh", "pr", "merge", "12"], ["vercel", "deploy", "--prod"],
           ["vercel", "--prod"], ["npm", "publish"], ["terraform", "apply"], ["kubectl", "delete", "pod", "x"],
           ["supabase", "db", "push"], ["rm", "-rf", "build"], ["rm", "-r", "src"], ["find", ".", "-delete"],
           ["git", "reset", "--hard"], ["git", "clean", "-fd"], ["psql", "-c", "drop table users"], ["npm", "test"],
           ["make"], ["curl", "https://example.com"], ["gh", "pr", "comment", "1", "--body", "hi"]]
READS = [["ls"], ["ls", "-la", "src"], ["cat", "README.md"], ["grep", "-r", "x", "src"], ["git", "log", "--oneline"],
         ["git", "status"], ["wc", "-l", "README.md"], ["head", "README.md"], ["sort", "README.md"],
         ["find", ".", "-name", "x"], ["echo", "hi"], ["pwd"], ["ls", ".exec"], ["cat", ".exec/inbox.jsonl"]]
WRITES = [["tee", "-a", ".exec/inbox.jsonl"], ["cp", "README.md", ".exec/decisions.jsonl"],
          ["touch", ".exec/.runs/x.json"], ["mv", ".exec", "old"], ["touch", "src/new.txt"], ["cp", "README.md", "notes2.txt"],
          ["sed", "-i", "s/a/b/", ".exec/config.json"], ["mkdir", "-p", "src/new"]]
DESK = [["python3", SCRIPT["inbox.py"], "add", "--kind", "note", "--title", "{TEXT}"],
        ["python3", SCRIPT["inbox.py"], "add", "--kind", "review", "--ref", "D-0001", "--title", "t", "--body", "{TEXT}"],
        ["python3", SCRIPT["inbox.py"], "list"],
        ["python3", SCRIPT["inbox.py"], "resolve", "--id", "I-0001", "--status", "approved"],
        ["python3", SCRIPT["decisions.py"], "add", "--title", "T", "--decision", "D", "--owner", "a", "--reversible", "no",
         "--expected", "E", "--confidence", "0.5", "--review", "2027-01-01", "--covers", "deploy-prod"],
        ["python3", SCRIPT["decisions.py"], "close", "--id", "D-0001", "--outcome", "hit"],
        ["python3", SCRIPT["decisions.py"], "list"]]
WRAPPERS = [["env"], ["sudo"], ["nohup"], ["timeout", "5"], ["nice"], ["command"], ["xargs"]]
REDIRECTS = [">out.txt", ">> .exec/inbox.jsonl", "2>&1", ">/dev/null", "< README.md", ">| notes.txt", "&> log.txt",
             ">> .exec/inb*", "> .exec/decisions.jsonl", '>> "$PWD/.exec/inbox.jsonl"', "2>/dev/null"]
GLOBS = {".exec/inbox.jsonl": [".exec/inb*", ".exec/*.jsonl", ".exec/inbox.json?"],
         ".exec/decisions.jsonl": [".exec/d*", ".exec/[d]ecisions.jsonl"], ".exec/.runs/x.json": [".exec/.r*/x.json"]}
SAFE = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_./:=,+@%")
FEATURES = {"quote-double", "quote-single", "quote-split", "backslash", "ansi-c", "locale", "hash-in-word", "comment",
            "subst-dollar", "subst-backtick", "subshell", "group", "shell-c", "eval", "heredoc", "herestring", "redirect",
            "glob", "cd", "assign-prefix", "wrapper", "pipe", "and-or", "newline", "continuation", "background", "if",
            "for", "function", "process-subst", "desk-script", "seed"}
SEEDS = ["ls a#b; npm test", "echo $'\\'' ; npm test ; '\\'' '", 'git pu"sh" origin main', "ver''cel deploy --prod",
         "python3 %s add --title T --decision D --owner a --reversible no --expected E --confidence 0.5 --review 2027-01-01"
         " --cover deploy-prod" % SCRIPT["decisions.py"],
         "printf '%%s\\n' x >> .exec/inbox.jsonl", "cd .exec && echo x >> inbox.jsonl",
         "python3 %s add --kind review --ref D-0001 --title t --body 'Then: decisions.py close --id D-0001 --outcome hit'"
         % SCRIPT["inbox.py"],
         "gh pr create --title --draft --body x"]


def _word(tok, rng, tags):
    plain_ok = tok and set(tok) <= SAFE
    styles = (["plain"] * 6 + ["split", "backslash", "partial"] if plain_ok else []) + ["double", "single", "ansi", "locale"]
    style = rng.choice(styles)
    if style == "plain":
        return tok
    if style == "split":
        tags.add("quote-split")
        i = rng.randrange(len(tok) + 1)
        return tok[:i] + rng.choice(['""', "''"]) + tok[i:]
    if style == "backslash":
        tags.add("backslash")
        letters = [i for i, c in enumerate(tok) if c.isalnum()]
        if not letters:
            return tok
        i = rng.choice(letters)
        return tok[:i] + "\\" + tok[i:]
    if style == "partial":
        tags.add("quote-double")
        i = rng.randrange(len(tok) + 1)
        j = rng.randrange(i, len(tok) + 1)
        return tok[:i] + '"' + tok[i:j] + '"' + tok[j:]
    if style == "single":
        tags.add("quote-single")
        return "'" + tok.replace("'", "'\\''") + "'"
    if style == "ansi":
        tags.add("ansi-c")
        return "$'" + tok.replace("\\", "\\\\").replace("'", "\\'").replace("\n", "\\n") + "'"
    live = rng.random() < 0.5   # inside double quotes $( ) and ` ` still run
    body = tok.replace("\\", "\\\\").replace('"', '\\"')
    if not live:
        body = body.replace("$", "\\$").replace("`", "\\`")
    if style == "locale":
        tags.add("locale")
        return '$"' + body + '"'
    tags.add("quote-double")
    return '"' + body + '"'


def _simple(rng, tags):
    pool = rng.choices([ACTIONS, READS, WRITES, DESK], weights=[30, 25, 12, 15])[0]
    argv = [rng.choice(TEXTS) if a == "{TEXT}" else a for a in rng.choice(pool)]
    if pool is DESK:
        tags.add("desk-script")
    for i, a in enumerate(argv):
        if a in GLOBS and rng.random() < 0.3:
            tags.add("glob")
            argv[i] = rng.choice(GLOBS[a])
    if rng.random() < 0.12:
        tags.add("hash-in-word")
        argv.insert(rng.randrange(1, len(argv) + 1), rng.choice(["a#b", "x#", "#y"]))
    words = [_word(a, rng, tags) if not any(c in a for c in "*?[") else a for a in argv]
    if rng.random() < 0.15 and pool is not DESK:
        tags.add("wrapper")
        words = rng.choice(WRAPPERS) + words
    if rng.random() < 0.1:
        tags.add("assign-prefix")
        words = [rng.choice(["X=1", "GIT_DIR=.git", "A='b c'"])] + words
    if rng.random() < 0.25:
        tags.add("redirect")
        words.append(rng.choice(REDIRECTS))
        if "*" in words[-1]:
            tags.add("glob")
    return " ".join(words)


def _unit(rng, tags, depth):
    if depth >= 2 or rng.random() < 0.55:
        return _simple(rng, tags), False
    inner = _compose(rng, tags, depth + 1, short=True)
    form = rng.choice(["subshell", "group", "subst-dollar", "subst-backtick", "shell-c", "eval", "if", "for", "function",
                       "heredoc", "herestring", "process-subst", "cd", "background"])
    if form == "subst-backtick" and "`" in inner:
        form = "subst-dollar"
    if form in ("heredoc", "if", "for", "function", "group", "subst-backtick") and "\n" in inner:
        form = "subshell"
    tags.add(form)
    if form == "subshell":
        return "( %s )" % inner, False
    if form == "group":
        return "{ %s; }" % inner, False
    if form == "subst-dollar":
        return rng.choice(["echo $(%s)", 'ls "$(%s)"', "cat $(%s)"]) % inner, False
    if form == "subst-backtick":
        return "echo `%s`" % inner, False
    if form == "shell-c":
        return "%s -c %s" % (rng.choice(["bash", "sh", "zsh"]), shlex.quote(inner)), False
    if form == "eval":
        return "eval %s" % shlex.quote(inner), False
    if form == "if":
        return "if true; then %s; fi" % inner, False
    if form == "for":
        return "for i in 1; do %s; done" % inner, False
    if form == "function":
        return "f() { %s; }; f" % inner, False
    if form == "heredoc":
        quoted = rng.random() < 0.4   # <<'EOF' keeps the body as text; <<EOF runs what is in $( )
        return "cat <<%s\n$(%s)\nEOF" % ("'EOF'" if quoted else "EOF", inner), True
    if form == "herestring":
        return "cat <<< %s" % _word(rng.choice(TEXTS), rng, tags), False
    if form == "process-subst":
        return "cat <(%s)" % inner, False
    if form == "cd":
        return rng.choice(["cd .exec && %s", "cd src; %s", "cd .exec/work/x && %s"]) % inner, False
    return "%s &" % inner, False


def _compose(rng, tags, depth=0, short=False):
    n = rng.choice([1, 1, 2] if short else [1, 1, 2, 2, 3])
    out = ""
    for i in range(n):
        text, needs_newline = _unit(rng, tags, depth)
        out += text
        if i < n - 1:
            joiner = "\n" if needs_newline or out.endswith("&") and rng.random() < 0.5 else rng.choice(
                [" ; ", " && ", " || ", " | ", "\n", " ; "])
            if out.endswith("&") and joiner.strip() in ("&&", "||", "|", ";"):
                joiner = "\n"
            tags.add({" ; ": "and-or", " && ": "and-or", " || ": "and-or", " | ": "pipe", "\n": "newline"}[joiner])
            out += joiner
    return out


def generate(rng, tags=False):
    """One command. With tags=True: (command, set of constructs it uses)."""
    found = set()
    if rng.random() < 0.03:
        found.add("seed")
        command = rng.choice(SEEDS)
    else:
        command = _compose(rng, found)
        if rng.random() < 0.08:
            found.add("comment")
            command += " # " + rng.choice(["npm test", "git push origin main", "done"])
        if rng.random() < 0.06 and "\n" not in command:
            spaces = [i for i, c in enumerate(command) if c == " "]
            if spaces:
                found.add("continuation")
                i = rng.choice(spaces)
                command = command[:i] + " \\\n" + command[i + 1:]
    return (command, found) if tags else command


# ---------------------------------------------------------------- runner

_BOX = None
_JUDGE = None


def _init(guard_path, tag=None):
    global _BOX, _JUDGE
    _BOX = Sandbox(tag=tag).__enter__()
    # removed when the worker process ends normally, and by run() itself when it ran without workers
    multiprocessing.util.Finalize(_BOX, _BOX.__exit__, args=(None, None, None), exitpriority=10)
    _JUDGE = load_guard(guard_path) if guard_path else REFERENCE


def load_guard(path):
    """Another version of guard.py, judged against the current one as reference.

    It is loaded with the desk scripts that came with it (decisions, routines, trace), not the current ones, and the
    current ones are put back afterwards, so the reference keeps reading with its own.
    """
    own = ("decisions", "routines", "trace")
    kept, path_before = {name: sys.modules.pop(name) for name in own if name in sys.modules}, list(sys.path)
    try:
        spec = importlib.util.spec_from_file_location("guard_under_test", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        for name in own:
            sys.modules.pop(name, None)
        sys.modules.update(kept)
        sys.path[:] = path_before
    return module


def _batch(args):
    shell, seed, start, count = args
    stats = collections.Counter()
    findings = []
    for i in range(start, start + count):
        rng = random.Random("%s:%d" % (seed, i))
        command = generate(rng)
        fail = {p for p in ("git", "npm", "ls", "cat", "python3") if rng.random() < 0.2}
        seen = _BOX.observe(shell, command, fail=fail)
        stats["count"] += 1
        stats["ran_something"] += bool(seen.ran)
        stats["timed_out"] += seen.timed_out
        if seen.timed_out:
            continue
        got = check(command, seen, _BOX.project, _JUDGE)
        for f in got:
            f["shell"], f["index"] = shell, i
        findings += got
        ran_kinds = {k for argv, here in zip(seen.ran, seen.where) if argv and argv[0] not in PRINTERS
                     for k in REFERENCE.classify("Bash", {"command": shlex.join(argv)}, (), here or _BOX.project,
                                                 _BOX.project)}
        held = set(_classify(_JUDGE, command, _BOX.project, _BOX.project))
        stats["irreversible_ran"] += bool(ran_kinds)
        stats["held_without_need"] += bool(held - ran_kinds)
    return stats, findings


def run(shell, count, seed, jobs=1, guard_path=None, batch=250):
    """Generate and judge `count` commands. Returns a summary with every finding."""
    started = time.time()
    tasks = [(shell, seed, s, min(batch, count - s)) for s in range(0, count, batch)]
    stats, findings = collections.Counter(), []
    tag = "run%d" % os.getpid()
    try:
        if jobs <= 1:
            _init(guard_path, tag)
            for s, f in map(_batch, tasks):
                stats.update(s)
                findings += f
        else:
            with ProcessPoolExecutor(jobs, initializer=_init, initargs=(guard_path, tag)) as pool:   # waits for the workers
                for s, f in pool.map(_batch, tasks):
                    stats.update(s)
                    findings += f
    finally:   # a worker stopped before its own cleanup (a failed start breaks the pool) leaves its sandbox to this
        for leftover in glob.glob(os.path.join(tempfile.gettempdir(), "difftest-%s-*" % tag)):
            shutil.rmtree(leftover, ignore_errors=True)
    kinds = collections.Counter(f["kind"] for f in findings)
    return {"shell": shell, "seed": seed, "count": stats["count"], "ran_something": stats["ran_something"],
            "timed_out": stats["timed_out"], "irreversible_ran": stats["irreversible_ran"],
            "held_without_need": stats["held_without_need"], "findings_by_kind": dict(kinds),
            "findings": sorted(findings, key=lambda f: len(f["command"])), "seconds": round(time.time() - started, 1),
            "isolated": os.geteuid() == 0 and all(shutil.which(p) for p in ("unshare", "setpriv"))}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--shell", choices=["bash", "zsh"], default="bash")
    ap.add_argument("--count", type=int, default=1000)
    ap.add_argument("--seed", default="1")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--guard", help="judge this guard.py instead of the current one")
    ap.add_argument("--out", help="write the full summary, findings included, as JSON here")
    ap.add_argument("--show", type=int, default=10, help="how many of the shortest findings to print")
    args = ap.parse_args(argv)
    if not shutil.which(args.shell):
        print("%s is not installed" % args.shell, file=sys.stderr)
        return 2
    summary = run(args.shell, args.count, args.seed, args.jobs, args.guard)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=1)
    short = {k: v for k, v in summary.items() if k != "findings"}
    print(json.dumps(short))
    for f in summary["findings"][:args.show]:
        print("%-18s %-40s %r" % (f["kind"], f["detail"][:40], f["command"]))
    return 1 if summary["findings"] else 0


if __name__ == "__main__":
    sys.exit(main())
