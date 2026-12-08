"""The desk's guard, used as a library instead of as a Claude Code hook.

The hook and this gate call the same function, `guard.decide`, with the same payload, so the rules are defined
once. The gate turns the hook's answer into allow, deny or ask, and settles "ask" with a callback: a person at a
terminal answers it, and in an unattended run it is refused.

In Claude Code a hook that says nothing hands the call to Claude Code's own permission prompt. The loop has no such
prompt behind the guard, so it is its own: a call the guard does not decide runs unasked only when it reads, or when
it is a plain call to a desk script that reads, computes, or adds a note to the desk's own inbox or memory (UNASKED),
with the script's default files. Anything else is asked about, as Claude Code would ask: recording or closing a
decision, resolving or settling, changing routines, and any call that names another file with --log, --inbox,
--file, --root or --dir. A guard switched off, or set to only note, therefore leaves those calls to that question
rather than letting them through.
"""
import datetime, os, re, shlex, sys

PLUGIN = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(PLUGIN, "hooks"))
import guard  # noqa: E402

SCRIPTS = os.path.join(PLUGIN, "skills", "exec-desk", "scripts")
# The desk-script calls that run without a question: the subcommands that read or compute, and the two that add a
# note to the desk's own inbox or memory, which routines need and which change nothing the operator decided. None
# means every subcommand.
UNASKED = {"finance.py": None, "decisions.py": {"list", "review-due", "verify", "score"}, "inbox.py": {"list", "count", "add"},
           "memory.py": {"get", "list", "add"}, "repeats.py": {"scan"}, "routines.py": {"list", "prompt", "plan"},
           "skill_draft.py": {"check"}}
PATH_OPTIONS = ("--log", "--inbox", "--file", "--root", "--dir")
# Anything that makes the shell do more than run one program with these words, control characters included (shlex
# splits on a carriage return, bash does not).
SHELL_SYNTAX = re.compile(r"[;&|<>`$(){}\\*?\[\]~!#\x00-\x1f\x7f]")


class NoDesk(Exception):
    """The project has no .exec/ folder, so the guard has no rules to apply."""


def refuse(tool, arguments, reason):
    return False


def desk_script_call(command):
    """Is this exactly `python3 <the desk's scripts folder>/<script>.py <subcommand> <plain arguments>`, with a
    subcommand that runs unasked and no option that points the script at another file?"""
    if SHELL_SYNTAX.search(SCRIPTS):   # a folder name the shell would expand cannot be matched safely
        return False
    try:
        words = shlex.split(command)
    except ValueError:
        return False
    if len(words) < 2 or words[0] not in ("python3", "python"):
        return False
    script = os.path.basename(words[1])
    if os.path.dirname(words[1]) != SCRIPTS or script not in UNASKED:
        return False
    rest = command.replace('"' + words[1] + '"', "", 1).replace(words[1], "", 1)
    if SHELL_SYNTAX.search(rest.replace('"', "").replace("'", "")) or any(SHELL_SYNTAX.search(w) for w in words[2:]):
        return False
    if any(guard.option_named(w, PATH_OPTIONS) for w in words[2:]):   # --lo and --log=x are --log too
        return False
    subcommand = next((w for w in words[2:] if not w.startswith("-")), None)
    return UNASKED[script] is None or subcommand in UNASKED[script]


class Gate:
    """Checks one call. `agent` is the role the loop plays (exec-desk:cfo and the like), or None for the desk.
    `unattended` marks a run nobody watches (a routine's name, or any true value); `ask` decides a held call and
    returns True to let it run."""

    def __init__(self, project, agent=None, unattended=None, ask=refuse, session="deskloop", today=None):
        if not os.path.isdir(os.path.join(project, ".exec")):
            raise NoDesk("%s has no .exec/ folder: run /exec-desk:init there first, so the guard has rules to apply" % project)
        self.project, self.agent, self.unattended, self.ask, self.session = project, agent, unattended, ask, session
        self.today = today

    def environment(self):
        """What the guard reads from the environment: the process's own, and the run marked unattended when it is."""
        env = dict(os.environ)
        if self.unattended is not None:
            env["EXEC_DESK_UNATTENDED"] = "1"
        return env

    def check(self, tool, arguments, reads=False):
        payload = {"tool_name": tool, "tool_input": arguments, "cwd": self.project, "session_id": self.session,
                   "hook_event_name": "PreToolUse"}
        if self.agent:
            payload["agent_type"] = self.agent
        out = guard.decide(payload, self.project, self.today or datetime.date.today().isoformat(), env=self.environment())
        hook = (out or {}).get("hookSpecificOutput", {})
        decision = hook.get("permissionDecision")
        reason = hook.get("permissionDecisionReason") or hook.get("additionalContext") or ""
        if decision == "deny":
            return "deny", reason
        if decision == "allow" or (decision is None and (reads or (tool == "Bash" and desk_script_call(arguments.get("command", ""))))):
            return "allow", reason
        if decision is None:   # the guard has no rule; Claude Code would ask here, so the loop asks
            reason = (reason + " " if reason else "") + NO_RULE
        if self.ask(tool, arguments, reason):
            return "allow", "approved: " + reason
        return "deny", "not approved: " + reason


NO_RULE = "The desk's guard has no rule for this call, and it does more than read."


def terminal(tool, arguments, reason):
    """Ask the person at the terminal. Anything but y or yes is a no."""
    sys.stderr.write("\n%s\n%s %s\nAllow it? [y/N] " % (reason, tool, arguments))
    sys.stderr.flush()
    try:
        return input().strip().lower() in ("y", "yes")
    except EOFError:
        return False
