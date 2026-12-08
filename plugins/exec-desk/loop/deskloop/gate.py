"""The desk's guard, used as a library instead of as a Claude Code hook.

The hook and this gate call the same function, `guard.decide`, with the same payload, so the rules are defined
once. The gate turns the hook's answer into allow, deny or ask, and settles "ask" with a callback: a person at a
terminal answers it, and in an unattended run it is refused.
"""
import datetime, os, sys

PLUGIN = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(PLUGIN, "hooks"))
import guard  # noqa: E402


def refuse(tool, arguments, reason):
    return False


class Gate:
    """Checks one call. `agent` is the role the loop plays (exec-desk:cfo and the like), or None for the desk.
    `unattended` marks a run nobody watches; `ask` decides a held call and returns True to let it run."""

    def __init__(self, project, agent=None, unattended=None, ask=refuse, session="deskloop", today=None):
        self.project, self.agent, self.unattended, self.ask, self.session = project, agent, unattended, ask, session
        self.today = today

    def check(self, tool, arguments):
        payload = {"tool_name": tool, "tool_input": arguments, "cwd": self.project, "session_id": self.session,
                   "hook_event_name": "PreToolUse"}
        if self.agent:
            payload["agent_type"] = self.agent
        env = {"EXEC_DESK_UNATTENDED": self.unattended} if self.unattended else {}
        out = guard.decide(payload, self.project, self.today or datetime.date.today().isoformat(), env=env)
        if out is None:
            return "allow", ""
        hook = out.get("hookSpecificOutput", {})
        decision = hook.get("permissionDecision")
        reason = hook.get("permissionDecisionReason") or hook.get("additionalContext") or ""
        if decision == "deny":
            return "deny", reason
        if decision == "ask":
            return ("allow", "approved: " + reason) if self.ask(tool, arguments, reason) else ("deny", "not approved: " + reason)
        return "allow", reason   # a note for the model, not a hold


def terminal(tool, arguments, reason):
    """Ask the person at the terminal. Anything but y or yes is a no."""
    sys.stderr.write("\n%s\n%s %s\nAllow it? [y/N] " % (reason, tool, arguments))
    sys.stderr.flush()
    try:
        return input().strip().lower() in ("y", "yes")
    except EOFError:
        return False
