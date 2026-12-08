"""deskloop: Exec Desk on its own agent loop, standard library only.

The same roles, guard, scripts and decision log as the Claude Code plugin, driven by a loop written here instead of
by Claude Code: a model client with retries and recorded replays, a tool registry with schemas, the guard as a
library, limits on steps, tokens, dollars and time, and roles as subagents with isolated context. docs/LOOP.md
explains the design and what it leaves out.
"""
__version__ = "0.1.0"
