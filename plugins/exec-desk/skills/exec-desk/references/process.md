# Operating rhythm and autonomy

## Rhythm

| When | What | Who runs it | Output |
|---|---|---|---|
| Any time | ask the desk (`exd`), or `/exec-desk:board <question>`, for a decision | operator | decision memo |
| After deciding | tell the desk, or `/exec-desk:decide` | operator | entry in the decision log |
| Weekly | weekly operating review from the template; `/exec-desk:status` | COO role | exceptions, commitments, reviews due |
| Monthly | finance review: runway, unit economics, budget against actual | CFO role | one page with sources |
| Monthly | profile refresh: `/exec-desk:init` again | operator | updated profile; confirmed fields kept |
| Quarterly | objectives; calibration from `decisions.py score` | CEO role and operator | new objectives, lessons from scored decisions |

## Autonomy levels

The levels describe how much the operator delegates to their own working session, the one that builds the product. They are guidance written in `.exec/company.md`, starting at level 0; they are not permissions of the desk. The desk's agents advise at every level: the guard refuses them irreversible actions and writes outside `.exec/` whatever the level says.

| Level | The working session may | It may not |
|---|---|---|
| 0 Advise | read, calculate, write memos | change anything |
| 1 Draft | also create drafts: documents, branches, pull requests not merged | merge, deploy, send |
| 2 Act on reversible | also carry out reversible actions that a logged decision names | anything irreversible |
| 3 Act on covered | also carry out an irreversible action that an open logged decision covers and that has not expired | anything not covered |

At every level: no payments, no hiring or firing, no contracts, no messages to people outside the session without the operator sending them.

## Who does what

| Step | Operator | Roles | Board |
|---|---|---|---|
| Ask the question | does | | |
| Position memos | reads | write | |
| Challenge | reads | | writes |
| Decide | does | | |
| Record | approves the entry | draft the entry | |
| Carry out | does or delegates within the level | assist | |
| Review the outcome | judges hit, partial or miss | supply evidence | |

## Guard configuration

`.exec/config.json` in the project root:

```json
{
  "guard": "ask",
  "agent_commands": [],
  "extra_rules": [
    {"kind": "deploy-prod", "tool": "^mcp__Vercel__(create_deployment|request_promote)$"},
    {"kind": "deploy-prod", "tool": "^mcp__Railway__(create-deployment|redeploy|accept-deploy)$"},
    {"kind": "db-migrate", "tool": "^mcp__Supabase__(apply_migration|merge_branch)$"},
    {"kind": "db-migrate", "tool": "^mcp__Supabase__execute_sql$", "pattern": "(?i)\\b(drop|truncate|alter)\\b"}
  ]
}
```

- `guard`: `ask` (confirm an irreversible action that no open decision covers; the default), `note` (remark on it and let it through), `block` (refuse it), `off`.
- `agent_commands`: command prefixes the desk's agents may run besides the desk's scripts and read-only commands, for example `["gh pr list", "npm ls"]`. Leave it empty unless a role needs one.
- `extra_rules`: project-specific actions to treat as irreversible. `kind` is one of the action kinds the decision log knows; `tool` is a regular expression on the tool name; the optional `pattern` is a regular expression on the tool's input as JSON. The rules above are examples for deployment and database connectors; keep the ones the project uses.

The built-in rules cover shell commands: pushing to main, force pushes, production deploys, publishing packages, applying infrastructure, database migrations and recursive deletion. An action passes without a prompt when an open decision lists its kind under `covers` and has not expired. Recording a decision that carries `covers`, creating or changing `.exec/config.json`, or touching the log directly asks the operator, in every session. Two exceptions: with `guard` set to `off` nothing asks, and the desk's own agents are refused outright rather than asked when they try to write those two files.

Project rules reach only the tools the hook is registered for: Bash, the file-writing tools and connector (MCP) tools. A rule for any other tool never runs. If `.exec/config.json` exists but cannot be parsed, its mode and rules are unknown, so every connector call asks until the file is repaired.

The desk's own agents are refused irreversible actions regardless. Their file tools write only under `.exec/` and their memory directory, and their shell is an allowlist: the desk's scripts, read-only commands, and what `agent_commands` adds.

