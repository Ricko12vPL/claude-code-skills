#!/usr/bin/env python3
"""Which model and reasoning effort each of the desk's agents runs on.

Every agent file says `model: claude-opus-5-5` and `effort: high`, so with no settings each role runs on Claude
Opus 5.5 at high effort. The operator changes that in .exec/config.json:

  "agents": {"model": "sonnet", "effort": "max", "roles": {"cfo": {"model": "opus", "effort": "medium"}}}

`model` and `effort` at the top apply to every role the desk dispatches; an entry under `roles` overrides them
for one role. The desk session itself is not dispatched: it starts on its agent file's setting, and
`exd --model <alias>` or `claude --agent exec-desk:desk --model <alias>` starts it on another.

  python3 models.py show                 every role: its model, its effort, and what to pass when dispatching it
  python3 models.py show --role cfo      one role
  python3 models.py show --dir <root>    another project; by default $CLAUDE_PROJECT_DIR, else the nearest
                                         directory upwards that holds .exec/, else the current one

`pass` holds the `model` and `effort` to give the Agent tool when dispatching that role, empty when the agent
file's own setting already applies. The Agent tool takes a model alias (opus, sonnet, haiku, fable), so a full
model ID other than the default cannot be passed per call: set CLAUDE_CODE_SUBAGENT_MODEL to it, with
CLAUDE_CODE_SUBAGENT_MODEL_FORCE=1, in the environment Claude Code starts in. Exit codes: 0 shown, 2 settings
that Claude Code would not accept or a configuration that cannot be read. Standard library only.
"""
import argparse, json, os, re, sys

DEFAULT = {"model": "claude-opus-5-5", "effort": "high"}
ROLES = ("ceo", "coo", "cfo", "cto", "board", "staff", "reviewer", "publisher")   # the roles the desk dispatches
ALIASES = ("opus", "sonnet", "haiku", "fable")
EFFORTS = ("low", "medium", "high", "xhigh", "max")
FULL_ID = re.compile(r"claude-[a-z0-9.-]+")


class Refused(ValueError):
    pass


def project_root(start=None):
    """$CLAUDE_PROJECT_DIR, else the nearest directory from `start` upwards that holds .exec/, else `start`."""
    if os.environ.get("CLAUDE_PROJECT_DIR"):
        return os.environ["CLAUDE_PROJECT_DIR"]
    here = os.path.realpath(start or os.getcwd())
    probe = here
    while True:
        if os.path.isdir(os.path.join(probe, ".exec")):
            return probe
        parent = os.path.dirname(probe)
        if parent == probe:
            return here
        probe = parent


def settings(project_dir):
    """The `agents` section of .exec/config.json, {} when the file or the section is absent."""
    path = os.path.join(project_dir, ".exec", "config.json")
    if not os.path.exists(path):
        return {}
    try:
        with open(path, encoding="utf-8") as fh:
            config = json.load(fh)
    except (OSError, ValueError) as exc:
        raise Refused("cannot read %s: %s" % (path, exc))
    section = config.get("agents", {}) if isinstance(config, dict) else None
    if not isinstance(section, dict):
        raise Refused('"agents" in %s must be an object' % path)
    return section


def _checked(values, where):
    if not isinstance(values, dict) or set(values) - {"model", "effort"}:
        raise Refused("%s takes only model and effort" % where)
    out = {}
    model, effort = values.get("model"), values.get("effort")
    if model is not None:
        if model == DEFAULT["model"] or model in ALIASES:
            out["model"] = model
        elif isinstance(model, str) and FULL_ID.fullmatch(model):
            raise Refused("%s: %s cannot be passed when a role is dispatched, which takes only %s; to run the desk's agents "
                          "on it, set CLAUDE_CODE_SUBAGENT_MODEL=%s and CLAUDE_CODE_SUBAGENT_MODEL_FORCE=1 where Claude "
                          "Code starts" % (where, model, ", ".join(ALIASES), model))
        else:
            raise Refused("%s: model must be one of %s or %s, not %r" % (where, ", ".join(ALIASES), DEFAULT["model"], model))
    if effort is not None:
        if effort not in EFFORTS:
            raise Refused("%s: effort must be one of %s, not %r" % (where, ", ".join(EFFORTS), effort))
        out["effort"] = effort
    return out


def resolve(section):
    """{role: {"model", "effort", "pass"}} for every role."""
    base = _checked({k: v for k, v in section.items() if k != "roles"}, "agents")
    roles = section.get("roles", {})
    if not isinstance(roles, dict):
        raise Refused("agents.roles must be an object")
    if "desk" in roles:
        raise Refused("agents.roles.desk: the desk session is not dispatched, so this setting would never apply; start it "
                      "with exd --model <alias> or claude --agent exec-desk:desk --model <alias>")
    unknown = sorted(set(roles) - set(ROLES))
    if unknown:
        raise Refused("agents.roles: no such role %s; the roles are %s" % (", ".join(unknown), ", ".join(ROLES)))
    result = {}
    for role in ROLES:
        chosen = dict(base, **_checked(roles.get(role, {}), "agents.roles." + role))
        effective = dict(DEFAULT, **chosen)
        result[role] = dict(effective, **{"pass": {k: v for k, v in chosen.items() if v != DEFAULT[k]}})
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    sub = parser.add_subparsers(dest="command", required=True)
    show = sub.add_parser("show", allow_abbrev=False)
    show.add_argument("--role", choices=ROLES)
    show.add_argument("--dir", help="the project root (default: $CLAUDE_PROJECT_DIR, else the nearest .exec/ upwards)")
    args = parser.parse_args(argv)
    try:
        roles = resolve(settings(args.dir or project_root()))
    except Refused as exc:
        print("models.py: " + str(exc), file=sys.stderr)
        return 2
    print(json.dumps({args.role: roles[args.role]} if args.role else roles, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
