#!/usr/bin/env python3
"""Check a skill the desk proposes before it goes into a draft pull request.

A proposal lives in `skill-proposals/<name>/`, a folder nothing loads, so it cannot run until the operator moves
it into place. It must hold:
  - SKILL.md whose frontmatter has `name` (the folder's name, lowercase with hyphens) and `description`
    (when to use the skill, at most 1024 characters), and a body;
  - at least one eval case, `evals/<case>/prompt.md` with `max_turns` and `allowed_tools` that include Skill,
    and at least two graders in `evals/<case>/graders/`, one of them not an llm judge;
  - nothing that runs by itself: no hooks, no settings, no MCP configuration.

  python3 skill_draft.py check skill-proposals/<name>
"""
import argparse, glob, json, os, re, sys

NAME = re.compile(r"[a-z][a-z0-9-]{1,63}")
RUNS_BY_ITSELF = ("hooks", "hooks.json", "settings.json", "settings.local.json", ".mcp.json", ".claude-plugin")
GRADERS = ("regex", "tool_used", "tool_order", "file_exists", "llm")


def front(path):
    """The frontmatter as plain key: value pairs, and the body. Lists stay as their text."""
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    if not text.startswith("---\n") or "\n---" not in text[4:]:
        return {}, text
    head, body = text[4:].split("\n---", 1)
    meta = {}
    for line in head.splitlines():
        key, sep, value = line.partition(":")
        if sep and key.strip() and not key.startswith(" "):
            meta[key.strip()] = value.strip().strip("'\"")
    return meta, body.lstrip("-\n")


def problems_of(folder):
    found = []
    folder = os.path.abspath(folder)
    name = os.path.basename(folder)
    if os.path.basename(os.path.dirname(folder)) != "skill-proposals":
        found.append("a proposal lives in skill-proposals/<name>/, where nothing loads it; this one is in %s" % os.path.dirname(folder))
    skill = os.path.join(folder, "SKILL.md")
    if not os.path.isfile(skill):
        return found + ["there is no SKILL.md"]
    meta, body = front(skill)
    if meta.get("name") != name or not NAME.fullmatch(name):
        found.append("the frontmatter name must be the folder's name, lowercase letters, digits and hyphens (%r)" % meta.get("name"))
    description = meta.get("description", "")
    if not description or len(description) > 1024:
        found.append("the frontmatter needs a description of at most 1024 characters saying when to use the skill")
    if not body.strip():
        found.append("SKILL.md has no instructions after its frontmatter")
    for entry in os.listdir(folder):
        if entry in RUNS_BY_ITSELF:
            found.append("%s runs by itself and has no place in a proposal" % entry)
    cases = sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(os.path.join(folder, "evals", "*", "prompt.md")))
    if not cases:
        found.append("a proposal needs at least one eval case: evals/<case>/prompt.md with its graders")
    for case in cases:
        meta, prompt = front(os.path.join(folder, "evals", case, "prompt.md"))
        if not meta.get("max_turns", "").isdigit() or "Skill" not in meta.get("allowed_tools", ""):
            found.append("%s: prompt.md needs max_turns and allowed_tools that include Skill" % case)
        if not prompt.strip():
            found.append("%s: prompt.md has no prompt" % case)
        kinds = [front(p)[0].get("type") for p in glob.glob(os.path.join(folder, "evals", case, "graders", "*.md"))]
        if len(kinds) < 2:
            found.append("%s: a case needs at least two graders" % case)
        elif all(k == "llm" for k in kinds):
            found.append("%s: at least one grader must be one that is not an llm judge" % case)
        if any(k not in GRADERS for k in kinds):
            found.append("%s: a grader's type must be one of %s" % (case, ", ".join(GRADERS)))
    return found


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check", allow_abbrev=False).add_argument("folder")
    args = ap.parse_args(argv)
    folder = args.folder.rstrip("/")
    found = problems_of(folder)
    cases = sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(os.path.join(folder, "evals", "*", "prompt.md")))
    print(json.dumps({"name": os.path.basename(os.path.abspath(folder)), "cases": cases, "problems": found}, ensure_ascii=False, indent=2))
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
