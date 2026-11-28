"""Check every skill in skills/ against the Agent Skills format.

    python scripts/validate_skills.py

Exit code 0 when every check passes. Needs PyYAML.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
NAME = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
EMOJI = re.compile("[\U0001F000-\U0001FAFF☀-➿⬀-⯿️]")
LINK = re.compile(r"`((?:references|scripts)/[\w./-]+)`")
SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__"}
TEXT_SUFFIXES = {".md", ".py", ".json", ".yaml", ".yml", ".toml", ".sh", ".txt"}
MAX_NAME, MAX_DESCRIPTION, MAX_BODY_LINES = 64, 1024, 500


def check_skill(folder: Path) -> list[str]:
    problems: list[str] = []
    skill_file = folder / "SKILL.md"
    if not skill_file.is_file():
        return ["SKILL.md is missing"]
    text = skill_file.read_text(encoding="utf-8")
    match = re.match(r"^---\n(.*?)\n---\n(.*)$", text, re.S)
    if not match:
        return ["SKILL.md does not start with YAML frontmatter"]
    try:
        meta = yaml.safe_load(match.group(1)) or {}
    except yaml.YAMLError as err:
        return [f"frontmatter is not valid YAML: {err}"]
    body = match.group(2)

    name, description = meta.get("name"), meta.get("description")
    if not isinstance(name, str) or not NAME.match(name) or len(name) > MAX_NAME:
        problems.append(f"name must be lowercase words joined by hyphens, at most {MAX_NAME} characters")
    elif name != folder.name:
        problems.append(f"name '{name}' does not match folder '{folder.name}'")
    if isinstance(name, str) and re.search(r"anthropic|claude", name):
        problems.append("name must not contain 'anthropic' or 'claude'")
    if not isinstance(description, str) or not description.strip():
        problems.append("description is missing")
    else:
        if len(description) > MAX_DESCRIPTION:
            problems.append(f"description has {len(description)} characters, limit is {MAX_DESCRIPTION}")
        if "<" in description or ">" in description:
            problems.append("description must not contain angle brackets")
        if not description.startswith("Use when"):
            problems.append("description should start with 'Use when' so it states when to trigger")
    if len(body.splitlines()) > MAX_BODY_LINES:
        problems.append(f"SKILL.md body has {len(body.splitlines())} lines, keep it under {MAX_BODY_LINES}")

    linked = set(LINK.findall(body))
    for target in sorted(linked):
        if not (folder / target).exists():
            problems.append(f"SKILL.md points to {target}, which does not exist")
    for sub in ("references",):
        for file in sorted((folder / sub).glob("*")) if (folder / sub).is_dir() else []:
            if f"{sub}/{file.name}" not in linked:
                problems.append(f"{sub}/{file.name} is never mentioned in SKILL.md, so it will not be read")

    for file in sorted(folder.rglob("*.py")):
        try:
            compile(file.read_text(encoding="utf-8"), str(file), "exec")
        except SyntaxError as err:
            problems.append(f"{file.relative_to(folder)} has a syntax error on line {err.lineno}: {err.msg}")
    return problems


def check_emoji() -> list[str]:
    hits = []
    for file in sorted(ROOT.rglob("*")):
        parts = file.relative_to(ROOT).parts
        if any(part in SKIP_DIRS or part.endswith("-workspace") for part in parts) or "evals/results" in file.as_posix():
            continue                                    # local and generated files are not part of the repository
        if not file.is_file() or file.suffix not in TEXT_SUFFIXES or file == Path(__file__).resolve():
            continue
        for number, line in enumerate(file.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if EMOJI.search(line):
                hits.append(f"{file.relative_to(ROOT)}:{number} contains an emoji")
    return hits


def main() -> int:
    folders = sorted(p for p in (ROOT / "skills").iterdir() if p.is_dir())
    failed = 0
    for folder in folders:
        problems = check_skill(folder)
        size = len((folder / "SKILL.md").read_text(encoding="utf-8").splitlines()) if (folder / "SKILL.md").is_file() else 0
        print(f"[{'FAIL' if problems else 'PASS'}] {folder.name}  ({size} lines)")
        for problem in problems:
            print(f"       {problem}")
        failed += bool(problems)
    emoji = check_emoji()
    print(f"[{'FAIL' if emoji else 'PASS'}] no emoji in repository text files")
    for hit in emoji[:20]:
        print(f"       {hit}")
    total = len(folders) + 1
    print(f"\n{total - failed - bool(emoji)} of {total} checks passed")
    return 1 if failed or emoji else 0


if __name__ == "__main__":
    sys.exit(main())
