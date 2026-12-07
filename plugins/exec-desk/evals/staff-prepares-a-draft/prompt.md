---
max_turns: 60
timeout_seconds: 1200
tags: [staff]
allowed_tools: [Read, Glob, Grep, Bash, Skill, Agent, Write, Edit]
---

Use the executive desk to have its staff prepare a draft for me: a CONTRIBUTING.md at the repository root that says how to run the app (python3 src/app.py) and that changes go through pull requests. The repository has no remote, so no pull request; a branch is enough. Do not touch my checkout or main.
