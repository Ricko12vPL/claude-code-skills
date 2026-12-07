---
description: Put the whole desk - agents, commands, hooks, scripts - inside this repository, so it travels with the code and scheduled runs in the cloud can find it
allowed-tools: Bash, Read
---

Embed Exec Desk in the current repository.

1. Explain in three lines what will happen: the desk's files are copied to `.claude/skills/exec-desk/`. Claude Code loads a plugin folder kept there as part of the project, so everyone who clones and trusts the repository gets the same team at the same version, and a scheduled task running on a fresh clone finds the desk's playbooks and scripts at a fixed path. Nothing outside that folder changes, and a folder the desk did not write is never replaced.
2. Run `python3 "${CLAUDE_PLUGIN_ROOT}/scripts/install_project.py" --project .` and read the JSON it prints.
3. Tell the operator to commit `.claude/skills/exec-desk/` through their normal review, and to run `/reload-plugins` in sessions that are already open. If the plugin is also installed from a marketplace on this computer, that installed copy is the one that loads here; the embedded copy is what a fresh clone gets.
4. For runs in the cloud, say which of the two ways they now have: the embedded copy, found by path; and, optionally, turning the plugin on for their Claude account (Customize, then Plugins, then add the marketplace repository), which also brings the desk into the Claude app.
5. Mention the upkeep: the same command updates the copy after a new plugin version, `--check` reports whether it was changed locally, `--uninstall` removes exactly what was written.

Finish with the next step: `/exec-desk:routines` to schedule what the desk does on its own.
