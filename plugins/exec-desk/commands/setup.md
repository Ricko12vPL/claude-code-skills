---
description: Install the short shell command (exd) that opens the desk in its own terminal beside your main session
argument-hint: "[name]"
allowed-tools: Bash, Read
---

Install the desk launcher on this computer. A name given here replaces the default `exd`: $ARGUMENTS

1. Tell the operator what will happen: one small shell script is written to `~/.local/bin/` that runs `claude --agent exec-desk:desk`. Nothing else on the computer changes, and a file the plugin did not write is never replaced.
2. Run `python3 "${CLAUDE_PLUGIN_ROOT}/scripts/install_launcher.py"`, adding `--name <name>` if the operator gave one.
3. Read the JSON it prints. If `on_path` is false, show the `hint` line and say it must be added to the shell profile once.
4. Finish with the ways to use it, from a new terminal in this project, using the `command` name from the JSON (`exd` unless another name was chosen): `<name>` to talk to the desk, `<name> -s` to open it in a tmux pane beside the current one, `<name> -r` to also reach the same desk session from the Claude app on a phone or at claude.ai/code (Remote Control; the terminal has to stay open), and `<name> "question"` to start with a question. To remove the launcher: the same script with `--uninstall`, and with `--name <name>` if the name is not `exd`.
