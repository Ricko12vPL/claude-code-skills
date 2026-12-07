#!/usr/bin/env python3
"""Install a short shell command that starts the desk beside your main session.

  python3 install_launcher.py                 writes ~/.local/bin/exd
  python3 install_launcher.py --name xd       another name (one to twelve characters)
  python3 install_launcher.py --uninstall     removes it

Afterwards, in any project where the exec-desk plugin is enabled:

  exd                   talk to the desk in this terminal
  exd -s                open the desk in a tmux pane beside this one
  exd -r                also reach this desk session from the Claude app or claude.ai/code (Remote Control)
  exd "should we ...?"  start with a question

The launcher is a few lines of shell around `claude --agent exec-desk:desk`. This script never
replaces a file it did not write.
"""
import argparse, json, os, re, sys

MARK = "# exec-desk launcher"
TEMPLATE = """#!/bin/sh
%s - written by the exec-desk plugin (scripts/install_launcher.py). Delete this file to remove it.
#   {name}             talk to the desk in this terminal
#   {name} -s          open the desk in a tmux pane beside this one (this terminal when not in tmux)
#   {name} -r          also reach this desk session from the Claude app or claude.ai/code (Remote Control)
#   {name} "question"  start with a question
AGENT="exec-desk:desk"
if [ "$1" = "-r" ]; then
  shift
  exec claude --agent "$AGENT" --remote-control "Exec Desk" "$@"
fi
if [ "$1" = "-s" ]; then
  shift
  if [ -n "$TMUX" ] && command -v tmux >/dev/null 2>&1; then
    exec tmux split-window -h -c "$PWD" claude --agent "$AGENT" "$@"
  fi
fi
exec claude --agent "$AGENT" "$@"
""" % MARK


def ours(path):
    try:
        with open(path, encoding="utf-8") as fh:
            return MARK in fh.read(400)
    except (OSError, UnicodeDecodeError):
        return False


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", default="exd")
    ap.add_argument("--dir", default=os.path.join(os.path.expanduser("~"), ".local", "bin"))
    ap.add_argument("--uninstall", action="store_true")
    args = ap.parse_args(argv)
    if not re.fullmatch(r"[a-z][a-z0-9-]{0,11}", args.name):
        sys.exit("name must be one to twelve lowercase letters, digits or hyphens, starting with a letter")
    if args.name == "claude":
        sys.exit("the launcher cannot be called claude: it would start itself instead of Claude Code")
    path = os.path.join(args.dir, args.name)
    if os.path.islink(path):
        sys.exit("%s is a symbolic link; choose another --name or remove it yourself" % path)
    if os.path.lexists(path) and not ours(path):
        sys.exit("%s exists and was not written by exec-desk; choose another --name or remove it yourself" % path)
    if args.uninstall:
        removed = os.path.lexists(path)
        if removed:
            os.remove(path)
        print(json.dumps({"path": path, "removed": removed}))
        return 0
    os.makedirs(args.dir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(TEMPLATE.format(name=args.name))
    os.chmod(path, 0o755)
    on_path = os.path.realpath(args.dir) in {os.path.realpath(p) for p in os.environ.get("PATH", "").split(os.pathsep) if p}
    result = {"path": path, "command": args.name, "on_path": on_path}
    if not on_path:
        result["hint"] = 'add this line to your shell profile, then open a new terminal: export PATH="%s:$PATH"' % args.dir
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
