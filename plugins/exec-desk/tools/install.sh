#!/bin/sh
# Exec Desk in one command, for the project in the current folder:
#
#   cd ~/path/to/your-project
#   curl -fsSL https://raw.githubusercontent.com/Ricko12vPL/claude-code-skills/main/plugins/exec-desk/tools/install.sh | sh
#
# It installs the plugin for this project only, profiles the project, writes the
# desk's default settings, installs the short command exd, puts ~/.local/bin on
# your PATH if it is not there, and opens the desk. Running it again is safe: it
# keeps what is already there and brings the plugin up to date.
#
# EXEC_DESK_NO_START=1   do everything except opening the desk at the end
# EXEC_DESK_DRY_START=1  print how the desk would be opened instead of opening it
# EXEC_DESK_NAME=xd      another name for the command (default exd)
set -eu

MARKETPLACE_SOURCE="Ricko12vPL/claude-code-skills"
MARKETPLACE="ricko12vpl-skills"
PLUGIN="exec-desk@$MARKETPLACE"
NAME="${EXEC_DESK_NAME:-exd}"

say() { printf '%s\n' "$*"; }
die() { printf 'exec-desk: %s\n' "$*" >&2; exit 1; }

command -v claude >/dev/null 2>&1 || die "Claude Code is not installed (no 'claude' command). Install it, then run this again."
command -v python3 >/dev/null 2>&1 || die "python3 is missing. On a Mac: xcode-select --install"
command -v git >/dev/null 2>&1 || die "git is missing. On a Mac: xcode-select --install"
[ "$(pwd -P)" != "$(cd "$HOME" && pwd -P)" ] || die "run this from your project's folder, not from your home folder (cd ~/path/to/your-project first)"

say "Exec Desk for $(pwd -P)"

say "[1/4] Plugin for this project"
claude plugin marketplace add "$MARKETPLACE_SOURCE" >/dev/null 2>&1 || die "could not add the marketplace $MARKETPLACE_SOURCE (are you online?)"
claude plugin marketplace update "$MARKETPLACE" >/dev/null 2>&1 || true
claude plugin install "$PLUGIN" --scope local >/dev/null 2>&1 || die "could not install $PLUGIN; try: claude plugin install $PLUGIN --scope local"
claude plugin update "$PLUGIN" >/dev/null 2>&1 || true
ROOT=$(claude plugin list --json 2>/dev/null | python3 -c '
import json, os, sys
try:
    rows = json.load(sys.stdin)
except ValueError:
    sys.exit(0)
here = os.path.realpath(os.getcwd())
mine = [r for r in rows if isinstance(r, dict) and r.get("id") == sys.argv[1] and r.get("installPath")]
mine.sort(key=lambda r: os.path.realpath(r.get("projectPath") or "") != here)
print(mine[0]["installPath"] if mine else "")
' "$PLUGIN")
[ -n "$ROOT" ] && [ -f "$ROOT/scripts/install_launcher.py" ] || die "the plugin is installed but its folder was not found; run: claude plugin list"

say "[2/4] Project profile and settings in .exec/"
python3 "$ROOT/skills/exec-desk/scripts/profile_project.py" --root . >/dev/null
[ -f .exec/config.json ] || printf '%s\n' '{"guard": "ask", "extra_rules": [], "agent_commands": [], "staff_commands": []}' > .exec/config.json
touch .exec/.gitignore
for line in trace.jsonl '*.lock' work/ .runs/; do
  grep -qxF "$line" .exec/.gitignore || printf '%s\n' "$line" >> .exec/.gitignore
done

say "[3/4] The command $NAME"
OUT=$(python3 "$ROOT/scripts/install_launcher.py" --name "$NAME") || die "could not install the command $NAME"
BIN=$(printf '%s' "$OUT" | python3 -c 'import json, sys; print(json.load(sys.stdin)["path"])')
ON_PATH=$(printf '%s' "$OUT" | python3 -c 'import json, sys; print("yes" if json.load(sys.stdin)["on_path"] else "no")')
if [ "$ON_PATH" = "no" ]; then
  case "${SHELL:-}" in
    */bash) RC="$HOME/.bash_profile" ;;
    */zsh|"") RC="$HOME/.zshrc" ;;
    *) RC="$HOME/.profile" ;;
  esac
  LINE='export PATH="$HOME/.local/bin:$PATH"'
  touch "$RC"
  grep -qxF "$LINE" "$RC" || printf '\n# added by the Exec Desk installer\n%s\n' "$LINE" >> "$RC"
  say "      added ~/.local/bin to your PATH in $RC (new terminal windows pick it up)"
fi

say "[4/4] Done. From now on, in this folder: $NAME, or $NAME \"your question\""
CONFIRMED=$(python3 -c 'import json; print("yes" if (json.load(open(".exec/profile.json")).get("human") or {}).get("confirmed") is True else "no")' 2>/dev/null || echo no)
if [ "$CONFIRMED" = "no" ]; then
  FIRST="This project is new to the desk. Before anything else, ask me in one message: the project type (one of saas-product, research, trading-research, library, internal-tool, content-site), the stage, a one-line description, who the customer or reader is, the one metric that matters, and any hard constraints. Then write my answers under human in .exec/profile.json with confirmed set to true, run profile_project.py --root . again, and create .exec/company.md from my answers if it does not exist."
else
  FIRST=""
fi
if [ -n "${EXEC_DESK_DRY_START:-}" ]; then
  say "would start: $BIN${FIRST:+ <first question>}"
  [ -z "$FIRST" ] || say "$FIRST"
elif [ -z "${EXEC_DESK_NO_START:-}" ] && [ -t 1 ] && (: </dev/tty) 2>/dev/null; then
  if [ -n "$FIRST" ]; then
    say "Opening the desk. It starts with a few questions about the project."
    exec "$BIN" "$FIRST" </dev/tty
  fi
  say "Opening the desk."
  exec "$BIN" </dev/tty
fi
