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

main() {

MARKETPLACE_SOURCE="Ricko12vPL/claude-code-skills"
MARKETPLACE="ricko12vpl-skills"
PLUGIN="exec-desk@$MARKETPLACE"
NAME="${EXEC_DESK_NAME:-exd}"

say() { printf '%s\n' "$*"; }
die() { printf 'exec-desk: %s\n' "$*" >&2; exit 1; }

command -v claude >/dev/null 2>&1 || die "Claude Code is not installed (no 'claude' command). Install it, then run this again."
python3 -c 'import sys' >/dev/null 2>&1 || die "python3 is missing or not set up. On a Mac: xcode-select --install, then run this again"
git --version >/dev/null 2>&1 || die "git is missing or not set up. On a Mac: xcode-select --install, then run this again"
HERE=$(pwd -P)
case "$HERE" in
  "$(cd "$HOME" && pwd -P)"|/|/Users|/home|"$(cd "$HOME" && pwd -P)/Desktop"|"$(cd "$HOME" && pwd -P)/Documents"|"$(cd "$HOME" && pwd -P)/Downloads")
    die "run this from your project's folder, not from $HERE (cd ~/path/to/your-project first)" ;;
esac
TOP=$(git rev-parse --show-toplevel 2>/dev/null || true)
if [ -n "$TOP" ] && [ "$(cd "$TOP" && pwd -P)" != "$HERE" ]; then
  die "this folder is inside the git repository $TOP; run this from $TOP, so the plugin and the desk share one folder"
fi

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
if not isinstance(rows, list):
    sys.exit(0)
here = os.path.realpath(os.getcwd())
mine = [r for r in rows if isinstance(r, dict) and r.get("id") == sys.argv[1] and isinstance(r.get("installPath"), str)]
def elsewhere(r):
    p = r.get("projectPath")
    return not (isinstance(p, str) and os.path.realpath(p) == here)
mine.sort(key=elsewhere)
print(mine[0]["installPath"] if mine else "")
' "$PLUGIN")
[ -n "$ROOT" ] && [ -f "$ROOT/scripts/install_launcher.py" ] || die "the plugin is installed but its folder was not found; run: claude plugin list"

say "[2/4] Project profile, settings and history in .exec/"
STATE_BRANCH="claude/exec-desk-state"
git_quiet() { GIT_TERMINAL_PROMPT=0 GCM_INTERACTIVE=never GIT_SSH_COMMAND="${GIT_SSH_COMMAND:-ssh} -o BatchMode=yes" git "$@"; }
if [ ! -e .exec ] && [ -n "$TOP" ] && [ -z "$(git ls-files .exec)" ] && git_quiet ls-remote --exit-code --heads origin "$STATE_BRANCH" >/dev/null 2>&1; then
  if git_quiet fetch -q origin "$STATE_BRANCH" 2>/dev/null && git cat-file -e "FETCH_HEAD:.exec/profile.json" 2>/dev/null \
     && [ -z "$(git ls-tree -r FETCH_HEAD -- .exec | grep -v -e '^100644 ' -e '^100755 ')" ] \
     && git restore --source=FETCH_HEAD --worktree -- .exec ':(exclude).exec/config.json' ':(exclude).exec/decisions.jsonl' ':(exclude).exec/history.md' 2>/dev/null; then
    EXCLUDE=$(git rev-parse --git-path info/exclude)
    mkdir -p "$(dirname "$EXCLUDE")"
    [ -f "$EXCLUDE" ] && grep -qxF '.exec/' "$EXCLUDE" || printf '%s\n' '.exec/' >> "$EXCLUDE"
    say "      took the desk's state from the branch $STATE_BRANCH, without its settings and decision log;"
    say "      .exec/ is kept out of commits on this computer (.git/info/exclude; remove the line to undo)"
  fi
fi
python3 "$ROOT/skills/exec-desk/scripts/profile_project.py" --root . >/dev/null
[ -f .exec/config.json ] || printf '%s\n' '{"guard": "ask", "extra_rules": [], "agent_commands": [], "staff_commands": []}' > .exec/config.json
touch .exec/.gitignore
[ ! -s .exec/.gitignore ] || [ -z "$(tail -c 1 .exec/.gitignore)" ] || printf '\n' >> .exec/.gitignore
for line in trace.jsonl '*.lock' work/ .runs/ history.md drafts/posts/ reviews/; do
  grep -qxF "$line" .exec/.gitignore || printf '%s\n' "$line" >> .exec/.gitignore
done

HISTORY=$(CLAUDE_PROJECT_DIR="$HERE" python3 "$ROOT/skills/exec-desk/scripts/history.py" 2>/dev/null | python3 -c 'import json, sys; print(json.load(sys.stdin)["sessions"])' 2>/dev/null || echo 0)
say "      .exec/history.md holds $HISTORY past Claude Code sessions in this project"

say "[3/4] The command $NAME"
OUT=$(python3 "$ROOT/scripts/install_launcher.py" --name "$NAME") || die "could not install the command $NAME; to use another name: curl -fsSL <this script's address> | EXEC_DESK_NAME=xd sh"
BIN=$(printf '%s' "$OUT" | python3 -c 'import json, sys; print(json.load(sys.stdin)["path"])')
ON_PATH=$(printf '%s' "$OUT" | python3 -c 'import json, sys; print("yes" if json.load(sys.stdin)["on_path"] else "no")')
if [ "$ON_PATH" = "no" ]; then
  case "${SHELL:-}" in
    */bash) if [ -f "$HOME/.bash_profile" ] || [ ! -f "$HOME/.profile" ]; then RC="$HOME/.bash_profile"; else RC="$HOME/.profile"; fi ;;
    */zsh|"") RC="${ZDOTDIR:-$HOME}/.zshrc" ;;
    *) RC="" ;;
  esac
  LINE='export PATH="$HOME/.local/bin:$PATH"'
  if [ -z "$RC" ]; then
    say "      ~/.local/bin is not on your PATH; add it in your shell's settings, or start the desk with $BIN"
  elif [ -f "$RC" ] && grep -qxF "$LINE" "$RC"; then
    say "      ~/.local/bin is on your PATH in $RC; new terminal windows pick it up"
  else
    if [ -s "$RC" ] && [ -n "$(tail -c 1 "$RC")" ]; then printf '\n' >> "$RC"; fi
    printf '\n# added by the Exec Desk installer\n%s\n' "$LINE" >> "$RC"
    say "      added ~/.local/bin to your PATH in $RC; new terminal windows pick it up"
  fi
fi

say "[4/4] Done. From now on, in this folder: $NAME, or $NAME \"your question\""
CONFIRMED=$(python3 -c 'import json; print("yes" if (json.load(open(".exec/profile.json")).get("human") or {}).get("confirmed") is True else "no")' 2>/dev/null || echo no)
FIRST=""
if [ "$CONFIRMED" = "no" ]; then
  FIRST="First ask me in one message: the project type (one of saas-product, research, trading-research, library, internal-tool, content-site), the stage, a one-line description, who the customer or reader is, the one metric that matters, and any hard constraints. Write my answers under human in .exec/profile.json with confirmed set to true, run profile_project.py --root . again, and create .exec/company.md from my answers if it does not exist."
fi
if [ ! -s .exec/memory.jsonl ]; then
  KNOW="et to know this project: read its own notes (CLAUDE.md, README and ARCHITECTURE files where they exist), its recent history (git log --since=4.months --oneline), my past Claude Code sessions in this project in .exec/history.md, and any briefs and inbox items in .exec/. Save the facts that will still hold next month, such as decisions, priorities, open problems and constraints, with memory.py add, each with its source; never save a key, token or password. Then tell me briefly what you now know, what you cannot see, and three decisions worth discussing now."
  if [ -n "$FIRST" ]; then FIRST="$FIRST Then g$KNOW"; else FIRST="G$KNOW"; fi
fi
if [ -n "${EXEC_DESK_DRY_START:-}" ]; then
  say "would start: $BIN${FIRST:+ <first question>}"
  [ -z "$FIRST" ] || say "$FIRST"
elif [ -z "${EXEC_DESK_NO_START:-}" ] && [ -t 1 ] && (: </dev/tty) 2>/dev/null; then
  if [ -n "$FIRST" ]; then
    say "Opening the desk. It starts by getting to know the project."
    exec "$BIN" "$FIRST" </dev/tty
  fi
  say "Opening the desk."
  exec "$BIN" </dev/tty
fi
}

main "$@"
