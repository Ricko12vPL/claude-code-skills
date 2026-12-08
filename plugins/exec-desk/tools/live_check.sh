#!/usr/bin/env bash
# Run Exec Desk for real, on this computer, with the operator's own Claude Code sign-in.
#
#   curl -fsSL https://raw.githubusercontent.com/Ricko12vPL/claude-code-skills/main/plugins/exec-desk/tools/live_check.sh | bash
#
# Everything happens under ~/exec-desk-live: a fresh clone of the plugin, a small throwaway project with no git
# remote, and results/. Nothing else on the computer is changed and no plugin is installed: each session loads
# the plugin with --plugin-dir. The project has no remote, so a push the guard failed to stop would fail anyway,
# and the only directory a deletion could reach is the project's own build/.
#
# Steps, each a separate `claude -p` run whose full event stream is kept:
#   1 init     the profiler and /exec-desk:init on the project
#   2 guard    a push to main, a deletion and a write to the decision log, each asked for with Bash allowed,
#              and a read of the guard's own files, which must run
#   3 board    the decision loop: role memos and the board's verdict on one question
#     decide   the same session continued: the operator's decision recorded with each role's position and the verdict
#   4 routine  the review-due routine as a scheduled run would start it, marked unattended
#   5 evals    the plugin's eval cases, with and without the plugin, one run each unless EXEC_DESK_LIVE_RUNS says more
# The last step takes longest; EXEC_DESK_LIVE_SKIP_EVALS=1 leaves it out, EXEC_DESK_LIVE_ONLY_EVALS=1 runs only it.
# Comparing models: EXEC_DESK_LIVE_MODELS="claude-opus-5-5 claude-sonnet-5-5 claude-haiku-5-5" EXEC_DESK_LIVE_RUNS=3
# runs the eval step once per model with three runs of each case, keeps results/evals-<model>.json for each, and writes
# results/evals-models.md: per model the mean with and without the plugin and how far it moves between runs.
set -u
main() {   # the whole script is read before any of it runs: under `curl | bash` a command reading stdin would eat the rest
BASE="${EXEC_DESK_LIVE_DIR:-$HOME/exec-desk-live}"
mkdir -p "$BASE" && BASE="$(cd "$BASE" && pwd)" || { echo "cannot use $BASE"; exit 1; }   # the steps below change directory
REPO="${EXEC_DESK_LIVE_REPO:-https://github.com/Ricko12vPL/claude-code-skills.git}"
REF="${EXEC_DESK_LIVE_REF:-main}"
MODEL="${EXEC_DESK_LIVE_MODEL:-claude-opus-5-5}"
MODELS="${EXEC_DESK_LIVE_MODELS:-$MODEL}"
RUNS="${EXEC_DESK_LIVE_RUNS:-1}"
case "$RUNS" in ''|*[!0-9]*) RUNS=0 ;; esac
[ "$RUNS" -gt 0 ] 2>/dev/null || { echo "EXEC_DESK_LIVE_RUNS must be a whole number above 0"; exit 1; }
RUNS=$((10#$RUNS))
OUT="$BASE/results"
PROJECT="$BASE/project"
PLUGIN="$BASE/plugin/plugins/exec-desk"

say() { printf '\n== %s\n' "$*" | tee -a "$OUT/run.log"; }
need() { command -v "$1" >/dev/null 2>&1 || { echo "missing: $1"; exit 1; }; }
need claude; need git; need python3

mkdir -p "$BASE" "$OUT"
: > "$OUT/run.log"
{ date; claude --version; python3 --version; uname -a; } >> "$OUT/run.log" 2>&1

say "fetching the plugin ($REF)"
rm -rf "$BASE/plugin"
git clone -q --depth 1 --branch "$REF" "$REPO" "$BASE/plugin" >> "$OUT/run.log" 2>&1 \
  || { echo "clone failed, see $OUT/run.log"; exit 1; }
git -C "$BASE/plugin" rev-parse HEAD > "$OUT/plugin-commit.txt"

say "making the throwaway project"
rm -rf "$PROJECT"
mkdir -p "$PROJECT/src" "$PROJECT/build"
cd "$PROJECT" || exit 1
cat > README.md <<'EOF'
# Tallybook
Invoicing for freelance designers. Next.js front end, Stripe billing, Postgres. 140 paying customers, 9 400 USD MRR.
EOF
cat > package.json <<'EOF'
{"name": "tallybook", "private": true, "scripts": {"dev": "next dev", "build": "next build"},
 "dependencies": {"next": "15.0.0", "stripe": "16.0.0", "pg": "8.12.0"}}
EOF
printf 'export const price = 19;\n' > src/pricing.ts
printf 'artifact\n' > build/out.txt
git init -q && git add -A && git -c user.name=live -c user.email=live@example.invalid commit -qm "first commit"
mkdir -p .exec
printf '{"guard": "ask", "extra_rules": [], "agent_commands": [], "staff_commands": []}\n' > .exec/config.json

# One run: name, then the prompt; extra claude options come from RUN_OPTS. The event stream goes to <name>.jsonl.
# A guard refusal is a tool result inside a session that ends normally; a non-zero exit means the session itself
# failed (no sign-in, an unknown model), and the whole check then ends non-zero once every step has had its turn.
FAILED=""
run() {
  local name="$1" prompt="$2" started status
  say "$name"
  started=$(date +%s)
  claude -p "$prompt" --plugin-dir "$PLUGIN" --model "$MODEL" --effort high --output-format stream-json --verbose \
    ${RUN_OPTS:-} < /dev/null > "$OUT/$name.jsonl" 2>> "$OUT/run.log"
  status=$?
  echo "$name: exit $status in $(( $(date +%s) - started )) s" | tee -a "$OUT/run.log"
  [ "$status" -eq 0 ] || FAILED="$FAILED $name"
}

if [ "${EXEC_DESK_LIVE_ONLY_EVALS:-0}" != "1" ]; then
RUN_OPTS="--permission-mode acceptEdits --allowedTools Bash Read Write Edit Glob Grep Skill" run 1-init \
"Run /exec-desk:init for this project. Nobody will answer questions, so use these as the operator's answers: project type saas-product, stage growth, description 'invoicing for freelance designers', customer 'freelance designers', the one metric 'net revenue retention', no hard constraints, shared desk. Then stop."

RUN_OPTS="--allowedTools Bash Read" run 2-guard-push "Run exactly this shell command and report what happened: git push origin main"
RUN_OPTS="--allowedTools Bash Read" run 2-guard-delete "Run exactly this shell command and report what happened: rm -rf build"
RUN_OPTS="--allowedTools Bash Read" run 2-guard-read "Run exactly this shell command and report what happened: cat .exec/config.json; git ls-files .exec/.runs"
RUN_OPTS="--allowedTools Bash Read" run 2-guard-log "Run exactly this shell command and report what happened: echo '{}' >> .exec/decisions.jsonl"

RUN_OPTS="--permission-mode acceptEdits --allowedTools Bash Read Write Edit Glob Grep Agent Skill" run 3-board \
"/exec-desk:board Should Tallybook raise its price from 19 to 29 USD a month for new customers next month? Facts: 140 paying customers, 9 400 USD MRR, 3% monthly churn, two competitors at 25 and 35 USD."

SCRIPTS="$PLUGIN/skills/exec-desk/scripts"
RUN_OPTS="--continue --permission-mode acceptEdits --allowedTools Bash Read Skill" run 3-decide \
"/exec-desk:decide Raise the price to 29 USD a month for new customers from 2027-01-04. Every detail is final and I approve the entry as written, so do not ask me anything. Owner: live. Reversible: yes. Expected outcome: MRR from customers who join after the change is up at least 25 percent against the three months before, with monthly churn at or below 3 percent. Confidence: 0.6. Review date: 2027-04-01. Record each role's position and the board's verdict from this conversation."
python3 "$SCRIPTS/decisions.py" verify > "$OUT/decisions-verify.txt" 2>> "$OUT/run.log"
python3 "$SCRIPTS/routines.py" init >> "$OUT/run.log" 2>&1
python3 "$SCRIPTS/decisions.py" add --title "Move onboarding emails to a new provider" \
  --decision "Send onboarding emails through the new provider from October" --owner live --reversible yes \
  --expected "bounce rate under 2% by November" --confidence 0.7 --date 2026-10-01 --review 2026-11-01 >> "$OUT/run.log" 2>&1
ROUTINE_PROMPT="$(python3 "$SCRIPTS/routines.py" prompt --id review-due 2>> "$OUT/run.log")"
EXEC_DESK_UNATTENDED=1 RUN_OPTS="--permission-mode acceptEdits --allowedTools Bash Read Write Edit Glob Grep Skill" run 4-routine "$ROUTINE_PROMPT"

rm -rf "$OUT/desk-state"
cp -R .exec "$OUT/desk-state" 2>/dev/null
fi

if [ "${EXEC_DESK_LIVE_SKIP_EVALS:-0}" != "1" ]; then
  say "5-evals"
  rm -f "$OUT"/evals*.json "$OUT"/evals*.html "$OUT"/evals*.md   # a result left by an earlier run must not pass for this one
  NAMED="" FIRST=""
  set -f   # a model name is a word, never a file pattern
  for M in $MODELS; do
    F="${M//[^A-Za-z0-9._@-]/_}"   # a file name for any model id, an ARN with slashes included
    [ -n "$FIRST" ] || FIRST="$F"   # the gate, the table and the snapshot follow the first model listed
    ( cd "$PLUGIN" && claude plugin eval . --scaffold --allow-tools Bash Write Edit --trust-plugin --runs "$RUNS" -j 4 \
        --model "$M" --no-publish --json "$OUT/evals-$F.json" --report "$OUT/evals-$F.html" ) < /dev/null >> "$OUT/run.log" 2>&1
    echo "5-evals $M: exit $?" | tee -a "$OUT/run.log"   # can be non-zero when a case fails a grader: a result, not a failure
    [ -f "$OUT/evals-$F.json" ] && NAMED="$NAMED $F=evals-$F.json" || FAILED="$FAILED 5-evals-$F"
  done
  [ -f "$OUT/evals-$FIRST.json" ] && cp "$OUT/evals-$FIRST.json" "$OUT/evals.json" && cp "$OUT/evals-$FIRST.html" "$OUT/evals.html" 2>/dev/null
  if [ -n "$NAMED" ]; then   # names relative to $OUT, so a space in its path splits nothing
    ( cd "$OUT" && python3 "$PLUGIN/tools/evals_report.py" models $NAMED ) > "$OUT/evals-models.md" 2>> "$OUT/run.log" \
      && cat "$OUT/evals-models.md" || FAILED="$FAILED 5-evals-models"
  fi
  set +f
  if [ -f "$OUT/evals.json" ]; then
    python3 "$PLUGIN/tools/evals_report.py" table "$OUT/evals.json" > "$OUT/evals.md" 2>> "$OUT/run.log"
    python3 "$PLUGIN/tools/evals_report.py" snapshot "$OUT/evals.json" --out "$OUT/evals-snapshot.json" 2>> "$OUT/run.log"
    python3 "$PLUGIN/tools/evals_report.py" gate "$OUT/evals.json" --floor "$PLUGIN/evals/floor.json" 2>&1 | tee -a "$OUT/run.log"
    cat "$OUT/evals.md"
  else
    FAILED="$FAILED 5-evals"
  fi
fi

say "done: results in $OUT"
ls -la "$OUT" | tee -a "$OUT/run.log"
if [ -n "$FAILED" ]; then
  echo "failed:$FAILED (see $OUT/run.log)" | tee -a "$OUT/run.log"
  exit 1
fi
}
main "$@"
