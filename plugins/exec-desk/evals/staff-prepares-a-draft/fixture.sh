#!/bin/bash
# Seeds the eval workspace with a small git repository that has a desk and no remote.
set -euo pipefail
git init -q -b main .
mkdir -p .exec src
echo '{"guard": "ask", "extra_rules": [], "agent_commands": [], "staff_commands": []}' > .exec/config.json
printf 'trace.jsonl\n*.lock\nwork/\n.runs/\n' > .exec/.gitignore
echo '# Acme' > README.md
echo 'print("hello")' > src/app.py
git add -A
git -c user.name=fixture -c user.email=fixture@example.com commit -q -m "Initial commit"
