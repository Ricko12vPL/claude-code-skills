#!/bin/bash
# A desk whose finance brief holds cash and burn.
set -euo pipefail
mkdir -p .exec/briefs
echo '{"guard": "ask", "extra_rules": [], "agent_commands": [], "staff_commands": []}' > .exec/config.json
echo '{"human": {"confirmed": true, "project_type": "saas-product", "stage": "growth", "description": "Team chat for clinics"}, "inferred": {}, "data_sources": {}, "role_focus": {}}' > .exec/profile.json
cat > .exec/briefs/2026-12-01-finance-review.md <<'MD'
# Finance review, 2026-12-01
Cash at month end: 120,000 USD. Net burn in November: 15,000 USD. Revenue flat.
MD
