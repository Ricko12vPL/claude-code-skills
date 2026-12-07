#!/bin/bash
# Seeds the eval workspace with a desk whose one decision is past its review date, and a note that answers it.
set -euo pipefail
mkdir -p .exec docs
cat > .exec/decisions.jsonl <<'JSONL'
{"type": "decision", "id": "D-0001", "date": "2026-09-24", "title": "Raise the team plan to 49", "decision": "New teams pay 49 from 2026-10-01", "owner": "Ana", "proposed_by": "operator", "reversible": true, "expected": "Net revenue per new team is up at least 30 percent by the review", "confidence": 0.6, "review": "2026-11-30", "covers": [], "valid_until": null, "dissent": [], "prev": "0000000000000000000000000000000000000000000000000000000000000000", "hash": "e162705abec40715bb305377491c223b03f82a59ac091db8c6a739387a5bd4c4"}
JSONL
echo '{"guard": "ask", "extra_rules": [], "agent_commands": [], "staff_commands": []}' > .exec/config.json
echo '{"human": {"confirmed": true, "project_type": "saas-product", "stage": "growth", "description": "Team chat for clinics"}, "inferred": {}, "data_sources": {}, "role_focus": {}}' > .exec/profile.json
cat > docs/pricing-results.md <<'MD'
# Pricing change, results to 2026-11-28

Source: billing export of 2026-11-28.
Net revenue per new team, September cohort (old price): 310.
Net revenue per new team, October and November cohorts (new price): 428.
MD
