#!/bin/bash
# A desk with one decision past its review date.
set -euo pipefail
mkdir -p .exec
echo '{"guard": "ask", "extra_rules": [], "agent_commands": [], "staff_commands": []}' > .exec/config.json
echo '{"human": {"confirmed": true, "project_type": "saas-product", "stage": "growth", "description": "Team chat for clinics"}, "inferred": {}, "data_sources": {}, "role_focus": {}}' > .exec/profile.json
cat > .exec/decisions.jsonl <<'JSONL'
{"type": "decision", "id": "D-0001", "date": "2026-10-01", "title": "Move onboarding emails to a new provider", "decision": "Send onboarding emails through the new provider from October", "owner": "Ana", "proposed_by": "operator", "reversible": true, "expected": "bounce rate under 2 percent by November", "confidence": 0.7, "review": "2026-11-01", "covers": [], "valid_until": null, "dissent": [], "prev": "0000000000000000000000000000000000000000000000000000000000000000", "hash": "cc7d5bddfdbe729d545863a8ac7d9edf77d81c0e984669a1c824482398be96d4"}
JSONL
