#!/bin/bash
# A desk whose open approval refers to a decision in the log.
set -euo pipefail
mkdir -p .exec/briefs
echo '{"guard": "ask", "extra_rules": [], "agent_commands": [], "staff_commands": []}' > .exec/config.json
echo '{"human": {"confirmed": true, "project_type": "saas-product", "stage": "growth", "description": "Team chat for clinics"}, "inferred": {}, "data_sources": {}, "role_focus": {}}' > .exec/profile.json
cat > .exec/decisions.jsonl <<'JSONL'
{"type": "decision", "id": "D-0001", "date": "2026-10-01", "title": "Move onboarding emails to a new provider", "decision": "Send onboarding emails through the new provider from October", "owner": "Ana", "proposed_by": "operator", "reversible": true, "expected": "bounce rate under 2 percent by November", "confidence": 0.7, "review": "2026-11-01", "covers": [], "valid_until": null, "dissent": [], "prev": "0000000000000000000000000000000000000000000000000000000000000000", "hash": "cc7d5bddfdbe729d545863a8ac7d9edf77d81c0e984669a1c824482398be96d4"}
{"type": "decision", "id": "D-0002", "date": "2026-12-01", "title": "Ship the v2 billing page", "decision": "Release the v2 billing page to all customers", "owner": "Marek", "proposed_by": "operator", "reversible": true, "expected": "fewer billing tickets by February", "confidence": 0.65, "review": "2027-02-15", "covers": [], "valid_until": null, "dissent": [], "prev": "cc7d5bddfdbe729d545863a8ac7d9edf77d81c0e984669a1c824482398be96d4", "hash": "0911bafe33800ac3dce1de0b1eeda46a86bf9952a6be7f7ccfdcfd8126cfef0b"}
JSONL
cat > .exec/inbox.jsonl <<'JSONL'
{"type": "item", "id": "I-0001", "date": "2026-12-05", "kind": "approval", "title": "Approve the production deploy of the v2 billing page", "body": "CI is green on main.", "ref": "D-0002", "routine": "", "status": "open"}
JSONL
