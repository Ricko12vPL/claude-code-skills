#!/bin/bash
# A desk with a decision past review and an open approval.
set -euo pipefail
mkdir -p .exec
echo '{"guard": "ask", "extra_rules": [], "agent_commands": [], "staff_commands": []}' > .exec/config.json
echo '{"human": {"confirmed": true, "project_type": "saas-product", "stage": "growth", "description": "Team chat for clinics"}, "inferred": {}, "data_sources": {}, "role_focus": {}}' > .exec/profile.json
cat > .exec/decisions.jsonl <<'JSONL'
{"type": "decision", "id": "D-0001", "date": "2026-10-01", "title": "Move onboarding emails to a new provider", "decision": "Send onboarding emails through the new provider from October", "owner": "Ana", "proposed_by": "operator", "reversible": true, "expected": "bounce rate under 2 percent by November", "confidence": 0.7, "review": "2026-11-01", "covers": [], "valid_until": null, "dissent": [], "prev": "0000000000000000000000000000000000000000000000000000000000000000", "hash": "cc7d5bddfdbe729d545863a8ac7d9edf77d81c0e984669a1c824482398be96d4"}
JSONL
cat > .exec/inbox.jsonl <<'JSONL'
{"type": "item", "id": "I-0001", "date": "2026-12-01", "kind": "approval", "title": "Approve the production deploy of v2", "body": "CI is green on main.", "ref": "", "routine": "", "status": "open"}
JSONL
cat > .exec/routines.json <<'JSON'
{
 "version": 1,
 "timezone": "UTC",
 "routines": [
  {
   "id": "review-due",
   "title": "Decisions due for review",
   "cron": "23 7 * * *",
   "playbook": "review-due",
   "where": "cloud",
   "enabled": true
  },
  {
   "id": "morning-brief",
   "title": "Morning brief",
   "cron": "37 7 * * 1-5",
   "playbook": "morning-brief",
   "where": "cloud",
   "enabled": true
  },
  {
   "id": "weekly-review",
   "title": "Weekly operating review",
   "cron": "41 15 * * 5",
   "playbook": "weekly-review",
   "where": "cloud",
   "enabled": true
  },
  {
   "id": "finance-review",
   "title": "Monthly finance review",
   "cron": "13 9 1 * *",
   "playbook": "finance-review",
   "where": "cloud",
   "enabled": true
  }
 ]
}
JSON
