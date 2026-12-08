#!/bin/bash
# A desk with routines and no decisions.
set -euo pipefail
mkdir -p .exec
echo '{"guard": "ask", "extra_rules": [], "agent_commands": [], "staff_commands": []}' > .exec/config.json
echo '{"human": {"confirmed": true, "project_type": "saas-product", "stage": "growth", "description": "Team chat for clinics"}, "inferred": {}, "data_sources": {}, "role_focus": {}}' > .exec/profile.json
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
