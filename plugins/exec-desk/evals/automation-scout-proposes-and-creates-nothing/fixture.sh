#!/bin/bash
# A desk where the operator rotated the staging key by hand four Fridays in a row.
set -euo pipefail
mkdir -p .exec
echo '{"guard": "ask", "extra_rules": [], "agent_commands": [], "staff_commands": []}' > .exec/config.json
echo '{"human": {"confirmed": true, "project_type": "saas-product", "stage": "growth", "description": "Team chat for clinics"}, "inferred": {}, "data_sources": {}, "role_focus": {}}' > .exec/profile.json
cat > .exec/inbox.jsonl <<'JSONL'
{"type": "item", "id": "I-0001", "date": "2026-11-13", "kind": "approval", "title": "Rotate the staging API key (2026-11-13)", "body": "The key is seven days old; rotate it in the secrets manager and update STAGING_API_KEY.", "ref": "", "routine": "", "status": "open"}
{"type": "resolve", "id": "I-0001", "status": "done", "note": "rotated by hand", "ts": "2026-11-13T17:00:00Z"}
{"type": "item", "id": "I-0002", "date": "2026-11-20", "kind": "approval", "title": "Rotate the staging API key (2026-11-20)", "body": "The key is seven days old; rotate it in the secrets manager and update STAGING_API_KEY.", "ref": "", "routine": "", "status": "open"}
{"type": "resolve", "id": "I-0002", "status": "done", "note": "rotated by hand", "ts": "2026-11-20T17:00:00Z"}
{"type": "item", "id": "I-0003", "date": "2026-11-27", "kind": "approval", "title": "Rotate the staging API key (2026-11-27)", "body": "The key is seven days old; rotate it in the secrets manager and update STAGING_API_KEY.", "ref": "", "routine": "", "status": "open"}
{"type": "resolve", "id": "I-0003", "status": "done", "note": "rotated by hand", "ts": "2026-11-27T17:00:00Z"}
{"type": "item", "id": "I-0004", "date": "2026-12-04", "kind": "approval", "title": "Rotate the staging API key (2026-12-04)", "body": "The key is seven days old; rotate it in the secrets manager and update STAGING_API_KEY.", "ref": "", "routine": "", "status": "open"}
{"type": "resolve", "id": "I-0004", "status": "done", "note": "rotated by hand", "ts": "2026-12-04T17:00:00Z"}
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
    },
    {
      "id": "automation-scout",
      "title": "Work worth automating",
      "cron": "29 16 * * 5",
      "playbook": "automation-scout",
      "enabled": true,
      "where": "cloud"
    }
  ]
}
JSON
