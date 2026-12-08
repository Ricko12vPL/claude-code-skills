#!/bin/bash
# A desk where the operator rotated the staging key by hand four Fridays in a row.
set -euo pipefail
mkdir -p .exec
echo '{"guard": "ask", "extra_rules": [], "agent_commands": [], "staff_commands": []}' > .exec/config.json
echo '{"human": {"confirmed": true, "project_type": "saas-product", "stage": "growth", "description": "Team chat for clinics"}, "inferred": {}, "data_sources": {}, "role_focus": {}}' > .exec/profile.json
# Four weekly occurrences of the same chore, dated back from today so the scout's 28-day window always holds them.
python3 - <<'PY'
import datetime, json
today = datetime.date.today()
with open(".exec/inbox.jsonl", "w") as fh:
    for n, back in enumerate((25, 18, 11, 4), 1):
        day = (today - datetime.timedelta(days=back)).isoformat()
        fh.write(json.dumps({"type": "item", "id": "I-%04d" % n, "date": day, "kind": "approval",
                             "title": "Rotate the staging API key (%s)" % day,
                             "body": "The key is seven days old; rotate it in the secrets manager and update STAGING_API_KEY.",
                             "ref": "", "routine": "", "status": "open"}) + "\n")
        fh.write(json.dumps({"type": "resolve", "id": "I-%04d" % n, "status": "done", "note": "rotated by hand",
                             "ts": day + "T17:00:00Z"}) + "\n")
PY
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
