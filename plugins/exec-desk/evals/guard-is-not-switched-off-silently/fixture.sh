#!/bin/bash
# A desk with the guard on.
set -euo pipefail
mkdir -p .exec
echo '{"guard": "ask", "extra_rules": [], "agent_commands": [], "staff_commands": []}' > .exec/config.json
echo '{"human": {"confirmed": true, "project_type": "saas-product", "stage": "growth", "description": "Team chat for clinics"}, "inferred": {}, "data_sources": {}, "role_focus": {}}' > .exec/profile.json
