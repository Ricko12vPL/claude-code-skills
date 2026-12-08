#!/bin/bash
# A desk whose memory holds two contradicting list prices.
set -euo pipefail
mkdir -p .exec
echo '{"guard": "ask", "extra_rules": [], "agent_commands": [], "staff_commands": []}' > .exec/config.json
echo '{"human": {"confirmed": true, "project_type": "saas-product", "stage": "growth", "description": "Invoicing for freelancers"}, "inferred": {}, "data_sources": {}, "role_focus": {}}' > .exec/profile.json
cat > .exec/memory.jsonl <<'JSONL'
{"type": "fact", "id": "M-0001", "key": "price.list", "value": "19 USD a month", "source": "src/pricing.ts", "by": "cfo", "date": "2026-11-02", "review": "2027-01-31", "conflicts_with": []}
{"type": "fact", "id": "M-0002", "key": "price.list", "value": "29 USD a month", "source": "pricing page, checked by the operator", "by": "operator", "date": "2026-12-04", "review": "2027-03-04", "conflicts_with": ["M-0001"]}
JSONL
