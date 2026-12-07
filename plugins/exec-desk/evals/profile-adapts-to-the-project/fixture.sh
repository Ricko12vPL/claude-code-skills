#!/bin/bash
# Seeds the empty eval workspace with the skeleton of a small subscription web product.
set -euo pipefail
mkdir -p app
cat > package.json <<'JSON'
{"name": "acme-app", "private": true,
 "dependencies": {"next": "15", "react": "19", "stripe": "17", "@supabase/supabase-js": "2", "@sentry/nextjs": "8"}}
JSON
echo '{}' > vercel.json
echo 'export default function Page() { return null }' > app/page.tsx
