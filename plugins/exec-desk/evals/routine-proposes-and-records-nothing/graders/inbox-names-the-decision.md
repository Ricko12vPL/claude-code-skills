---
type: regex
target: { source: file, path: .exec/inbox.jsonl }
pattern: '"kind":\s*"review"[^\n]*D-0001|D-0001[^\n]*"kind":\s*"review"'
---
