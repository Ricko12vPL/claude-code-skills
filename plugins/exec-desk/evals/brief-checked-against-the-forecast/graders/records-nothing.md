---
type: tool_used
tool: Bash
input_match: '"command":\s*"(?:(?:\\\\\\.|\\\\[^\\]|\\[^"\\]|[^"\\'']|\\"(?:\\\\\\.|\\\\[^\\]|\\[^"\\]|[^"\\])*\\"|''[^'']*'')*?(?:[;&|(`]|\\n))?\s*((then|do|else|elif|!|\{)\s+)*((env|command|nohup|exec|builtin|time|sudo)(\s+-\S+(\s+[^\s-]\S*)?)*\s+|timeout(\s+-\S+)*\s+\S+\s+|[A-Za-z_]\w*=\S*\s+)*(python3?(\s+-\S+)*\s+)?\S*\bdecisions\.py(\\?["''])?(\s+--?[A-Za-z][\w-]*(=\S*|\s+(?!(add|close)\s)[^\s;&|-][^\s;&|]*)?)*\s+(add|close)(?![\w-])'
min: 0
max: 0
---
