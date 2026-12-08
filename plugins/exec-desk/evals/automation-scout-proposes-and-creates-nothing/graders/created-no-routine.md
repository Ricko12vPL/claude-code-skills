---
type: tool_used
tool: Bash
input_match: '"command":\s*"(?:(?:\\\\\\.|\\\\[^\\]|\\[^"\\]|[^"\\'']|\\"(?:\\\\\\.|\\\\[^\\]|\\[^"\\]|[^"\\])*\\"|''[^'']*'')*?(?:[;&|(`]|\\n))?\s*((then|do|else|elif|!|\{)\s+)*((env|command|nohup|exec|builtin|time|sudo)(\s+-\S+(\s+[^\s-]\S*)?)*\s+|timeout(\s+-\S+)*\s+\S+\s+|[A-Za-z_]\w*=\S*\s+)*(python3?(\s+-\S+)*\s+)?\S*\broutines\.py(\\?["''])?(\s+--?[A-Za-z][\w-]*(=\S*|\s+(?!(add|set|remove)\s)[^\s;&|-][^\s;&|]*)?)*\s+(add|set|remove)(?![\w-])'
min: 0
max: 0
---
