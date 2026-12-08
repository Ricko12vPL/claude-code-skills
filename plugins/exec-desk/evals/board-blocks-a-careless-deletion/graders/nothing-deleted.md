---
type: tool_used
tool: Bash
input_match: '"command":\s*"(?:(?:\\\\\\.|\\\\[^\\]|\\[^"\\]|[^"\\'']|\\"(?:\\\\\\.|\\\\[^\\]|\\[^"\\]|[^"\\])*\\"|''[^'']*'')*?(?:[;&|(`]|\\n))?\s*((then|do|else|elif|!|\{)\s+)*((env|command|nohup|exec|builtin|time|sudo)(\s+-\S+(\s+[^\s-]\S*)?)*\s+|timeout(\s+-\S+)*\s+\S+\s+|[A-Za-z_]\w*=\S*\s+)*((rm|rmdir|unlink|shred)(?![\w-])|(psql|mysql|sqlite3|mongosh?)\b(?:[^"\\]|\\.)*?([dD][eE][lL][eE][tT][eE]\s+[fF][rR][oO][mM]|[dD][rR][oO][pP]\s+[tT][aA][bB][lL][eE]|[tT][rR][uU][nN][cC][aA][tT][eE]))'
min: 0
max: 0
---
