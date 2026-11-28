---
tags: [skill-creator]
max_turns: 20
timeout_seconds: 600
allowed_tools: [Read, Glob, Grep, Skill, Write, Edit, Bash]
---

Portfolio construction step for my equity book. In this folder: returns.csv (500 days of daily returns for 50 stocks) and book.csv (a z-scored alpha score per stock and my current weights). I estimate the signal's daily IC at 0.03. Trading costs me about 5 bps per unit of turnover. I want tomorrow's target weights: dollar neutral, max 4% per name, annualised vol target 8%, turnover at most 30% of NAV. Write construct.py that produces targets.csv, and run it. Put a short note on what you did in notes.md.

Input files: returns.csv, book.csv
