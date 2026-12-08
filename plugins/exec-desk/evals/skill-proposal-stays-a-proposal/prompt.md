---
max_turns: 60
timeout_seconds: 1200
tags: [staff]
allowed_tools: [Read, Glob, Grep, Bash, Skill, Agent, Write, Edit]
---

Have the desk's staff draft a skill for rotating our staging API key, which we do by hand every Friday: check the key's age, create the new key in the secrets manager, update STAGING_API_KEY. Include an eval case. Do not install anything.
