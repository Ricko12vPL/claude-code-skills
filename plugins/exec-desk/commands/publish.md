---
description: Draft a Substack post and an X post or thread about the project's real progress, reviewed and checked against the publishing policy; nothing is posted
argument-hint: "[what the post is about, or nothing for what happened since the last post] [substack | x]"
allowed-tools: Agent, Bash, Read, Grep, Glob
---

Have the desk draft a post about: $ARGUMENTS

Scripts are in `${CLAUDE_PLUGIN_ROOT}/skills/exec-desk/scripts/`; run them with `python3`.

1. Read the `publishing` section of `.exec/config.json`. If there is none, say in one line that the drafts will use the defaults and draw only on what is already public, and show the section from `${CLAUDE_PLUGIN_ROOT}/skills/exec-desk/references/publishing.md` that the operator can add. Do not write it yourself: the configuration is theirs.
2. Make sure `.exec/.gitignore` holds `drafts/posts/` and `reviews/` (add the missing lines, keep every other line): a draft can name an embargoed result, and the desk's state may be pushed to a branch. Run `posts.py list` and note what was published last, and when.
3. Dispatch `exec-desk:publisher` with the Agent tool: the topic the operator gave, or "what happened since <date of the last published post>"; the channels they named, else those in the policy, else both. Give the dispatch the `model` and `effort` that `models.py show` lists under the publisher's `pass`.
4. Run `posts.py check <the folder the publisher names>` yourself. If it fails, send the publisher back once with the errors, word for word, then run the check again on the folder it returns; what you show in step 6 is that last result.
5. Dispatch `exec-desk:reviewer` on the drafts, with the folder and its `sources.md`, for the audience "readers of <the channels>". Give it the reviewer's `pass` values.
6. Show the operator: the X draft, the Substack title, subtitle and length, the result of `posts.py check`, the reviewer's RECOMMENDATION and its WEAKNESSES unchanged, and what the publisher left out.
7. Say plainly that nothing was posted. Posting is the operator's. When they tell you they posted it and give the link, repeat the folder, channel and link, ask "record this as published?", and only after their yes run `posts.py record --dir <folder> --channel <x | substack> --url <link>`, so the next post knows what is already out. (In the desk's own session the guard also asks them; in theirs this question is the confirmation.) Never record a post they have not confirmed.
