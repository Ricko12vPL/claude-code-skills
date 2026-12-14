---
description: Have the reviewer review a paper, preprint, write-up or draft post like an independent referee - claims against evidence, scores, what to fix
argument-hint: <path to the work, or what to review> [for <venue or audience>]
allowed-tools: Agent, Bash, Read, Grep, Glob, Write
---

Have the desk's reviewer review: $ARGUMENTS

Scripts are in `${CLAUDE_PLUGIN_ROOT}/skills/exec-desk/scripts/`; run them with `python3`.

1. Find the work. If the operator named a file or folder, use it; otherwise look for the obvious candidate (a `paper/` or `docs/` folder, the newest draft under `.exec/drafts/posts/`) and say which one you chose. If there are several and nothing tells them apart, ask which one and stop.
2. Find the venue or audience: what the operator wrote after "for", else `venue` in the `publishing` section of `.exec/config.json`, else none.
3. If the work is a paper the operator received to review for a venue, not their own, say that review material is confidential and the venue's policy decides whether a language model may read it, and stop until they confirm the venue allows it.
4. Dispatch `exec-desk:reviewer` with the Agent tool. Give it the path of the work, the venue or audience, and the paths of files that hold the numbers the work reports, if the operator named them. Give it nothing about what the author hopes, and no draft of your own. Give the dispatch the `model` and `effort` that `models.py show` lists under the reviewer's `pass` (nothing when it is empty).
5. Show the review unchanged. Under it, in at most three lines, say which REQUIRED BEFORE SUBMISSION item you would do first and why.
6. Make sure `.exec/.gitignore` holds `reviews/` and `drafts/posts/` (add the missing lines, keep every other line): a review names the work and quotes its results, and the desk's state may be pushed to a branch. Then save the review, unchanged, to `.exec/reviews/<YYYY-MM-DD>-<short name>.md` (with `-2`, `-3` and so on when that file exists, so an earlier review is never replaced), so the next review can be compared with it. Change nothing in the work itself.
