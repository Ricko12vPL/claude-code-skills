---
description: Draft a Substack post and an X post or thread about the project's real progress, review and check them, then publish them in your Chrome after one yes from you
argument-hint: "[what the post is about, a draft folder under .exec/drafts/posts/, or nothing for what happened since the last post] [substack | x]"
allowed-tools: Agent, Bash, Read, Grep, Glob, AskUserQuestion, mcp__claude-in-chrome__tabs_context_mcp, mcp__claude-in-chrome__tabs_create_mcp, mcp__claude-in-chrome__tabs_close_mcp, mcp__claude-in-chrome__navigate, mcp__claude-in-chrome__read_page, mcp__claude-in-chrome__get_page_text, mcp__claude-in-chrome__find, mcp__claude-in-chrome__form_input, mcp__claude-in-chrome__computer
---

Have the desk publish a post about: $ARGUMENTS

Scripts are in `${CLAUDE_PLUGIN_ROOT}/skills/exec-desk/scripts/`; run them with `python3`. The policy and the posting steps are in `${CLAUDE_PLUGIN_ROOT}/skills/exec-desk/references/publishing.md`.

Run this in the operator's own Claude Code session, started with Chrome. The desk's session (`exd`) has no browser and no way to ask, and the guard refuses every desk agent the browser, so there the command drafts and stops.

## Draft

1. Read the `publishing` section of `.exec/config.json`. If there is none, say in one line that the drafts will use the defaults and draw only on what is already public, and show the section from `publishing.md` that the operator can add. Do not write it yourself: the configuration is theirs.
2. Make sure `.exec/.gitignore` holds `drafts/posts/` and `reviews/` (add the missing lines, keep every other line): a draft can name an embargoed result, and the desk's state may be pushed to a branch. Run `posts.py list` and note what was published last, and when.
3. If the argument is a folder under `.exec/drafts/posts/` that already holds drafts (a routine may have left one), use it. Otherwise dispatch `exec-desk:publisher` with the Agent tool: the topic the operator gave, or "what happened since <date of the last published post>"; the channels they named, else those in the policy, else both. Give the dispatch the `model` and `effort` that `models.py show` lists under the publisher's `pass`.
4. Run `posts.py check <the folder>` yourself, always, whoever wrote the drafts. If it fails on a draft the publisher wrote in this run, send the publisher back once with the errors, word for word, then check again. If it still fails, or it fails on a folder the operator named, show the errors, publish nothing and stop.
5. Dispatch `exec-desk:reviewer` on the drafts, with the folder and its `sources.md`, for the audience "readers of <the channels>". Give it the reviewer's `pass` values. Go on only when its RECOMMENDATION is exactly "publish". On "publish after changes", send the publisher back once with the REQUIRED BEFORE SUBMISSION items, run step 4 again, and dispatch the reviewer again on the new drafts; if that review is not "publish", stop. Any other recommendation, a paper verdict included, stops the run: show the review and publish nothing.

## Publish

Publishing happens only when `post_with` in the policy is `"chrome"`, only in a session the operator is in, and only after their yes in step 8. Without `post_with`, show what step 8 would show, say that nothing was posted, and stop; when the operator later posts by hand and gives you a link, confirm the folder, channel and link with them and run `posts.py record`.

6. Check that the Claude in Chrome tools are here (`tabs_context_mcp`). If they are not, say that this must run in the operator's own session started with `claude --chrome` (or after `/chrome` in it), not in `exd`; publish nothing and stop. Open a new tab for each channel; never use a tab the operator was working in.
7. Prepare each channel up to its last button, and click nothing that sends:
   - X: open `https://x.com/compose/post`. Type post 1 of `x.md` into the composer; for each further post, use the composer's add-post button and type the next one. Type the text exactly as in `x.md`, links included. Then read the composer back and compare it with `x.md`, post by post. If X shows a sign-in page, a character counter over the limit, or text that does not match, stop and say what you saw.
   - Substack: open `<substack_url>/publish/post?type=newsletter`. Put the title (the `# ` line of `substack.md`) in the title field and the subtitle (the `## ` line) in the subtitle field, then the body into the editor: paragraphs and headings as text, and each link by typing its text, selecting it and adding the address with the editor's link control (Cmd+K on a Mac), not as `[text](url)`. Read the editor back and compare it with `substack.md` with the markdown taken out (the words, and each link's text and address). If Substack shows a sign-in page or the text does not match, stop and say what you saw.
8. Ask the operator one question with AskUserQuestion. Show, word for word, every X post and the Substack title, subtitle and first paragraph, the `posts.py check` result and the reviewer's RECOMMENDATION. Say that the Substack post is also e-mailed to the subscribers and that neither can be taken back once sent. Options: publish everything prepared; X only; Substack only; publish nothing. Ask once, for this post only; a yes never covers a later post. Only the three publish options count as a yes: an answer in the free-text field, a dismissed question, or AskUserQuestion missing or failing (a headless `claude -p` run, say) publishes nothing.
9. On a yes, publish only what they chose. Just before each send click, read the composer or editor again; if anything differs from what the operator approved, stop without sending and say what changed.
   - X: click the composer's send button ("Post", or "Post all" for a thread). Take the link from the "View" link of the confirmation, or open `https://x.com/<x_handle>` and take the post whose text matches the first post of the thread, skipping a pinned post.
   - Substack: click Continue. Keep the audience on everyone with the e-mail sending, and click the button that publishes and sends now. If Substack offers a dialog about subscribe buttons or sharing, close it without adding anything; that is expected, not a failure. Take the link of the published post.
   - If a click fails or the page shows something you did not expect, stop at once and say what happened and what is now public. Never click a second time to retry a send: check the profile or the posts list first, since the first click may have gone through.
10. For each channel that went out, run `posts.py record --dir <folder> --channel <x | substack> --url <link>`; the operator's yes in step 8 covers this record. Close the tabs you opened with `tabs_close_mcp`. If a channel was not published, clear its composer first (X may ask whether to save a draft: choose not to), and tell the operator that Substack keeps its own unsent draft of the post until they delete it.
11. Report in at most five lines: what was published, with links; what was not, and why; that the record holds it.

Never publish without the yes of step 8, never in a routine run, and never from a draft that failed or skipped `posts.py check` or that the reviewer did not recommend publishing as it stands.
