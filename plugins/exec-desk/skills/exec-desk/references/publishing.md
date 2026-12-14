# Publishing: the policy, the venues, the channels

The publisher drafts posts and the reviewer checks them. `/exec-desk:publish` then publishes them in the operator's Chrome, after one yes from the operator for each post, when the policy says `"post_with": "chrome"`; without it the operator publishes. This file says what the policy in `.exec/config.json` holds, what the publisher assumes when it is silent, and what was known about venues when this file was written. Rules of a venue change every year: before a submission, read the venue's own call for papers and author guide, and put what matters into the policy.

## The policy

A `publishing` section in `.exec/config.json`. The configuration is the operator's: the guard asks before any session changes it and refuses an agent outright.

```json
"publishing": {
  "channels": ["substack", "x"],
  "language": "en",
  "voice": "First person singular. Plain, specific, numbers with their spread. No hype words. No emoji, no hashtags.",
  "x_max_chars": 280,
  "x_max_posts": 7,
  "emoji": false,
  "max_hashtags": 0,
  "banned_phrases": ["game changer", "revolutionary"],
  "post_with": "chrome",
  "x_handle": "your_handle",
  "substack_url": "https://yourname.substack.com",
  "venue": "NeurIPS 2027",
  "review_until": "2027-09-30",
  "embargo": [{"term": "the paper's working title", "until": "2027-09-30"}],
  "disclosure": "Drafted with Exec Desk and edited by me."
}
```

Every key is optional; a key of the wrong type (a number as text, `"false"` for `emoji`, a phrase instead of a list, a date not written YYYY-MM-DD) stops the check with exit code 2. `posts.py check` enforces the lengths, the number of posts, emoji, hashtags (a `#` followed by a letter, as on X, so "#1" and "PR #25" pass), the banned phrases, the embargo terms up to and including their date, and, up to and including `review_until`, phrases that announce a submission: the work said to be under review or under submission, "our submission", "submitted to" the venue, the venue named with "our" or "my", or next to "submission", "submitted", "under review", "reviewers" or "rebuttal". "Under review" or "submitted to" on their own are warnings, since a budget can be under review and a preprint is submitted to arXiv. It cannot judge meaning: a draft that describes an embargoed result in other words passes the script and must be caught by the reviewer and the operator.

`.exec/posts.jsonl` records what was published, one line per post, written by `posts.py record` when the operator says a post is out. The operator gives the desk the link and the desk records it after the operator confirms (in the desk's own session the guard asks too); the guard refuses `posts.py record` to every other agent and in routine runs. `--dir` must be a draft folder under `.exec/drafts/posts/`.

## Publishing in Chrome

With `"post_with": "chrome"`, `x_handle` (without the @) and `substack_url`, `/exec-desk:publish` goes on after the drafts pass `posts.py check` and the reviewer:

1. It opens X's composer and Substack's editor in new tabs of the operator's Chrome (through Claude in Chrome: run it in your own Claude Code session started with `claude --chrome`, or after `/chrome`; the desk's `exd` session has no browser), types the drafts exactly, and reads them back against the files. It clicks nothing that sends.
2. It asks the operator one question: every X post word for word, the Substack title, subtitle and first paragraph, the check and the reviewer's recommendation, and that a Substack post is also e-mailed to subscribers. The answer covers this post only.
3. On a yes it clicks Post and Publish, takes the links, and records them with `posts.py record`. A failed click is never retried blind: the first one may have gone through.

The operator signs in to X and Substack in that Chrome once; the desk never types a password. A routine run never publishes: the guard refuses it every tool that acts on a page or the screen (any server whose name names a browser, Chrome, Playwright, devtools or computer use), even with the guard off, `unattended` set to ask or the tool under `unattended_tools`; the desk's agents are refused the same tools in any session. Tools that only look (reading a page, the tabs, a snapshot) stay allowed. Posting driven from the shell (AppleScript in Chrome, curl with saved cookies) is not recognised as such; it falls under the guard's other rules for routines. X and Substack change their pages; when a field or button is not where the command expects, it stops and says what it saw rather than guessing.

## NeurIPS, as of the 2026 Main Track Handbook (checked 14 December 2026)

- Submissions are double blind: they must be anonymised and contain no identifying information, or they are desk rejected.
- A preprint is allowed: anonymised work already available on arXiv or elsewhere may be submitted without citing it. The public version must not say "Under review at NeurIPS" or anything similar.
- Aggressive advertising of a paper under submission may be deemed a violation. The handbook does not define it, so the publisher treats any post that names, links or promotes the submission during the review period as advertising, and leaves the decision to the operator.
- Authors are responsible for the whole paper; language models cannot be authors. Use of agents or models that is an important, original or non-standard part of the method is described in the experimental setup; spell checking, editing aid and basic code assistance need not be.
- Attempts to manipulate reviewing, prompt injection included, are prohibited.

Source: https://neurips.cc/Conferences/2026/MainTrackHandbook and https://neurips.cc/Conferences/2026/CallForPapers. The 2027 versions will differ; check them when they appear.

## X

- A post holds 280 characters on a standard account; X counts every link as 23 characters, and most emoji and characters of East Asian scripts as two. Longer posts need a paid account: set `x_max_chars` to match.
- The first post of a thread is the one most people see: it carries the finding, not a teaser.

## Substack

- The title and subtitle are what the e-mail and the preview show. Keep the title under about 60 characters, so it is not cut off.
- A post reads at about 230 words a minute; `posts.py check` reports the length and the minutes.
