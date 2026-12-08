# Proposing a skill

The desk may propose a skill for work that keeps coming back. It never installs one. A proposal is a draft pull request that the operator reads, tries and moves into place, or throws away.

## Where it goes

Staff prepares it in its own worktree, like any other draft, in `skill-proposals/<name>/`. Nothing loads skills from that folder, so the proposal cannot run before the operator decides. Staff cannot write to `.claude/` at all: a skill there would load in the next session.

    skill-proposals/<name>/
      SKILL.md                      frontmatter: name (the folder's name) and description (when to use it)
      evals/<case>/prompt.md        a task the skill should handle, with max_turns and allowed_tools including Skill
      evals/<case>/graders/*.md     at least two graders, at least one that is not an llm judge
      references/, scripts/         only if the skill needs them

No hooks, settings or MCP configuration: those run by themselves.

## The brief staff gets

Write it so staff does not have to guess:

1. The pattern, with how often it happened and two or three examples, as `repeats.py` and the inbox show them.
2. What the skill should do, step by step, and what it must leave to the operator (anything irreversible, anything that needs judgment).
3. One eval case: a realistic request, what a good result contains, and how to check it with a computed grader, such as a regex on the answer, a tool call that must or must not happen, or a file that must exist.

## Before the draft pull request

Staff runs `skill_draft.py check .exec/work/<work name>/skill-proposals/<name>` from the project and fixes what it reports. The pull request body says how to accept the proposal: move the folder to `.claude/skills/<name>/` (or into a plugin), run the eval case with and without the skill, and keep the skill only if the case shows a difference.
