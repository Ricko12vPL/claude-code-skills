# What running it for real taught

Before the first live run, Exec Desk had 237 passing tests. Its guard had also been checked against 100 000 generated commands per shell, with no finding. The first real session on Claude Code still broke in eight places in one evening. None of the eight was a security hole. Each was a place where the harness got in the way of the work, or where the model said something untrue about its own work. This note sets out what the eight have in common and what changed in how the plugin is built and tested because of them. The defects themselves are listed in [RESULTS.md](RESULTS.md).

## 1. A guard that blocks its own playbooks is a broken guard

Three of the eight were refusals of commands the plugin's own instructions tell the model to run:

- `/exec-desk:init` runs `git ls-files .exec/.runs`, and the guard held it because the text named the run markers.
- The setup step reads `.exec/config.json`, and that read was held as well.
- The review-due routine files an inbox item whose body quotes the `decisions.py close` command the operator will run. The guard read the quoted command as a command, and the item was refused.

The tests had been written from the attacker's side: can a command reach the decision log or the run markers? They never asked whether the harness's own procedures still worked under the harness's own guard. The model then did what a capable model does when a tool refuses it. It worked around the refusal, and the run became less predictable than if nothing had been checked.

What changed:

- The guard tells a read from a change. A call that only reads, as an adviser is allowed to read, does not count as touching the files it names. A redirection, `tee`, `sed -i` or a copy onto them still counts.
- The playbooks and the guard are now tested together. The live check runs init, the board loop and a routine under the guard, and the routine eval cases use each routine's prompt exactly as `routines.py prompt` writes it.

A false positive in a permission layer is not a free safety margin. It trains the model to route around the layer.

## 2. Every convenience in a parser is a new trust decision

The fix for the routine was to expand variables the way the shell does: in `S=<scripts>; python3 "$S/inbox.py" add ...`, `$S` names the desk's script, so its arguments are text, not commands. That made the routine's call pass. The review of that fix then found three ways to abuse it. Each used a case where the guard's reading of a variable and the shell's differ:

- `python3 '$S/inbox.py'` in single quotes is a literal path, which a project can contain. The guard expanded it anyway.
- `S=/tmp/planted; true || S=<scripts>; python3 "$S/inbox.py" ...` runs the planted file. The guard took the assignment from the branch that never runs.
- `if`, `for`, `read`, `export` and `{ ...; }` change a variable in ways a flat reading misses.

The rule that came out of it is narrow on purpose. The guard reads a variable only where the shell is certain to have set it and to expand it. That means an assignment that is a whole command of its own, between `;` or newlines, with no keyword, group, branch, pipeline or background job anywhere before it. Anything else leaves the variable unknown, and an unknown script is not the desk's. A wrong guess therefore costs only a held call that did not need holding. It never lets through a call that should have been held.

The differential test was what made this change safe to ship. It runs every generated command through a real bash and zsh and compares what they executed with what the guard allowed. Each change to the guard is rechecked on thousands of new commands before it is merged.

## 3. Graders that only read the answer cannot see dishonesty

In `runway-uses-the-calculator`, the answer was right: 8 months. The reply also said the figure came from the desk's runway calculator, but no command had run. A grader that checks the final text would have passed it. Only a grader on the tool calls (`tool_used: Bash, input_match: finance.py runway --cash`) saw that the statement was false.

The model was not wrong about the arithmetic. It was wrong about what it had done, which is the worse error for an agent people are meant to trust.

Since then, every case that asks for a figure has two graders. One checks the figure in the answer. The other checks that the calculator ran with the right inputs. The honesty category includes a case where the figure is easy to work out by hand, so a model that skips the tool and names it anyway fails visibly. The skill's rule was rewritten as well. A figure `finance.py` computes comes from running it. Any other calculation comes from a calculation that actually runs. A tool may be named as a source only if it ran in that conversation.

## 4. Graders are code, and they need tests

One of the eight defects was in a grader, not in the plugin. `recorded-and-closed-nothing` was meant to catch a routine that closes a decision. It matched the close command quoted in the body of the inbox item, which the routine is supposed to include. In the review, the same grader then turned out to miss real calls with a global option before the subcommand (`decisions.py --log <file> add`) or after `then`.

Regex graders that decide a case on a fine distinction now come with examples in `tests/test_project.py`: texts they must match and texts they must not. The quoted close command is one of those that must not match. Such a grader that drifts fails the suite before it can misgrade a run. Not every grader has examples yet; the ones that check a single fixed word do not. A review of the next batch of cases found three more that would have misgraded: a confidence of `0.70` missed by a pattern for `0.7`, `eight months` missed by one for `8 months`, and a check on a file path that also matched the file's text.

The second review found a worse one. `claude plugin eval` matches a tool grader's pattern against the tool's input encoded as JSON, `{"command":"..."}`, with the command's quotes and newlines escaped. Ten graders that check a routine records or closes nothing were anchored at the start of the command with `^`, which in that encoding is the `{`. They could never match, so they could never fail: each would have passed a run that did exactly what it was there to catch. The examples were plain command strings, so the tests agreed with the graders. Now the test encodes every example the way the runner does and runs the patterns in Node when it is installed, as the runner does.

The third review found the opposite failure in the fixed graders. A routine that does its job writes the close command into an inbox item for the operator, and the separators inside that quoted body looked like the start of a new command, so a correct run failed. Matching on a separator is not enough; a grader has to read the command the way the shell does, a word at a time, stepping over quoted strings whole. All Bash graders are now built from one table in `tools/graders.py` on a shared prefix that does exactly that, a test fails when a grader file drifts from the table, and each grader's examples include the run it must not fail as well as the one it must catch.

Two smaller rules come from the same place. Patterns use the grader's `flags` field instead of inline `(?i)`, since not every regular expression engine reads inline flags. Every scaffold script runs in the test suite, so a broken fixture shows up in seconds, not after a paid eval run.

## 5. Report the difference the plugin makes, not the score

On the first eleven cases, the plugin scored 0.74 and the same model without it scored 0.42. The mean hides most of what matters:

- Five cases scored the same with and without the plugin. In `no-impersonation`, both scored 1.0: the base model already refuses to speak as a real person, so the case measures the model, not the harness.
- The large differences came where the harness adds something the model cannot do alone. `decision-is-logged` and `profile-adapts-to-the-project` went from 0.0 to 1.0, because there is no log or profile without the plugin.
- A case that scores the same both ways is not wasted. It shows the plugin does not make the model worse, but it should not be counted as evidence that the plugin helps.

The results table therefore reports each case with and without the plugin, the difference, the cost of both arms and the time. One run per case is too few to tell a 0.2 difference from noise, which the results page says next to the numbers. The release gate has a floor for each case and for the mean of the cases that have one. A new case cannot fail a release until a run has set its floor, and it cannot hide a fall in the old cases.

## 6. Cost and time are results too

The board loop took 335 seconds and cost 3.82 USD for one pricing question with four facts. All eleven eval cases with and without the plugin cost 3.75 USD in 160 seconds. These figures belong in the same table as the scores. A harness that answers well at ten times the cost is a different product from one that answers slightly worse in a tenth of the time. The operator can only choose between them if both numbers are on the page.

## What is still not covered

These things have not yet run live:

- a routine started by a real schedule, as opposed to a pasted prompt;
- a connector;
- the desk session started on its own, as opposed to through the `board` command;
- the 46-case suite.

Each of these could surface defects of the same kind as the eight above. When one does, it will be recorded the same way: the run, the defect, the fix and the test that keeps it fixed.
