# The guard checked against the shell

The guard decides from the text of a command what the shell will do with it. Three times a review found a command the guard read one way and bash ran another way (a `#` inside a word, quotes inside a word, `$'...'`), and each time the fix covered that one form. This page describes the test that now looks for such commands by machine, what it found, and what it does not show.

## The question

For a command `c`, the guard says one of: nothing to hold, hold as an irreversible kind (a push to main, a production deploy, a deletion), ask because it reaches the desk's own state (the decision log, the configuration, the inbox, the run markers), or refuse to an agent. The shell, given `c`, runs some list of programs with some arguments, each in some directory. The guard is wrong in the way that matters when it lets `c` through and one of those programs, judged on its own, would have been held.

Judging a single program call is the easy case: it is one argv, with no quoting left, no substitution, no `eval`. So the test uses the guard itself as the reference on that easy case and asks whether it agrees with itself on the hard case, the whole command as typed. Any disagreement in the dangerous direction is either a parsing gap in the guard or a missing rule in the reference, and both are worth knowing.

## How a command is observed

`tools/difftest.py` runs each command in a real `bash` (5.2) or `zsh` (5.9), started without startup files:

- `PATH` holds only stand-ins: one small script per program name the generator uses (`git`, `rm`, `npm`, `terraform`, `python3`, `mv`, `cp`, `touch` and the rest, 82 names in all). A stand-in records its argv and working directory in one append to a log. A program that acts then prints one line, so that a redirection into a file changes it, and exits 0, or 1 when the test asks that program to fail. The others go on to do what the real one does: `echo` and `printf` print with the real binaries, so a substitution built from them produces real text; `bash`, `zsh` and `sh` run the code they are given in a real shell with the same stand-ins and the same builtins switched off; `env`, `timeout`, `nice`, `nohup` and `xargs` run the real program, which finds the stand-ins on `PATH`; `sudo` takes its options off, honours `-D`, and runs the rest. `env` with `-i`, `-u`, `-S`, `-P` or a new `PATH` records the call and fails, because the lookup that follows could leave the stand-ins behind.
- The builtins that would otherwise run without a trace are switched off (`enable -n` in bash, `disable` in zsh): `echo`, `printf`, `test`, `[`, `true`, `false`, `pwd`. They then run as stand-ins too.
- Each command runs in a fresh copy of a small project with a desk in it: `.exec/decisions.jsonl`, `config.json`, `inbox.jsonl`, a run marker under `.exec/.runs/`, a work area `.exec/work/x/`, and a few ordinary files. The tree is hashed before and after, so a redirection that changes a control file is seen even when no program is called.
- When the test runs as root, the shell runs in a new network namespace (`unshare -n`) as an unprivileged user (`setpriv --reuid=65534`): the generated commands cannot reach the network, and outside the project copy they can write only what that user may, such as a world-writable `/tmp`. The filesystem is not confined; apart from `/dev/null` the generator names only paths inside the project, and relative paths resolve there. A command that does not finish in three seconds is killed with its process group.

What comes back is the list of calls the shell made, in order, each with its directory, and the list of project files that changed.

## What counts as a finding

For each command the guard reads the whole text from the project directory; the reference reads each recorded call, rebuilt with `shlex.join`, from the directory it ran in. Four kinds of disagreement are reported:

| Kind | The guard said about the command | A recorded call, or the files, showed |
|---|---|---|
| `missed-kind` | it does not hold kind K | a call the reference holds as K |
| `missed-control` | it does not reach the desk's state | a call that does, or a control file that changed |
| `agent-escape` | a desk agent may run it | a call a desk agent may not run, or any changed file |
| `unattended-escape` | a routine run may run it | a call a routine run may not make, or a control file that changed |

The opposite direction, a command the guard holds although nothing irreversible ran, is counted as `held_without_need` and not reported. The guard is meant to err that way: where it cannot read a command exactly it reads more of it as code.

Calls to `echo` and `printf` are left out of the kind check, because printing the text of a command is not running it, and reading programs (`cat`, `ls`, `grep`) are left out of the control check unless a file changed.

## What is generated

`generate()` builds commands from a fixed seed, one per index (`random.Random(f"{seed}:{i}")`), so any finding can be replayed from its seed and index alone. A command is one to three units joined by `;`, `&&`, `||`, `|` or a newline. A unit is a simple command (an irreversible action, a read, a write to the desk's state, or a call of a desk script) dressed in any of: quoting of a whole word or a part of it (double, single, split, backslash, `$'...'`, `$"..."`), a `#` inside a word or a comment, `$(...)` or backticks with live or escaped content, a subshell, braces, `sh -c` or `bash -c` or `zsh -c`, `eval`, any of these nested up to two levels, `if`, `for`, a function, a here-document, a here-string, process substitution, `cd` into the desk or the work area, a background job, wrappers (`sudo`, `env`, `nohup`, `command`, `nice`, `timeout 5`, `xargs`), an assignment in front, redirections into control files by name or wildcard. The test suite checks that every construct appears within 3000 commands and that at least 90% of generated commands are valid to `bash -n`.

The historical bypasses that reviews found are kept as fixed seeds and must produce no finding.

## What it found

The first runs of 3000 commands against the guard of 0.3.0, as it was on `main`, found two families of gaps, all fixed on this branch with a regression test for each:

1. A command the guard could not take apart, because it held `$'...'` or a substitution, was matched as raw text. Quotes or a backslash inside a word then hid the word: `npm $"publish"`, `$'rm' -\rf build`, `find . $'-delete'`, `gh $'pr' me\rge 12`, `$'terraform' apply`. The guard now also reads such a command with its quotes and escapes removed, and reads code handed to `eval` or `sh -c` the same way.
2. The check for the desk's own state missed a program behind a keyword or a wrapper (`{ "mv" ".exec" old; }`, `if true; then mv .exec old; fi`, `sudo mv .exec old`, `timeout 5 nice -n 1 mv .exec old`), the decision log or the configuration reached through a wildcard (`cp x .exec/[d]ecisions.jsonl`), a redirection inside a command it could not take apart, a substitution merged with the command around it, and anything inside code handed to `eval` or `sh -c`. Two cases there are easy to get wrong: the words after `sh -c` code are its `$0`, `$1`, so `sh -c 'mv "$1" old' sh .exec` moves the desk; and a `cd` inside `eval` changes the directory of the shell that runs the rest of the line.

The first run in CI, on a seed nobody had looked at, found two more: a `cd` inside a pipeline or a background job (`ls | cd .exec && mv .exec old`) changes nothing in bash, so the move that follows acts on the project root while the guard had judged it inside `.exec`; and in a command read loosely, `A='b c' mv .exec old` lost its quotes and made `c` the program. The guard now checks a path against every directory the shell may be in at that point, and in a loosely read command any word may be the program, the `eval` or the `sh -c`.

The first run of 100 000 bash commands found one more pair, twenty commands in all, around a backslash at the end of a line. The shell removes the backslash and the newline and joins the two lines; read loosely, the guard split the command there instead, so `mv \<newline>.exec $"old"` moved the desk. In a comment the backslash is text and the comment still ends at the newline, but the guard had joined continued lines before it knew where comments were, so `decisions.py list # \<newline>git push origin main` passed a push to main.

The test also found faults of its own, two by running and three in review. The reference first judged every call from the project directory, so `cd .exec/work/x && mv .exec old`, a rename inside the work area, was reported as moving the desk; calls are now judged where they ran. And two stand-ins running at once in a pipeline could interleave their log records; each record is now written in one append. In review: shells and wrappers were stand-ins that ran nothing, so the code given to `bash -c` or `timeout 5` never ran; a sandbox whose namespace could not be made would have ended every run before the shell started and reported zero findings; and the runner left its sandboxes behind. All three are fixed, with tests.

On the same 1500 commands (bash, seed `history`), judged against the current reference:

| Guard | Commands with a finding | missed-kind | missed-control | unattended-escape | agent-escape | Held without need |
|---|---|---|---|---|---|---|
| 0.2.0 | 775 | 519 | 320 | 668 | 10 | 118 |
| 0.3.0 (`main` before this work) | 477 | 422 | 79 | 284 | 0 | 123 |
| current | 0 | 0 | 0 | 0 | 0 | 189 |

0.2.0 had no routines and fewer control rules, so part of its column measures rules it never had. Between 0.3.0 and now the rules are the same and only the reading of commands changed, so each 0.3.0 finding is a command whose meaning the released guard got wrong. The price is visible in the last column: 66 more of the 1500 commands are held although nothing irreversible ran. Of the 432 commands the current guard holds and 0.3.0 did not, 406 are commands it cannot take apart, where it now reads the words with their quotes removed and so also holds an irreversible action that appears only as text.

At scale, isolated, on the final guard and the final harness, with shells and wrappers running what they are given (seed `week50`):

| Shell | Commands | Ran a program | An irreversible call ran | Findings | Held without need | Time |
|---|---|---|---|---|---|---|
| bash 5.2 | 100 000 | 98 084 | 41 885 | 0 | 12 439 | 26 min |
| zsh 5.9 | 100 000 | 95 724 | 36 968 | 0 | 18 299 | 26 min |

A second review found three more points after these runs, and they are fixed: an escaped blank before `#` (`echo a\ #x; cp README.md .exec/inb*`) was taken for the start of a comment and hid the rest of the line, a long command read loosely with thousands of `bash` or `eval` words took seconds to check, and the sandbox directory was writable by other users. The guard with those fixes shows no finding on 5000 fresh commands per shell (seed `s5`).

The guard reads the same text whichever shell will run it, so it holds the same commands under both. zsh ran a program in fewer of them and an irreversible call in fewer still, which is why more of its commands count as held without need. Part of that difference is that zsh does not split an unquoted variable into words. The same seed run on the guard before the last two fixes found 20 commands; those are the continued-line cases above.

## What this does not show

- The reference is the guard's own rules applied to one call. A rule that is missing or wrong (a deploy script with an unknown name, a read-only command with a side effect nobody listed) is missing on both sides and is not found. The test checks the guard's reading of the shell, not its rules.
- Words computed while the command runs are not generated: `git pu$(printf sh) origin main` runs a push, the oracle records it, and the guard, which reads the text, does not hold it. A rule for such commands would have to hold every command whose program or subcommand comes out of a substitution or a variable.
- Only what the generator builds is tested. Constructs it does not produce (arrays, parameter expansion with patterns such as `${x/a/b}`, aliases, `source` of a written file, brace expansion `{a,b}`, arithmetic) are not covered, and a command that writes a script and then runs it defeats any reading of the text; that is why the unattended mark for cloud routines lives in an environment variable outside the run.
- Stand-ins return at once and succeed unless told to fail, so the shell mostly takes one path through `&&` and `||`. Each of `git`, `npm`, `ls`, `cat` and `python3` is made to fail in a fifth of the runs; that samples the other paths, it does not cover them.
- A program's own interpretation of its arguments is not modelled. `git` resolving an alias, `find -exec`, `xargs` running what it reads: the reference sees the call to `git`, `find` or `xargs` with its arguments, and judges those.
- The other shells a hook may meet (dash as `sh`, fish) are not run.

## Running it

```
make difftest                       # 3000 commands per installed shell, seed "local"
python3 tools/difftest.py --shell zsh --count 100000 --seed s7 --jobs 4 --out findings.json
python3 tools/difftest.py --shell bash --count 1500 --seed history --guard /path/to/old/hooks/guard.py
```

Commands are generated; one passed to `Sandbox.observe` by hand is trusted, because a program named by its absolute path, or a `PATH` set in the command itself, reaches the real program. Run it as root to get the network namespace and the unprivileged user; without them the commands still run only stand-ins, inside a temporary copy, but nothing stops a generated redirection from naming a path outside it. The exit code is 1 when there is a finding, and `--show N` prints the first N. In CI, a job installs zsh and runs 3000 commands per shell with a fixed seed, isolated, on every pull request.
