# The desk on its own loop

`loop/deskloop` runs Exec Desk without Claude Code. It uses the same roles, guard, scripts and decision log, but the agent loop is about 950 lines of standard-library Python written here. Claude Code remains the main way to use the desk. The own loop exists for two reasons:

- It shows what the harness does when nothing does it for you.
- It gives the desk a runtime that can be embedded, tested offline, and measured call by call.

```
python3 loop/deskloop ask "How long is our runway? Cash 90000, burn 15000." --project .
python3 loop/deskloop ask "..." --role cfo --dollars 1.50
python3 loop/deskloop review "Raise the price to 29 USD?" --roles ceo,cfo,coo --record runs/pricing
python3 loop/deskloop review "Raise the price to 29 USD?" --replay runs/pricing
```

## What it is made of

| Part | File | What it does |
|---|---|---|
| Model client | `model.py` | Calls the Messages API over plain HTTPS. It retries 408, 429, 500, 502, 503, 504 and 529, waits as long as `retry-after` says (in seconds or as a date) up to 60 seconds, and gives up after four retries. A request the API rejects is not retried. |
| Recording | `model.py` | `Recorder` appends each exchange to a cassette. `Replay` answers from one and raises on the first request that differs from the recording. |
| Tools | `tools.py` | A registry of tools, each with a JSON schema. The file tools are confined to the project; the shell is not (see below). The desk's state is read through the MCP server's own functions. |
| Guard | `gate.py` | Calls `guard.decide`, the function behind the Claude Code hook, with the same payload. |
| Loop | `loop.py` | Calls the model, runs the tools it asks for and returns their results, until the run stops for a named reason. |
| Roles | `roles.py` | Subagents with isolated context, the memo contract, and the board. |
| Command line | `__main__.py` | `ask` and `review`, with limits, recording and replay. |

## The contract of one run

A step is one request to the model. A response may ask for several tools. They run in the order given, and all their results go back in one user turn. Every run ends with exactly one stop reason:

| Stop | When |
|---|---|
| `done` | the model answered without asking for a tool |
| `steps` | the step limit was reached (default 30) |
| `budget` | the token or dollar limit was passed; this is checked after every response, before the requested tools run |
| `time` | the wall-clock limit passed |
| `max_tokens`, `refusal` | the model's own stop reasons, passed on |
| `error` | the API could not be reached or refused the request; the detail says which |

A tool never raises into the loop. Each of these comes back to the model as a `tool_result` with `is_error`, worded so the model can act on it:

- an unknown tool;
- arguments that do not fit the schema;
- a path outside the project;
- a refusal by the guard;
- an exception inside the tool.

A result longer than 30 000 characters is cut, with a note saying how much was left out.

## The guard is the same guard

The loop does not reimplement any rule. `Gate.check` builds the payload a Claude Code hook would receive: the tool name (`Bash`, `Write`, `Read`, or the desk server's MCP name), its input, the working folder, and `agent_type` for a role. It then calls `guard.decide`. The guard can answer in three ways:

- **deny**: the model is told why.
- **ask**: the gate passes the question to a callback. In `ask`, a person at a terminal answers it; a run with `--unattended`, or one whose input is not a terminal, refuses it. In `review` the roles run in parallel and nobody can answer several questions at once, so a role's held calls are refused and the role says in its memo what it would have needed.
- **no rule**: in Claude Code the call would go on to Claude Code's own permission prompt. The loop has no such prompt behind the guard, so it plays that part itself. A call that only reads runs. So does a plain call, by its full path, to a desk script that reads or computes (`finance.py`, `decisions.py list`, `memory.py get` and the like) or that adds a note to the desk's own inbox or memory (`inbox.py add`, `memory.py add`), with the script's default files. Everything else is asked about like a held call: `rm`, `python3 -c`, recording or closing a decision, resolving an inbox item, settling memory, changing routines (a cron schedule with `*` always asks), and any desk script pointed at another file with `--log`, `--inbox`, `--file`, `--root` or `--dir`. A guard set to `off` or `note` therefore leaves these calls to that question instead of letting them through. If the guard itself fails, the call is refused and the run goes on.

The loop does not start in a project without `.exec/`, where the guard has no rules. `--unattended` reaches the guard as an unattended run whatever the routine is called, and the process's own environment (`EXEC_DESK_UNATTENDED`, `CLAUDE_CODE_REMOTE`) reaches it too.

With that, what the guard enforces in Claude Code holds here as well, and is tested here:

- pushes, deletions and deploys need a decision or an approval;
- roles may write only under `.exec/`;
- unattended runs never change the guard's own files;
- only the operator settles inbox items and memory conflicts.

The file tools are confined to the project: `read_file` refuses a path that leads outside it, by `..`, an absolute path or a link, and `grep` skips every file that is not a regular file inside it. The shell is not confined that way. A command runs as the person running the loop and can read what they can read, which is why a command the guard has no rule for is asked about first. The shell also starts from a clean environment: the API key and any other credential exported in the loop's environment are not passed to it.

The bash tool's description gives the desk's scripts by their full path rather than through a variable. The guard therefore reads exactly the text the shell runs. The guard's review showed why this matters: a variable the guard resolves one way and the shell another is how a planted script gets taken for the desk's.

## Roles as subagents

`roles.review` runs each role in its own loop with its own messages, and the roles run in parallel threads. A role receives the role's agent file as its system prompt and the question as its only message. That system prompt is the body of `agents/<role>.md`, the same text Claude Code gives the agent. A role never sees another role's memo. It reads the project and runs the desk's scripts through the guard as `exec-desk:<role>`. It has no tool that writes a file; a desk script it runs may add to `.exec/` (an inbox note, a remembered fact) where the guard allows a role that. Its events carry the role's name, so the parallel roles can be told apart in the trace. If a role's model fails, that role's memo is marked invalid with the error and the review goes on.

The token and dollar limits of a review are for the whole review: every role, every memo sent back and the board spend from one shared budget. A loop that stops with tool calls pending answers each of them with an error result, and an empty answer is not kept as a turn, so the conversation a run returns can always be continued. A finished answer that crosses the budget still counts as done.

A memo must follow the fixed format in `references/roles/_shared.md`:

- `CONFIDENCE` is a number between 0 and 1;
- `REVERSIBLE` starts with yes or no;
- there are at most five reasons and three risks;
- a position has at least one reason;
- `POSITION: none` needs `DATA MISSING` filled in.

A memo that breaks the contract is sent back once, in the same conversation, with the problems named. If the second answer still breaks it, the memo is reported as invalid and is not sent back again. The board is told which role failed and gets only the memos that fit. If no memo fits, the board does not sit.

The cost of a review counts both attempts of a memo that was sent back. The first version of `Review.summary` counted only the second attempt. A test with a known price caught this before any real money was spent.

## Recording and replay

A cassette is a JSON Lines file. Each line holds a SHA-256 digest of the request next to the response. The digest covers the system prompt, every message, and each tool's name and schema. On replay, the loop computes the digest of its own request and compares the two. A change to a system prompt, a schema or the order of messages therefore fails the test and names the step. The project's path and the scripts' path are replaced by `{PROJECT}` and `{SCRIPTS}`, so a cassette recorded in one checkout replays in another.

The cassettes in `tests/cassettes/deskloop/` are written by `tools/record_cassettes.py`. It plays short scripted responses through the real command line with `--record`. With `--live` and an API key, the same script records the model's own responses instead. The tests replay either kind in the same way, in CI, without a network or a key.

## What it does not do, and why

- **No streaming.** A response arrives whole. This keeps the loop, the recorder and the cost accounting simple, at the price of no partial output while a long answer is written. A memo or a tool call is short, so the wait is seconds.
- **No prompt caching yet.** Every request sends the system prompt and the tool schemas again. On Opus 5.5 a cache read costs 0.20 USD per million tokens against 4 USD for fresh input, so caching the system prompt and tools is the first cost improvement to make. It is left out until a recorded run shows how much it saves.
- **No context compaction.** A long run grows until the step or token limit stops it. The limits are the protection. A run that needs more steps than the budget allows should be split by whoever starts it, not summarised silently.
- **Tools in one response run one after another.** Parallel reads would be faster. Running in order keeps the guard's view of the project consistent and makes a replayed run identical to the recorded one.
- **A failed tool is not retried by the loop.** The model reads the error and decides what to do. A retry the model cannot see would hide failures from the trace.
- **The digest leaves out tool descriptions.** Descriptions contain the scripts' absolute path, which differs between machines. A change to a description therefore does not invalidate a cassette, though a change to a schema does. This is a deliberate trade for portable recordings.
- **No effort or thinking settings.** The loop sends only what every model accepts. The Claude Code agents set `effort: high` in their files. The own loop leaves effort at the model's default until the evals compare the two.
- **The committed cassettes are scripted.** They prove the harness: tool results reach the model with the right ids, refusals arrive as errors, memos are sent back, and limits stop runs. They do not prove what the model would say. Running the eval suite on this loop, condition 3.4 of the plan, needs an API key and is the next step.

## The eval suite on the loop

`tools/loop_evals.py run --out results/loop-evals.json` runs the cases of `evals/` on this loop instead of in Claude Code. Each case gets a fresh project and its scaffold script, the desk answers on the loop with the same tools under their Claude Code names (so a grader for `Bash` reads the loop's `bash` calls), the same guard and the desk's state tools, and a prompt that opens with a routine's marker runs unattended. The case's own graders score the run: patterns on the answer, the transcript or a file; counts of matching tool calls; files created in the run; and the model judge for the rubrics. The seven cases that need subagents (the board loop, one role's view, staff's worktree and draft) are left out with the reason; `tools/loop_evals.py list` shows which. A call the guard has no rule for is allowed when the case grants that tool, as `--allow-tools Bash Write Edit` does in Claude Code; the guard's refusals stay refusals. The scores are close to, not the same as, Claude Code's: the staff cases that need no subagent run with the desk in staff's place, a grader that says the Agent or Edit tool was never used always passes because the loop has neither, a case with no scaffold gets an empty `.exec/`, a file counts as existing only if the run created it, the desk has the MCP server's tools (called in process; `claude plugin eval` does not start the server unless it is mocked), and the judge differs: Opus 5.5 by default (`--judge-model`), asked once and shown the first 80 steps and the answer, where Claude Code takes three votes from its background model on the first and last 12 messages. The reported cost counts the agent's calls, not the judge's. The output has the shape of `claude plugin eval --json`, with only the "with" arm, so `tools/evals_report.py table` and `models` read it. It needs `ANTHROPIC_API_KEY` and Node: the graders' patterns are JavaScript regular expressions and Node grades them, as under `claude plugin eval`, so a run without either stops before the first model call, as does one whose report path cannot be written. The tests run it on scripted responses.
