# Contributing

Thanks for looking. The project is small on purpose; changes that keep it small are the easiest to accept.

## Setup

    python3 -m pip install pyyaml      # only the tests need it
    make test

Python 3.9 or newer. The scripts and hooks use the standard library only; please keep it that way.

## How to change things

- **Write the test first.** Every script and hook has unit tests in `tests/`. Add a failing test, watch it fail for the right reason, then change the code.
- **Role behaviour** lives in `skills/exec-desk/references/roles/`. Edit the playbook, then run `make agents`; never edit `agents/*.md` by hand. `make test` fails if they are out of sync.
- **A new role** needs a playbook, an entry in `tools/agents.json`, the role's name in `ROLES` in `decisions.py` and in the agent pattern in `hooks/guard.py`, and a line in the desk's playbook saying when to dispatch it.
- **A new guard rule** goes in `RULES` in `hooks/guard.py` with a test for a command it must catch and one it must leave alone. Project-specific rules belong in `.exec/config.json`, not in the plugin.
- **The memo format** is a contract between the playbooks, `memo.py`, the hook and the evals. Change all four together.
- **Behaviour changes** should come with an eval case in `evals/`. Run `make evals` before and after; it calls the model and costs tokens, so it is not part of `make test`.

## Style

Plain English, no emoji, no real people imitated or quoted. Keep files short. Say what a thing does and where its limits are.

## Pull requests

One change per pull request. Describe what changed, why, and how you checked it. Update `CHANGELOG.md`.
