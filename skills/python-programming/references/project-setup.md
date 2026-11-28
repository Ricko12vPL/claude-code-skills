# Project setup

Contents: layout, pyproject.toml template, uv commands, pre-commit, CI.

## Layout

```
my-project/
├── pyproject.toml
├── README.md
├── src/
│   └── my_project/
│       ├── __init__.py
│       ├── cli.py          # defines main(), the console entry point
│       └── core.py
└── tests/
    └── test_core.py
```

The `src/` layout makes tests import the installed package, so a missing file in
the package or a broken import shows up in tests instead of in production.

## pyproject.toml

```toml
[project]
name = "my-project"
version = "0.1.0"
description = "What it does, in one line"
readme = "README.md"
requires-python = ">=3.11"
dependencies = [
    "httpx>=0.27",
    "pydantic>=2.7",
]

[project.scripts]
my-project = "my_project.cli:main"

[dependency-groups]
dev = [
    "pytest>=8",
    "pytest-cov>=5",
    "ruff>=0.6",
    "mypy>=1.11",
]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.ruff]
line-length = 100
target-version = "py311"

[tool.ruff.lint]
select = ["E", "F", "I", "B", "UP", "SIM", "RUF"]

[tool.mypy]
python_version = "3.11"
strict = true

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-q --strict-markers"
```

Ruff rule sets: `E`/`F` are the pycodestyle and pyflakes basics, `I` sorts
imports, `B` catches likely bugs, `UP` modernises syntax for the target version,
`SIM` simplifies, `RUF` is ruff's own. Add more only when the team wants them.

## uv

```bash
uv init --package my-project      # new project with src/ layout
cd my-project                     # the commands below act on the project in the current directory
uv add httpx pydantic             # runtime dependency, updates pyproject.toml and uv.lock
uv add --dev pytest ruff mypy     # development group
uv sync                           # create or update .venv from the lockfile
uv run pytest                     # run inside the project environment
uv run ruff check . --fix
uv python pin 3.12                # choose the interpreter for this project
```

Commit `uv.lock`. It is what makes an install reproducible. Tool versions and
flags change; check `uv --help` or the docs when a command is rejected.

In a project that already uses pip, Poetry or conda, keep using it. Switching
tools is its own change with its own review.

## pre-commit

```yaml
# .pre-commit-config.yaml
repos:
  - repo: https://github.com/astral-sh/ruff-pre-commit
    rev: v0.6.9            # pin; update with `pre-commit autoupdate`
    hooks:
      - id: ruff
        args: [--fix]
      - id: ruff-format
```

## CI (GitHub Actions)

```yaml
name: ci
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    strategy:
      matrix:
        python-version: ["3.11", "3.12", "3.13"]
    steps:
      - uses: actions/checkout@v4
      - uses: astral-sh/setup-uv@v5
      - run: uv python install ${{ matrix.python-version }}
      - run: uv sync --python ${{ matrix.python-version }}
      - run: uv run ruff format --check .
      - run: uv run ruff check .
      - run: uv run mypy src
      - run: uv run pytest --cov
```

Action versions move; pin to the current major when adding this to a project.
