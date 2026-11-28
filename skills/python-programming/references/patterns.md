# Python patterns

Worked examples for Python 3.11+. Each block runs as written.

Contents: records, protocols, enums with match, errors, context managers,
structured concurrency, logging, pytest.

## Records

```python
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from decimal import Decimal


@dataclass(frozen=True, slots=True, kw_only=True)
class Order:
    symbol: str
    quantity: int
    limit_price: Decimal | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def __post_init__(self) -> None:
        if self.quantity == 0:
            raise ValueError(f"quantity must be non-zero, got {self.quantity}")

    @property
    def is_buy(self) -> bool:
        return self.quantity > 0


order = Order(symbol="ABC", quantity=100)
bigger = replace(order, quantity=200)        # frozen records are changed by copying
```

`frozen=True` makes instances hashable and safe to share; `slots=True` saves
memory and turns a misspelled attribute into an error; `kw_only=True` keeps call
sites readable and lets fields be reordered safely.

## Protocols

```python
from collections.abc import Iterable
from typing import Protocol


class PriceSource(Protocol):
    def price(self, symbol: str) -> float: ...


class FixedPrices:                           # no inheritance needed
    def __init__(self, prices: dict[str, float]) -> None:
        self._prices = prices

    def price(self, symbol: str) -> float:
        return self._prices[symbol]


def portfolio_value(positions: Iterable[tuple[str, int]], source: PriceSource) -> float:
    return sum(quantity * source.price(symbol) for symbol, quantity in positions)
```

The function depends on a behaviour, so a test can pass `FixedPrices` and
production can pass a live feed, with no shared base class.

## Enums with match

```python
from enum import StrEnum


class Status(StrEnum):
    NEW = "new"
    FILLED = "filled"
    REJECTED = "rejected"


def describe(status: Status) -> str:
    match status:
        case Status.NEW:
            return "waiting"
        case Status.FILLED:
            return "done"
        case Status.REJECTED:
            return "needs attention"
```

`Status("filled")` parses a string and raises `ValueError` on anything unknown.
With a type checker in strict mode, a missing `case` is reported.

## Errors

```python
import json
from pathlib import Path


class ConfigError(Exception):
    """Base error for configuration problems."""


def load_config(path: Path) -> dict[str, object]:
    try:
        data = json.loads(path.read_text())
    except FileNotFoundError as err:
        raise ConfigError(f"config file not found: {path}") from err
    except json.JSONDecodeError as err:
        raise ConfigError(f"{path} is not valid JSON (line {err.lineno})") from err
    if not isinstance(data, dict):                    # valid JSON is not yet a valid config
        raise ConfigError(f"{path} must contain a JSON object, got {type(data).__name__}")
    return data
```

The caller catches one meaningful exception, and `from err` keeps the cause.

## Context managers

```python
import time
from collections.abc import Iterator
from contextlib import contextmanager


@contextmanager
def timed(label: str, sink: list[tuple[str, float]]) -> Iterator[None]:
    start = time.perf_counter()
    try:
        yield
    finally:                                 # runs on success, error and cancellation
        sink.append((label, time.perf_counter() - start))
```

## Structured concurrency

```python
import asyncio


async def fetch(name: str, delay: float) -> str:
    await asyncio.sleep(delay)               # stands in for a network call
    return f"{name} ok"


async def fetch_all(jobs: dict[str, float], limit: int = 5, timeout: float = 2.0) -> dict[str, str]:
    gate = asyncio.Semaphore(limit)          # at most `limit` in flight

    async def one(name: str, delay: float) -> str:
        async with gate:
            return await fetch(name, delay)

    async with asyncio.timeout(timeout):     # one deadline for the whole batch
        async with asyncio.TaskGroup() as group:
            tasks = {name: group.create_task(one(name, delay)) for name, delay in jobs.items()}
    return {name: task.result() for name, task in tasks.items()}
```

If any task raises, the group cancels the others and re-raises as an
`ExceptionGroup`; handle it with `except*`. Blocking calls go through
`await asyncio.to_thread(blocking_function, arg)`.

## Logging

```python
import logging

logger = logging.getLogger(__name__)


def settle(order_id: str, amount: float) -> None:
    logger.info("settling order %s for %.2f", order_id, amount)   # formatted only if emitted
    try:
        if amount < 0:
            raise ValueError("negative amount")
    except ValueError:
        logger.exception("settlement failed for order %s", order_id)  # includes the traceback
        raise
```

Libraries never call `logging.basicConfig`; only the application entry point
configures handlers.

## pytest

```python
import pytest


def parse_quantity(text: str) -> int:
    value = int(text)
    if value <= 0:
        raise ValueError(f"quantity must be positive, got {value}")
    return value


@pytest.mark.parametrize(("text", "expected"), [("1", 1), ("250", 250)])
def test_parses_positive_quantities(text: str, expected: int) -> None:
    assert parse_quantity(text) == expected


@pytest.mark.parametrize("text", ["0", "-5"])
def test_rejects_non_positive_quantities(text: str) -> None:
    with pytest.raises(ValueError, match="must be positive"):
        parse_quantity(text)


def test_reads_config_from_disk(tmp_path, monkeypatch) -> None:
    (tmp_path / "config.json").write_text('{"env": "test"}')
    monkeypatch.setenv("APP_CONFIG", str(tmp_path / "config.json"))
    import json, os
    from pathlib import Path
    assert json.loads(Path(os.environ["APP_CONFIG"]).read_text()) == {"env": "test"}
```

Patch where a name is used: if `orders.py` does `from clock import now`, patch
`orders.now`, not `clock.now`.
