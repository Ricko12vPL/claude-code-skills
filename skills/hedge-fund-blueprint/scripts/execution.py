"""Build 06 - order management, pre-trade risk checks, event log and a paper broker.

Every order passes pre_trade_check before it can leave. Every state change is
appended to a hash-chained event log, and the book can be rebuilt from that log
alone. The paper broker stands in for a real broker API until Build 06 is done.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

import numpy as np
import pandas as pd

from backtest import CostModel
from gates import Check


class Status(str, Enum):
    NEW = "new"
    REJECTED = "rejected"
    ACCEPTED = "accepted"
    PARTIALLY_FILLED = "partially_filled"
    FILLED = "filled"
    CANCELED = "canceled"


ALLOWED = {
    Status.NEW: {Status.ACCEPTED, Status.REJECTED},
    Status.ACCEPTED: {Status.PARTIALLY_FILLED, Status.FILLED, Status.CANCELED},
    Status.PARTIALLY_FILLED: {Status.PARTIALLY_FILLED, Status.FILLED, Status.CANCELED},
}


@dataclass
class Order:
    order_id: str
    asset: str
    quantity: float  # signed shares: positive buys, negative sells
    status: Status = Status.NEW
    filled: float = 0.0

    def move_to(self, new: Status) -> None:
        if new not in ALLOWED.get(self.status, set()):
            raise ValueError(f"order {self.order_id}: illegal transition {self.status.value} -> {new.value}")
        self.status = new


@dataclass(frozen=True)
class Limits:
    max_order_notional: float
    max_position_notional: float
    max_gross_notional: float
    max_participation: float = 0.10  # of average daily volume, in shares
    price_collar: float = 0.10  # reject if the reference price is this far from the last close
    restricted: frozenset[str] = frozenset()


@dataclass
class Book:
    positions: dict[str, float] = field(default_factory=dict)
    cash: float = 0.0

    def apply_fill(self, asset: str, quantity: float, price: float, fee: float) -> None:
        self.positions[asset] = self.positions.get(asset, 0.0) + quantity
        self.cash -= quantity * price + fee


def pre_trade_check(
    order: Order, ref_price: float, last_close: float, adv_shares: float, book: Book,
    marks: dict[str, float], limits: Limits, kill_switch: bool, seen_ids: set[str],
) -> list[str]:
    """Reasons to reject. An empty list means the order may be sent."""
    reasons = []
    notional = abs(order.quantity) * ref_price
    new_position = book.positions.get(order.asset, 0.0) + order.quantity
    gross = sum(abs(q) * marks.get(a, 0.0) for a, q in book.positions.items() if a != order.asset)
    if kill_switch:
        reasons.append("kill switch is on")
    if order.order_id in seen_ids:
        reasons.append("duplicate order id")
    if order.asset in limits.restricted:
        reasons.append("asset is on the restricted list")
    if not np.isfinite(ref_price) or ref_price <= 0:
        reasons.append("no valid reference price")
        return reasons
    if abs(ref_price / last_close - 1.0) > limits.price_collar:
        reasons.append("reference price is outside the collar")
    if notional > limits.max_order_notional:
        reasons.append("order notional above limit")
    if abs(new_position) * ref_price > limits.max_position_notional:
        reasons.append("position notional above limit")
    if gross + abs(new_position) * ref_price > limits.max_gross_notional:
        reasons.append("gross exposure above limit")
    if abs(order.quantity) > limits.max_participation * adv_shares:
        reasons.append("order is too large for the asset's volume")
    return reasons


class EventLog:
    """Append-only log. Each event carries the hash of the one before it."""

    def __init__(self, path: str | Path | None = None):
        self.events: list[dict] = []
        self.path = Path(path) if path else None
        self._last = "0" * 64

    @staticmethod
    def _hash(body: dict) -> str:
        return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()

    def append(self, ts: str, kind: str, payload: dict) -> dict:
        body = {"seq": len(self.events), "ts": ts, "kind": kind, "payload": payload, "prev": self._last}
        event = {**body, "hash": self._hash(body)}
        self.events.append(event)
        self._last = event["hash"]
        if self.path:
            with self.path.open("a") as handle:
                handle.write(json.dumps(event, sort_keys=True) + "\n")
        return event

    def verify(self) -> bool:
        prev = "0" * 64
        for i, event in enumerate(self.events):
            body = {k: v for k, v in event.items() if k != "hash"}
            if event["seq"] != i or event["prev"] != prev or self._hash(body) != event["hash"]:
                return False
            prev = event["hash"]
        return True


def replay(events: list[dict], starting_cash: float) -> Book:
    """Rebuild the book from the log alone."""
    book = Book(cash=starting_cash)
    for event in events:
        if event["kind"] == "fill":
            p = event["payload"]
            book.apply_fill(p["asset"], p["quantity"], p["price"], p["fee"])
    return book


class OrderManager:
    def __init__(self, limits: Limits, starting_cash: float, log: EventLog | None = None):
        self.limits, self.starting_cash = limits, starting_cash
        self.book = Book(cash=starting_cash)
        self.log = log or EventLog()
        self.orders: dict[str, Order] = {}
        self.kill_switch = False

    def submit(self, order: Order, ts: str, ref_price: float, last_close: float, adv_shares: float, marks: dict[str, float]) -> list[str]:
        reasons = pre_trade_check(order, ref_price, last_close, adv_shares, self.book, marks, self.limits, self.kill_switch, set(self.orders))
        self.log.append(ts, "order", {"order_id": order.order_id, "asset": order.asset, "quantity": order.quantity, "ref_price": ref_price})
        self.orders.setdefault(order.order_id, order)
        if reasons:
            if order.status is Status.NEW:
                order.move_to(Status.REJECTED)
            self.log.append(ts, "reject", {"order_id": order.order_id, "reasons": reasons})
        else:
            order.move_to(Status.ACCEPTED)
            self.log.append(ts, "accept", {"order_id": order.order_id})
        return reasons

    def on_fill(self, order_id: str, quantity: float, price: float, fee: float, ts: str) -> None:
        order = self.orders[order_id]
        order.filled += quantity
        done = abs(order.filled) >= abs(order.quantity) - 1e-9
        order.move_to(Status.FILLED if done else Status.PARTIALLY_FILLED)
        self.book.apply_fill(order.asset, quantity, price, fee)
        self.log.append(ts, "fill", {"order_id": order_id, "asset": order.asset, "quantity": quantity, "price": price, "fee": fee})


class PaperBroker:
    """Fills at the reference price moved against you by spread and impact, capped by volume."""

    def __init__(self, cost: CostModel, noise_bps: float = 1.0, seed: int = 0):
        self.cost, self.noise_bps = cost, noise_bps
        self._rng = np.random.default_rng(seed)

    def execute(self, order: Order, ref_price: float, volume_shares: float, daily_vol: float) -> tuple[float, float, float]:
        """Returns (filled quantity, fill price, fee in dollars)."""
        cap = self.cost.max_participation * volume_shares
        quantity = float(np.clip(order.quantity - order.filled, -cap, cap))
        participation = abs(quantity) / volume_shares if volume_shares > 0 else 0.0
        slip_bps = self.cost.half_spread_bps + self.cost.impact_coef * daily_vol * 1e4 * np.sqrt(participation)
        slip_bps += self._rng.normal(0.0, self.noise_bps)
        price = ref_price * (1 + np.sign(quantity) * slip_bps / 1e4)
        fee = max(abs(quantity) * ref_price * self.cost.commission_bps / 1e4, self.cost.min_commission) if quantity else 0.0
        return quantity, float(price), fee


def realized_cost_bps(fills: pd.DataFrame) -> float:
    """Notional-weighted cost against the arrival price. Columns: quantity, arrival, price, fee."""
    notional = (fills["quantity"].abs() * fills["arrival"]).sum()
    slippage = (fills["quantity"] * (fills["price"] - fills["arrival"])).sum()
    return float((slippage + fills["fee"].sum()) / notional * 1e4) if notional > 0 else 0.0


def gate_execution(
    manager: OrderManager, fills: pd.DataFrame, backtest_cost_bps: float, probe: dict, tolerance: float = 0.25
) -> list[Check]:
    """Done when paper fills match the backtest's cost estimate.

    probe holds what a pre-trade check needs for one liquid asset:
    asset, ref_price, last_close, adv_shares, marks.
    """
    rebuilt = replay(manager.log.events, manager.starting_cash)
    same_book = (
        abs(rebuilt.cash - manager.book.cash) < 1e-6
        and all(abs(rebuilt.positions.get(a, 0.0) - q) < 1e-9 for a, q in manager.book.positions.items())
    )
    checks = [
        Check("event log hash chain is intact", manager.log.verify(), f"{len(manager.log.events)} events"),
        Check("book rebuilt from the log equals the live book", same_book),
    ]

    args = (probe["ref_price"], probe["last_close"], probe["adv_shares"], manager.book, probe["marks"], manager.limits)
    oversized = Order("probe-fat-finger", probe["asset"], manager.limits.max_order_notional / probe["ref_price"] * 50)
    checks.append(Check("an oversized order is rejected before it leaves", bool(pre_trade_check(oversized, *args, False, set()))))
    small = Order("probe-small", probe["asset"], 1.0)
    checks.append(Check("the kill switch blocks every order", "kill switch is on" in pre_trade_check(small, *args, True, set())))

    realized = realized_cost_bps(fills)
    gap = abs(realized - backtest_cost_bps) / backtest_cost_bps if backtest_cost_bps > 0 else float("inf")
    checks.append(Check("paper fill cost matches the backtest estimate", gap <= tolerance, f"paper {realized:.2f} bps vs backtest {backtest_cost_bps:.2f} bps"))
    return checks
