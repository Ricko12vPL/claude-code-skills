"""Build 01 - point-in-time data store: as-of reads and the gate.

Every fact carries two dates:
    event_date  the day or period the value describes (a close, a fiscal quarter end)
    known_at    the first moment the fund could have seen this exact value

A correction or restatement is a NEW row with a later known_at. Rows are never
edited or deleted, which is what lets any past day be rebuilt exactly.

Long ("tidy") layout, one row per fact version:
    asset | field | event_date | known_at | value
Universe membership is a table of listing intervals:
    asset | start | end        (end is NaT while the asset is still listed)
"""
from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence

import pandas as pd

from gates import Check

KEYS = ("asset", "field", "event_date")
FACT_COLUMNS = (*KEYS, "known_at", "value")


def asof(facts: pd.DataFrame, when, keys: Sequence[str] = KEYS) -> pd.DataFrame:
    """What the fund knew at `when`: the latest version of each fact with known_at <= when."""
    when = pd.Timestamp(when)
    known = facts[facts["known_at"] <= when]
    latest = known.sort_values("known_at", kind="stable").groupby(list(keys), sort=False).tail(1)
    return latest.sort_values(list(keys), kind="stable").reset_index(drop=True)


def panel_asof(facts: pd.DataFrame, field: str, when) -> pd.DataFrame:
    """Wide event_date x asset panel of one field as it was known at `when`."""
    view = asof(facts[facts["field"] == field], when)
    return view.pivot(index="event_date", columns="asset", values="value").sort_index()


def universe_asof(membership: pd.DataFrame, when) -> list[str]:
    """Assets listed on `when`, including ones that were delisted later."""
    when = pd.Timestamp(when)
    alive = (membership["start"] <= when) & (membership["end"].isna() | (membership["end"] > when))
    return sorted(membership.loc[alive, "asset"].unique())


def digest(frame: pd.DataFrame) -> str:
    """Order-independent fingerprint of a snapshot. Store it the day the snapshot is made."""
    canon = frame.sort_values(list(frame.columns), kind="stable").reset_index(drop=True)
    payload = canon.to_csv(index=False, float_format="%.17g", date_format="%Y-%m-%dT%H:%M:%S.%f")  # lossless for float64
    return hashlib.sha256(payload.encode()).hexdigest()


def gate_data_store(
    facts: pd.DataFrame,
    membership: pd.DataFrame,
    probe_dates: Sequence,
    recorded_digests: Mapping | None = None,
) -> list[Check]:
    """Done when any past day rebuilds exactly and the universe is included.

    recorded_digests maps a past date to the digest stored when that day was
    "today". Pass it once the store has history; it is the strongest check.
    """
    checks: list[Check] = []

    missing = [c for c in FACT_COLUMNS if c not in facts.columns]
    checks.append(Check("facts carry event_date and known_at", not missing, f"missing {missing}" if missing else ""))
    if missing:
        return checks

    early = int((facts["known_at"] < facts["event_date"]).sum())
    checks.append(Check("no fact is known before it happened", early == 0, f"{early} rows have known_at < event_date"))

    version_key = [*KEYS, "known_at"]
    clashes = int(facts.duplicated(version_key, keep=False).sum())
    checks.append(Check("one value per fact version (no in-place overwrite)", clashes == 0, f"{clashes} clashing rows"))

    # A later restatement must not change what any earlier day saw.
    last_known = facts["known_at"].max()
    restated = facts.sample(frac=0.2, random_state=0).assign(
        value=lambda d: d["value"] * 1.5 + 1.0, known_at=last_known + pd.Timedelta(days=1)
    )
    revised = pd.concat([facts, restated], ignore_index=True)
    stable = all(digest(asof(facts, d)) == digest(asof(revised, d)) for d in probe_dates)
    checks.append(Check("past snapshots survive later restatements", stable, f"{len(probe_dates)} probe dates"))

    if recorded_digests:
        drifted = [str(d) for d, h in recorded_digests.items() if digest(asof(facts, d)) != h]
        checks.append(Check("stored digests of past days still match", not drifted, f"drifted: {drifted[:5]}" if drifted else f"{len(recorded_digests)} days"))

    dead = membership.loc[membership["end"].notna(), "asset"].nunique()
    then, now = set(universe_asof(membership, min(probe_dates))), set(universe_asof(membership, facts["known_at"].max()))
    checks.append(Check("universe keeps delisted names", dead > 0 and bool(then - now), f"{dead} delisted assets, {len(then - now)} in the oldest probe universe"))
    return checks
