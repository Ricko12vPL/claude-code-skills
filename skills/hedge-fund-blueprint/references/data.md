# Data layer: what was known

Read this when building or reviewing Build 01, or when a backtest looks too good.

Contents: two clocks, schema, what `known_at` means per data type, universe and
identifiers, corporate actions, layout and queries, daily digest, when to scale, the gate.

## Two clocks on every fact

A fund only ever asks one question of its data: what did we know at time T? Answering
it needs two timestamps on every value.

| Column | Meaning | Example for a Q1 balance sheet |
|---|---|---|
| `event_date` | the day or period the value describes | 2024-03-31 |
| `known_at` | the first moment the fund could have seen this exact value | 2024-05-15 21:04 UTC |

A correction or restatement is a new row with a later `known_at`. Rows are never
updated or deleted. This single rule is what makes a past day rebuildable, and its
absence is why most first backtests are wrong: the database holds today's version
of history, and the simulation trades on numbers nobody had.

## Schema

Long layout, one row per version of a fact:

```
asset | field | event_date | known_at | value | source
```

`asset` is a permanent internal id, never a ticker. Keep `source` so a bad vendor
file can be traced and backed out by appending corrections.

## What known_at means for each kind of data

`known_at` is when the value reached you, not when the vendor says it was true.

| Data | Set known_at to | Trap |
|---|---|---|
| Daily close | exchange close plus your ingestion delay | using the close to trade at that same close |
| Fundamentals | filing acceptance time, or vendor delivery if later | using fiscal period end; that is weeks too early |
| Analyst estimates | the later of publication time and delivery to you | consensus snapshots rebuilt later with revised members |
| Alt data (text, web, card spend) | the time your pipeline first stored it | vendor history backfilled after the fact looks cleaner than what a live feed delivered |
| Index membership | announcement or effective date, whichever you could act on | today's constituents applied to the past |

For history you did not collect yourself, buy the vendor's point-in-time (vintage)
files where they exist. A plain history holds today's values, restatements included,
and no lag turns a 2024 restatement of a 2020 figure into what was known in 2020.
Where only a plain history exists, lag it conservatively, label every result built
on it as not point-in-time, and start recording your own `known_at` from day one.
The honest live record replaces the vendor backfill as it accumulates.

## Universe and identifiers

- Keep a security master with a permanent id and dated ticker, exchange and name changes.
- Store listing intervals (`start`, `end`). A dead company stays in the table forever.
  Dropping delisted names inflates every long-only result, because the survivors are
  the ones that went up.
- Give delisted assets a final value equal to what a holder actually received:
  merger cash or shares, later distributions, or zero when the shares were
  cancelled. The last traded price of a bankrupt company overstates it.

## Corporate actions

Store raw prices plus split and dividend events as their own point-in-time facts.
Build adjusted series on read, as of the date being simulated. A pre-adjusted price
history bakes future splits into past prices, which changes price-level features
(a stock at 400 before a 4:1 split shows as 100).

## Layout and queries to start with

Parquet files partitioned by field and year, queried with DuckDB. No server, the
whole store is a directory you can copy, and it handles daily data for thousands
of assets on a laptop.

```sql
-- write
COPY (SELECT *, year(event_date) AS year FROM staging)
TO 'store/facts' (FORMAT parquet, PARTITION_BY (field, year));

-- snapshot: every fact as it was known at one moment
SELECT asset, field, event_date, value
FROM read_parquet('store/facts/**/*.parquet', hive_partitioning = true)
WHERE known_at <= TIMESTAMP '2024-06-28 22:00:00'
QUALIFY row_number() OVER (PARTITION BY asset, field, event_date ORDER BY known_at DESC) = 1;
```

Joining slow data to daily decision times:

```sql
SELECT d.asset, d.decision_time, f.event_date, f.value AS book_value
FROM decisions d
ASOF LEFT JOIN fundamentals f
  ON d.asset = f.asset AND d.decision_time >= f.known_at;
```

`ASOF JOIN` returns the most recently published row, which can be a restatement of
an older quarter rather than the newest quarter. When you need "latest period as
known then", take the snapshot first, then pick the max `event_date` per asset.
In Polars the equivalent is `join_asof(..., by="asset", strategy="backward")`.

`scripts/pit.py` has the same reads for pandas: `asof`, `panel_asof`, `universe_asof`.

## Daily digest

Each day, after ingestion, compute `digest(asof(facts, today))` and store it. Later,
recompute it for that date and compare. A mismatch means history was edited in
place. This is the cheapest audit a fund can run and it is the core of the gate.

## When to move past Parquet and DuckDB

Move when you can name the limit you hit: intraday tick or order book data, tens of
researchers reading concurrently, or datasets beyond what one machine scans in
seconds. kdb+ is the industry default for tick data; ClickHouse is the common
open-source choice. The two-clock schema carries over unchanged.

## The gate

Done when any past day rebuilds exactly, universe included.

```python
from pit import gate_data_store
checks = gate_data_store(facts, membership, probe_dates, recorded_digests)
```

It checks that both clocks exist, that nothing is known before it happened, that no
fact version was overwritten, that later restatements leave earlier snapshots
unchanged, that stored digests still match, and that the universe on an old date
contains names that have since delisted.
