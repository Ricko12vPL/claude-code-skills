# API and data design

Contents: REST conventions, errors, pagination, idempotency, versioning, schema
design, zero-downtime migrations, queries.

## REST conventions

| Operation | Request | Success |
|---|---|---|
| List | `GET /orders?status=open&limit=50` | 200 with items and a cursor |
| Read | `GET /orders/{id}` | 200, or 404 |
| Create | `POST /orders` | 201 with `Location` header |
| Replace | `PUT /orders/{id}` | 200 |
| Partial update | `PATCH /orders/{id}` | 200 |
| Delete | `DELETE /orders/{id}` | 204 |
| Action that is not CRUD | `POST /orders/{id}/cancel` | 200 or 202 |

- Plural nouns for resources; nesting at most one level deep.
- `GET`, `PUT` and `DELETE` are idempotent by definition; keep them so.
- 400 for malformed input, 401 not authenticated, 403 not allowed, 404 not found,
  409 conflict with current state, 422 well-formed but invalid, 429 rate limited.
- Never return 200 with an error inside the body.

## Errors

One shape for every error, so clients write one handler:

```json
{
  "error": {
    "code": "insufficient_funds",
    "message": "Account balance is lower than the order value.",
    "details": [{"field": "quantity", "issue": "exceeds available balance"}],
    "request_id": "req_8f3a2c"
  }
}
```

`code` is stable and machine-readable; `message` is for people and may change.
Never leak stack traces, SQL or internal hostnames.

## Pagination

Use cursor pagination for anything that grows: `?limit=50&cursor=<opaque>`,
returning `next_cursor`. Offset pagination skips or repeats rows when data
changes between pages and gets slower with depth. Always cap `limit`.

## Idempotency

For `POST` requests that create or charge, accept an `Idempotency-Key` header.
A repeat with the same key returns the stored result instead of acting again,
which is what makes client retries safe. Three details decide whether it works:

- Claim the key atomically before acting (a unique constraint, inserted in the
  same transaction as the state change), so two concurrent requests cannot both
  proceed.
- Pass the same key to the downstream provider (a payment API) so that it
  deduplicates too. Otherwise a crash after the charge and before the local
  write leads to a second charge on retry.
- Record the claim as in progress, and on retry of an in-progress key look up
  the outcome at the provider before deciding.

## Versioning

Adding optional fields and new endpoints is not a breaking change. Removing or
renaming a field, changing a type or tightening validation is. Put the major
version in the path (`/v1/`), support the previous one for an announced period,
and tell clients to ignore unknown fields.

## Schema design

- Normalise first. Denormalise a specific read path later, with a measurement.
- Every table has a primary key; foreign keys and `NOT NULL` are enforced by the
  database, not by hope.
- Store timestamps in UTC with time zone; store money as integer minor units or
  a decimal type, never floating point.
- Index the columns you filter and join on. Each index slows writes, so remove
  unused ones.
- Soft deletes complicate every query; use them only when a requirement needs
  the row kept.

## Zero-downtime migrations: expand, migrate, contract

Old and new code run side by side during a deploy, so a schema change must be
compatible with both.

| Step | Change | Deploy |
|---|---|---|
| 1 Expand | add the new column or table, nullable, no code uses it yet | schema only |
| 2 Dual write | code writes old and new | code |
| 3 Backfill | copy existing rows in small batches | job |
| 4 Switch reads | code reads the new shape | code |
| 5 Contract | stop writing the old shape, then drop it | code, then schema |

Steps 1 to 4 are each separately deployable and reversible. Step 5 is not: once
the old column is dropped its data is gone. Run it only after a rollback window
in which no deployed version reads the old shape, and take a backup first.
Renaming a column in one step breaks whichever version is not expecting it. On large tables, check that
the migration does not take a long lock (adding an index concurrently, adding a
constraint as not-valid then validating).

## Queries

- A query inside a loop is the N+1 problem: fetch related rows in one query with
  a join or an `IN` list.
- Read the query plan for anything on a hot path.
- Keep transactions short, and never hold one open across a network call.
- Select the columns you need.
