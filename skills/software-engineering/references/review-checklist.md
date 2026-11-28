# Review checklists

Contents: pull request, security, release. Use the section that matches the task;
skip items that do not apply instead of forcing an answer.

## Pull request

Correctness
- [ ] The change does what the ticket or description says, and only that
- [ ] Edge cases: empty, null, zero, negative, very large, duplicate, concurrent
- [ ] Failure paths: what happens on timeout, partial failure, retry
- [ ] No behaviour change hidden inside a refactor

Design
- [ ] Fits the existing structure, or the deviation is explained
- [ ] No new dependency without a reason
- [ ] Public interfaces are small and hard to misuse
- [ ] No speculative generality

Tests
- [ ] New behaviour has tests that would fail without the change
- [ ] A bug fix has a regression test
- [ ] Tests assert on behaviour, not on implementation details
- [ ] Tests are deterministic: no sleeps, real clocks or shared state

Operability
- [ ] Errors are logged with enough context to diagnose, without secrets
- [ ] New code paths have metrics or are covered by existing ones
- [ ] Configuration has safe defaults and is documented
- [ ] Migration is backward compatible and reversible

Readability
- [ ] Names carry intent; no misleading comments
- [ ] The diff is small enough to review properly; otherwise ask for a split

## Security

- [ ] All external input validated: type, length, range, format
- [ ] Queries are parameterised; no string-built SQL, shell commands or file paths
- [ ] Authorization checked on the server for every object accessed
- [ ] No secrets, tokens or personal data in code, logs, URLs or error messages
- [ ] Output encoded for its context (HTML, JSON, shell)
- [ ] File uploads restricted by type and size and stored outside the web root
- [ ] Outbound requests to user-supplied URLs are restricted (SSRF)
- [ ] Deserialisation of untrusted data uses a safe format
- [ ] Rate limits on authentication and expensive endpoints
- [ ] New dependencies are maintained, pinned and free of known vulnerabilities

## Release

- [ ] CI green on the commit being released
- [ ] Migrations applied in a staging environment against production-like data
- [ ] Feature flag or staged rollout for risky changes
- [ ] Dashboards and alerts cover the change
- [ ] Rollback step written down and tried
- [ ] Someone is watching during and after the rollout
