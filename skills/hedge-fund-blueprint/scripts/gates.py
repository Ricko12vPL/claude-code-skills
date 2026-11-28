"""Shared result type for the build-sheet gates.

A gate is a function that returns a list of Check objects. A build is done
when every Check passes on real data, not on the synthetic demo.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    detail: str = ""


def report(title: str, checks: list[Check]) -> bool:
    """Print one gate as a table and return True when every check passed."""
    print(f"\n{title}")
    for c in checks:
        mark = "PASS" if c.passed else "FAIL"
        print(f"  [{mark}] {c.name}" + (f"  ({c.detail})" if c.detail else ""))
    return all(c.passed for c in checks)
