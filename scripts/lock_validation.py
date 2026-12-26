#!/usr/bin/env python3
"""Shared helpers for source-lock validators.

The model and ORT source locks remain separate CLI entry points because they
have different workflow-triggering ownership. This module centralizes only the
validation primitives they share: immutable SHA shape checks, required-key
set differences, JSON loading, and error/exit-code handling.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Callable


def is_hex_sha(value: Any, length: int = 40) -> bool:
    """Return True when ``value`` is a hex commit SHA of ``length`` chars."""
    if not isinstance(value, str) or len(value) != length:
        return False
    try:
        int(value, 16)
    except ValueError:
        return False
    return True


def missing_required_keys(mapping: Any, required: set[str]) -> set[str]:
    """Return the required keys absent from a JSON object."""
    if not isinstance(mapping, dict):
        return set(required)
    return set(required) - set(mapping.keys())


def load_json_lock(lock_path: Path) -> dict[str, Any]:
    with lock_path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def run_lock_validator(
    lock_path: Path,
    description: str,
    validate: Callable[[dict[str, Any]], list[str]],
    success_message: Callable[[dict[str, Any]], str],
) -> int:
    """Run one lock validator CLI with uniform loading, errors, and exit codes."""
    if not lock_path.is_file():
        print(f"ERROR: {description} not found: {lock_path}", file=sys.stderr)
        return 1

    lock = load_json_lock(lock_path)
    errors = validate(lock)
    if errors:
        print(f"ERROR: {description} validation failed:", file=sys.stderr)
        for error in errors:
            print(f"  {error}", file=sys.stderr)
        return 1

    print(success_message(lock))
    return 0
