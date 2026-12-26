#!/usr/bin/env python3
"""Validate the ORT source lock file structure and consistency.

Checks that:
  - All 4 required targets are present with correct target triples.
  - Each target has required fields (runner, cmake_args, artifact_name, etc.).
  - The upstream commit SHA is a 40-char hex string.
  - The C API level is declared.
  - Toolchain versions are declared.

Usage::

    python scripts/validate_source_lock.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from lock_validation import is_hex_sha, missing_required_keys, run_lock_validator

ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = ROOT / "ort" / "source-lock.json"

REQUIRED_TARGETS = {
    "x86_64-apple-darwin",
    "x86_64-unknown-linux-gnu",
    "aarch64-unknown-linux-gnu",
    "x86_64-pc-windows-msvc-cpu",
}

TARGET_REQUIRED_FIELDS = {
    "runner", "cmake_args", "artifact_name", "execution_providers",
    "archive_format", "companion_libraries", "deployment_target",
}


def validate_lock(lock: dict[str, Any]) -> list[str]:
    errors: list[str] = []

    # Check lock version.
    if lock.get("lock_version") != "openkara.ort-source-lock/v1":
        errors.append(f"unexpected lock_version: {lock.get('lock_version')}")

    # Check upstream.
    upstream = lock.get("upstream", {})
    if not upstream.get("tag"):
        errors.append("upstream.tag missing")
    commit_sha = upstream.get("commit_sha")
    if not commit_sha:
        errors.append("upstream.commit_sha missing")
    elif not isinstance(commit_sha, str) or len(commit_sha) != 40:
        length = len(commit_sha) if isinstance(commit_sha, str) else "non-string"
        errors.append(f"upstream.commit_sha must be 40 hex chars, got {length}")
    elif not is_hex_sha(commit_sha):
        errors.append("upstream.commit_sha must be valid hex")
    if not upstream.get("repo"):
        errors.append("upstream.repo missing")

    # Check targets.
    targets = lock.get("targets", {})
    missing = REQUIRED_TARGETS - set(targets.keys())
    if missing:
        errors.append(f"missing targets: {missing}")
    extra = set(targets.keys()) - REQUIRED_TARGETS
    if extra:
        errors.append(f"unknown targets: {extra}")

    for target_name, target_config in targets.items():
        missing_fields = missing_required_keys(target_config, TARGET_REQUIRED_FIELDS)
        if missing_fields:
            errors.append(f"{target_name}: missing fields: {missing_fields}")

        # Check artifact_name matches target OS.
        art = target_config.get("artifact_name", "")
        if "darwin" in target_name and not art.endswith(".dylib"):
            errors.append(f"{target_name}: artifact_name should end with .dylib, got {art}")
        elif "linux" in target_name and not art.endswith(".so"):
            errors.append(f"{target_name}: artifact_name should end with .so, got {art}")
        elif "windows" in target_name and not art.endswith(".dll"):
            errors.append(f"{target_name}: artifact_name should end with .dll, got {art}")

        # Check cmake_args has BUILD_SHARED_LIB=ON.
        cmake_args = target_config.get("cmake_args", [])
        if "-Donnxruntime_BUILD_SHARED_LIB=ON" not in cmake_args:
            errors.append(f"{target_name}: cmake_args must include -Donnxruntime_BUILD_SHARED_LIB=ON")

        # Check execution_providers includes cpu.
        eps = target_config.get("execution_providers", [])
        if "cpu" not in eps:
            errors.append(f"{target_name}: execution_providers must include 'cpu'")

    # Check C API level: the lock must NOT carry a manually maintained
    # ort_api_version (it is derived from the pinned source header at build
    # time) and must NOT carry rust_ort_crate_version (the app owns that).
    c_api = lock.get("c_api_level", {})
    if "ort_api_version" in c_api:
        errors.append(
            "c_api_level.ort_api_version must not be manually maintained in "
            "the source lock; it is parsed from the pinned ORT header at build "
            "time and recorded in build-manifest.json"
        )
    if "rust_ort_crate_version" in c_api:
        errors.append(
            "c_api_level.rust_ort_crate_version must not be in the "
            "infrastructure source lock; the app owns its Rust binding version"
        )

    # Check toolchain.
    toolchain = lock.get("toolchain", {})
    missing_toolchain = missing_required_keys(
        toolchain, {"cmake_minimum_version", "python_version"}
    )
    for field in sorted(missing_toolchain):
        errors.append(f"toolchain.{field} missing")

    # Check submodules: every submodule must have expected_sha (40 hex chars).
    submodules = lock.get("submodules", {})
    for path, info in submodules.items():
        if "expected_sha" not in info:
            errors.append(f"submodules.{path}: expected_sha missing")
            continue
        sha = info["expected_sha"]
        if not isinstance(sha, str) or len(sha) != 40:
            length = len(sha) if isinstance(sha, str) else "non-string"
            errors.append(f"submodules.{path}: expected_sha must be 40 hex chars, got {length}")
            continue
        if not is_hex_sha(sha):
            errors.append(f"submodules.{path}: expected_sha must be valid hex")
        if "repo" not in info:
            errors.append(f"submodules.{path}: repo missing")

    # Check deps entries: every entry must have sha1 and url.
    deps = lock.get("deps", {}).get("entries", {})
    for name, info in deps.items():
        for field in sorted(missing_required_keys(info, {"sha1", "url"})):
            errors.append(f"deps.entries.{name}: {field} missing")

    return errors


def main() -> int:
    return run_lock_validator(
        LOCK_PATH,
        "source lock",
        validate_lock,
        lambda lock: (
            f"OK: source lock valid ({len(lock['targets'])} targets, "
            f"ORT {lock['upstream']['tag']})"
        ),
    )


if __name__ == "__main__":
    raise SystemExit(main())
