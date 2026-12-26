#!/usr/bin/env python3
"""Single-pass verified downloads and streaming zip-member verification."""

from __future__ import annotations

import hashlib
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import archive_utils

COPY_BUFFER_SIZE = archive_utils.COPY_BUFFER_SIZE


def sha256_file(path: Path) -> tuple[int, str]:
    """Return ``(byte size, SHA-256 hex digest)`` for ``path`` in one pass."""
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(COPY_BUFFER_SIZE), b""):
            size += len(chunk)
            digest.update(chunk)
    return size, digest.hexdigest()


def _matches_expected(actual_size: int, actual_sha256: str, expected_size: int | None, expected_sha256: str | None) -> bool:
    if expected_size is not None and actual_size != expected_size:
        return False
    if expected_sha256 is not None and actual_sha256 != expected_sha256:
        return False
    return True


def _verification_error(
    url: str,
    actual_size: int,
    actual_sha256: str,
    expected_size: int | None,
    expected_sha256: str | None,
) -> ValueError:
    if expected_size is not None and expected_sha256 is not None:
        return ValueError(
            f"{url}: expected {expected_size} bytes sha256 {expected_sha256}, "
            f"got {actual_size} bytes sha256 {actual_sha256}"
        )
    if expected_size is not None:
        return ValueError(f"{url}: expected {expected_size} bytes, got {actual_size} bytes")
    return ValueError(f"{url}: expected sha256 {expected_sha256}, got {actual_sha256}")


def download_verified(
    url: str,
    dest: Path,
    *,
    expected_size: int | None = None,
    expected_sha256: str | None = None,
    timeout: int = 300,
    reuse_existing: bool = False,
) -> Path:
    """Download ``url`` to ``dest`` while hashing the bytes as they are written.

    A verified existing destination is reused. Otherwise the response is written
    to ``dest.part`` exactly once, hashed in the same pass, validated against any
    supplied expectations, and atomically moved into place. The partial file is
    always removed if any part of the operation fails.
    """
    if dest.is_file():
        if expected_size is None and expected_sha256 is None:
            if reuse_existing:
                return dest
        else:
            actual_size, actual_sha256 = sha256_file(dest)
            if _matches_expected(actual_size, actual_sha256, expected_size, expected_sha256):
                return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + ".part")
    digest = hashlib.sha256()
    written = 0
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response, partial.open("wb") as out:
            while chunk := response.read(COPY_BUFFER_SIZE):
                out.write(chunk)
                digest.update(chunk)
                written += len(chunk)
        actual_sha256 = digest.hexdigest()
        if not _matches_expected(written, actual_sha256, expected_size, expected_sha256):
            raise _verification_error(url, written, actual_sha256, expected_size, expected_sha256)
        partial.replace(dest)
    except Exception:
        try:
            partial.unlink()
        except FileNotFoundError:
            pass
        raise
    return dest


def _validated_zip_infos(zf: zipfile.ZipFile) -> dict[str, zipfile.ZipInfo]:
    """Validate zip member metadata and return regular files in archive order."""
    files: dict[str, zipfile.ZipInfo] = {}
    seen: set[str] = set()
    total_size = 0
    member_count = 0
    for info in zf.infolist():
        member_count += 1
        archive_utils._check_member_count(member_count)
        if info.is_dir():
            continue
        name = archive_utils._check_traversal(info.filename)
        total_size = archive_utils._validate_file_output(name, info.file_size, total_size, seen)
        seen.add(name)
        files[name] = info
    return files


def verify_zip_members(path: Path, expected_members: dict[str, dict[str, Any]]) -> None:
    """Verify exact zip membership and per-member size/SHA-256 in streaming passes."""
    with zipfile.ZipFile(path, "r") as zf:
        files = _validated_zip_infos(zf)
        if set(files) != set(expected_members):
            missing = sorted(set(expected_members) - set(files))
            extra = sorted(set(files) - set(expected_members))
            raise ValueError(f"{path.name}: wheel member mismatch (missing={missing}, extra={extra})")
        for name, info in files.items():
            digest = hashlib.sha256()
            size = 0
            with zf.open(info) as stream:
                for chunk in iter(lambda: stream.read(COPY_BUFFER_SIZE), b""):
                    size += len(chunk)
                    digest.update(chunk)
            expected = expected_members[name]
            if (size, digest.hexdigest()) != (expected["size"], expected["sha256"]):
                raise ValueError(
                    f"{path.name}: member {name} mismatch "
                    f"(expected {expected['size']} {expected['sha256']}, got {size} {digest.hexdigest()})"
                )
