#!/usr/bin/env python3
"""Shared canonical JSON, digest, and archive-inspection helpers for catalog tooling."""

from __future__ import annotations

import gzip
import hashlib
import json
import tarfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Iterable

import archive_utils
import ort_api_version

# A small streaming window keeps peak memory bounded even though the Python
# gzip/tarfile stack may hold several buffers at once. 128 KiB is large enough
# that hashing remains compression-bound on multi-megabyte runtime archives.
INSPECTION_BUFFER_SIZE = 128 * 1024


@dataclass(frozen=True)
class ArchiveInspection:
    """Result of one streaming pass over an archive.

    ``file_digests`` is keyed by normalized archive-relative member name.
    ``extracted_files`` contains bytes only for the member names requested
    through ``extract_names`` (also keyed by normalized member name).
    """

    file_digests: dict[str, dict[str, Any]]
    extracted_files: dict[str, bytes]
    ort_api_level: int | None = None


def canonical_json_bytes(doc: Any) -> bytes:
    """Serialize ``doc`` in the catalog's canonical byte form."""
    return (
        json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    ).encode("utf-8")


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def dump_json(path: Path, doc: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical_json_bytes(doc))


def sha256_file(path: Path) -> tuple[int, str]:
    """Return ``(size, sha256)`` for ``path`` in one streaming pass."""
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        return stream.tell(), digest


def parse_runtime_archive_target(archive_name: str) -> tuple[str, str, str, bool]:
    """Return ``(target_triple, arch, os, is_reduced)`` from a runtime archive name."""
    base = archive_name
    if base.endswith(".tar.gz"):
        base = base[:-7]
    elif base.endswith(".zip"):
        base = base[:-4]
    segments = base.split("-openkara-")
    if len(segments) != 2:
        raise ValueError(f"cannot parse target from {archive_name}")
    target = segments[1]
    is_reduced = target.endswith("-reduced")
    if is_reduced:
        target = target[: -len("-reduced")]
    if "darwin" in target:
        os_name = "macos"
    elif "linux" in target:
        os_name = "linux"
    elif "windows" in target:
        os_name = "windows"
    else:
        raise ValueError(f"unknown OS in target: {target}")
    if target.startswith("aarch64"):
        arch = "aarch64"
    elif target.startswith("x86_64"):
        arch = "x86_64"
    else:
        raise ValueError(f"unknown arch in target: {target}")
    return target, arch, os_name, is_reduced


def _read_member(
    stream: BinaryIO,
    *,
    capture: bool,
) -> tuple[int, str, bytes | None]:
    digest = hashlib.sha256()
    chunks: list[bytes] | None = [] if capture else None
    size = 0
    for chunk in iter(lambda: stream.read(INSPECTION_BUFFER_SIZE), b""):
        size += len(chunk)
        digest.update(chunk)
        if chunks is not None:
            chunks.append(chunk)
    payload = b"".join(chunks) if chunks is not None else None
    return size, digest.hexdigest(), payload


class _InspectionPass:
    def __init__(self, extract_names: set[str], parse_ort_api: bool) -> None:
        self.extract_names = extract_names
        self.parse_ort_api = parse_ort_api
        self.file_digests: dict[str, dict[str, Any]] = {}
        self.extracted_files: dict[str, bytes] = {}
        self.ort_api_level: int | None = None
        self.seen: set[str] = set()
        self.total_size = 0
        self.ort_header_seen = False

    def inspect_file(
        self,
        name: str,
        declared_size: int,
        stream: BinaryIO,
    ) -> None:
        self.total_size = archive_utils._validate_file_output(
            name, declared_size, self.total_size, self.seen
        )
        is_ort_header = (
            name == "include/onnxruntime_c_api.h"
            or name.endswith("/include/onnxruntime_c_api.h")
        )
        capture = name in self.extract_names or (
            self.parse_ort_api and is_ort_header and not self.ort_header_seen
        )
        size, sha256, payload = _read_member(stream, capture=capture)
        if size != declared_size:
            raise ValueError(
                f"archive member size mismatch: {name} "
                f"(declared={declared_size} read={size})"
            )
        self.seen.add(name)
        self.file_digests[name] = {"size": size, "sha256": sha256}
        if name in self.extract_names:
            self.extracted_files[name] = payload if payload is not None else b""
        if self.parse_ort_api and is_ort_header and not self.ort_header_seen:
            self.ort_api_level = ort_api_version.parse_header(
                (payload if payload is not None else b"").decode("utf-8")
            )
            self.ort_header_seen = True


def inspect_archive(
    path: Path,
    *,
    extract_names: Iterable[str] | None = None,
    parse_ort_api: bool = False,
) -> ArchiveInspection:
    """Inspect a tar.gz/zip archive in one pass over every file member.

    Every regular file is streamed exactly once: its size and SHA-256 are
    computed without materializing it, requested members are captured, and the
    ORT C API header is parsed when requested. The traversal, link, duplicate,
    member-count, and extracted-size checks are the same checks used by
    ``archive_utils``.
    """
    inspector = _InspectionPass(set(extract_names or ()), parse_ort_api)
    member_count = 0

    if path.name.endswith(".tar.gz") or path.suffix == ".tgz":
        # tarfile's built-in "r|gz" reader stops at the first concatenated
        # gzip member; gzip.open handles the full continuous decompressed stream.
        with gzip.open(path, "rb") as compressed:
            with tarfile.open(fileobj=compressed, mode="r|") as archive:
                for member in archive:
                    member_count += 1
                    name = archive_utils._validate_member_metadata(
                        member.name, member_count
                    )
                    if member.issym() or member.islnk():
                        archive_utils._check_link_escape(
                            member.name, member.linkname, Path(".")
                        )
                        continue
                    if not member.isfile():
                        continue
                    stream = archive.extractfile(member)
                    if stream is None:
                        continue
                    with stream:
                        inspector.inspect_file(name, member.size, stream)
    elif path.suffix in (".zip", ".whl"):
        with zipfile.ZipFile(path, "r") as archive:
            for info in archive.infolist():
                member_count += 1
                archive_utils._check_member_count(member_count)
                if info.is_dir():
                    continue
                name = archive_utils._check_traversal(info.filename)
                with archive.open(info) as stream:
                    inspector.inspect_file(name, info.file_size, stream)
    else:
        raise ValueError(f"unknown archive format: {path.name}")

    return ArchiveInspection(
        file_digests=inspector.file_digests,
        extracted_files=inspector.extracted_files,
        ort_api_level=inspector.ort_api_level,
    )
