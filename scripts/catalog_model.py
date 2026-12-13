#!/usr/bin/env python3
"""Typed models and invariant checks for the OpenKara artifact catalog.

This module is the single Python authority for catalog entity shapes. The JSON
Schema files in ``catalog/`` enforce field-level structure; this module enforces
the cross-field invariants that JSON Schema cannot express (artifact identity,
compatibility-edge referential integrity, target/provider consistency, immutable
URLs, and cross-release generation monotonicity).

See ``docs/catalog-contract.md`` for the consumer contract.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

SCHEMA_VERSION_RELEASE = "openkara.catalog/release-v1"
SCHEMA_VERSION_CHANNEL = "openkara.catalog/channel-v1"

CATALOG_DIR = Path(__file__).resolve().parents[1] / "catalog"
RELEASE_SCHEMA_PATH = CATALOG_DIR / "schema-release-v1.json"
CHANNEL_SCHEMA_PATH = CATALOG_DIR / "schema-channel-v1.json"
FIXTURES_DIR = CATALOG_DIR / "fixtures"

#: Every runtime target OpenKara ships. A model may be portable (``None``) but
#: a runtime always targets exactly one of these.
SUPPORTED_TARGET_TRIPLES: frozenset[str] = frozenset(
    {
        "aarch64-apple-darwin",
        "x86_64-apple-darwin",
        "x86_64-unknown-linux-gnu",
        "aarch64-unknown-linux-gnu",
        "x86_64-pc-windows-msvc",
        "x86_64-pc-windows-msvc-cpu",
    }
)

RELEASE_ID_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}-[0-9]{3}$")
ARTIFACT_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")

# --------------------------------------------------------------------------- #
# Enums
# --------------------------------------------------------------------------- #


class ArtifactKind(str, Enum):
    MODEL = "model"
    RUNTIME = "runtime"
    BUNDLE = "bundle"


class Profile(str, Enum):
    BALANCED = "balanced"
    QUALITY = "quality"
    KARAOKE_2STEM = "karaoke_2stem"


class TensorInterface(str, Enum):
    WAVEFORM = "waveform"
    SPECTRAL_CORE = "spectral-core"


class Precision(str, Enum):
    FP32 = "fp32"
    MIXED_FP16 = "mixed-fp16"
    INT8_SELECTIVE = "int8-selective"


class GraphFormat(str, Enum):
    ONNX = "onnx"
    ORT = "ort"


class ExecutionProvider(str, Enum):
    CPU = "cpu"
    XNNPACK = "xnnpack"
    COREML = "coreml"
    DIRECTML = "directml"


class StemProfile(str, Enum):
    FOUR_STEM = "four-stem"
    KARAOKE_2STEM = "karaoke_2stem"


class ChannelName(str, Enum):
    STABLE = "stable"
    CANDIDATE = "candidate"


class CompatibilityStatus(str, Enum):
    SUPPORTED = "supported"
    DEPRECATED = "deprecated"


# --------------------------------------------------------------------------- #
# Typed accessors
# --------------------------------------------------------------------------- #


@dataclass
class ArtifactRef:
    """Index of artifacts in a release manifest by id and kind."""

    by_id: dict[str, dict[str, Any]] = field(default_factory=dict)
    models: dict[str, dict[str, Any]] = field(default_factory=dict)
    runtimes: dict[str, dict[str, Any]] = field(default_factory=dict)
    bundles: dict[str, dict[str, Any]] = field(default_factory=dict)


def index_artifacts(manifest: dict[str, Any]) -> ArtifactRef:
    ref = ArtifactRef()
    for kind_list, bucket in (
        ("models", ref.models),
        ("runtimes", ref.runtimes),
        ("bundles", ref.bundles),
    ):
        for art in manifest.get("artifacts", {}).get(kind_list, []):
            aid = art.get("artifact_id")
            if aid is not None:
                ref.by_id[aid] = art
                bucket[aid] = art
    return ref


# --------------------------------------------------------------------------- #
# Errors and invariant checks
# --------------------------------------------------------------------------- #
#
# The error types and invariant checkers live in ``catalog_invariants`` (where
# ``validate_release_invariants`` is decomposed into focused single-
# responsibility checkers) and are re-exported here so the public API,
# ``__all__``, error codes, paths, and messages are unchanged.

from catalog_invariants import (  # noqa: E402
    TARGET_ARCH_OS,
    CatalogIntegrityError,
    ValidationError,
    assert_generations_monotonic,
    validate_channel_invariants,
    validate_release_invariants,
)


__all__ = [
    "SCHEMA_VERSION_RELEASE",
    "SCHEMA_VERSION_CHANNEL",
    "CATALOG_DIR",
    "RELEASE_SCHEMA_PATH",
    "CHANNEL_SCHEMA_PATH",
    "FIXTURES_DIR",
    "SUPPORTED_TARGET_TRIPLES",
    "TARGET_ARCH_OS",
    "ArtifactKind",
    "Profile",
    "TensorInterface",
    "Precision",
    "GraphFormat",
    "ExecutionProvider",
    "StemProfile",
    "ChannelName",
    "CompatibilityStatus",
    "ValidationError",
    "CatalogIntegrityError",
    "ArtifactRef",
    "index_artifacts",
    "validate_release_invariants",
    "validate_channel_invariants",
    "assert_generations_monotonic",
]


if __name__ == "__main__":
    sys.exit(0)
