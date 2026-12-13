#!/usr/bin/env python3
"""Cross-field invariant checks for the OpenKara artifact catalog.

Decomposed single-responsibility checkers behind the three public entry points
``validate_release_invariants``, ``validate_channel_invariants`` and
``assert_generations_monotonic`` (re-exported by ``catalog_model``). The JSON
Schema files in ``catalog/`` enforce field-level structure; this module
enforces the invariants JSON Schema cannot express (artifact identity,
compatibility-edge referential integrity, target/provider consistency,
immutable URLs, and cross-release generation monotonicity).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

TARGET_ARCH_OS: dict[str, tuple[str, str]] = {
    "aarch64-apple-darwin": ("aarch64", "macos"),
    "x86_64-apple-darwin": ("x86_64", "macos"),
    "x86_64-unknown-linux-gnu": ("x86_64", "linux"),
    "aarch64-unknown-linux-gnu": ("aarch64", "linux"),
    "x86_64-pc-windows-msvc": ("x86_64", "windows"),
    "x86_64-pc-windows-msvc-cpu": ("x86_64", "windows"),
}

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

#: URL must contain an immutable segment: a GitHub release download tag, or a
#: content-addressed (40/64 hex) path. This rejects mutable "latest" URLs.
_IMMUTABLE_URL_RE = re.compile(
    r"^https://"
    r"(?:.*/releases/download/[A-Za-z0-9_.-]+/"  # GitHub release tag
    r"|.*\b[0-9a-f]{40}\b"  # git SHA content addressing
    r"|.*\b[0-9a-f]{64}\b"  # sha256 content addressing
    r")"
)


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #


@dataclass
class ValidationError:
    code: str
    message: str
    path: str = ""

    def __str__(self) -> str:
        suffix = f" at {self.path}" if self.path else ""
        return f"[{self.code}] {self.message}{suffix}"


class CatalogIntegrityError(Exception):
    """Raised when a catalog document fails invariant validation."""

    def __init__(self, errors: list[ValidationError]):
        self.errors = errors
        super().__init__("; ".join(str(e) for e in errors) if errors else "catalog integrity error")


# --------------------------------------------------------------------------- #
# Artifact indexing (local, structural twin of catalog_model.index_artifacts)
# --------------------------------------------------------------------------- #


def _index_artifacts(manifest: dict[str, Any]):
    """Import-time-decoupled wrapper around ``catalog_model.index_artifacts``."""
    from catalog_model import index_artifacts

    return index_artifacts(manifest)


def _is_immutable_url(url: str) -> bool:
    return bool(_IMMUTABLE_URL_RE.match(url))


# --------------------------------------------------------------------------- #
# Focused single-responsibility checkers
# --------------------------------------------------------------------------- #


def _check_uniqueness_and_plugins(manifest: dict[str, Any], ref) -> list[ValidationError]:
    """Artifact ID uniqueness across all kinds, plus plugin filename/target checks."""
    errors: list[ValidationError] = []
    seen: dict[str, str] = {}  # id -> kind where first seen
    for kind_list in ("models", "runtimes", "bundles", "plugins"):
        for art in manifest.get("artifacts", {}).get(kind_list, []):
            aid = art.get("artifact_id")
            if aid is None:
                continue
            if aid in seen:
                errors.append(
                    ValidationError(
                        "duplicate_artifact_id",
                        f"artifact_id {aid!r} appears in both {seen[aid]!r} and {kind_list!r}",
                        f"artifacts.{kind_list}[]",
                    )
                )
            else:
                seen[aid] = kind_list

    for plugin in manifest.get("artifacts", {}).get("plugins", []):
        aid = plugin["artifact_id"]
        if plugin["filename"] != plugin["download_url"].rsplit("/", 1)[-1]:
            errors.append(ValidationError("plugin_filename_mismatch", f"plugin {aid!r} filename does not match its URL"))
        if not any(runtime.get("target_triple") == plugin["target_triple"] for runtime in ref.runtimes.values()):
            errors.append(ValidationError("plugin_target_mismatch", f"plugin {aid!r} has no runtime for its target"))
    return errors


def _check_artifact_metadata(manifest: dict[str, Any], ref) -> list[ValidationError]:
    """Immutable download URLs, per-file digests, deprecation replacements, and
    arch/os consistency — merged into ONE pass over models/runtimes/bundles."""
    errors: list[ValidationError] = []
    for kind_list in ("models", "runtimes", "bundles"):
        for art in manifest.get("artifacts", {}).get(kind_list, []):
            aid = art.get("artifact_id", "<unknown>")

            # Immutable download URLs and per-file digests.
            url = art.get("download_url", "")
            if url and not _is_immutable_url(url):
                errors.append(
                    ValidationError(
                        "mutable_download_url",
                        f"artifact {aid!r} download_url is not immutable "
                        "(must contain a release tag or content-addressed segment)",
                        f"artifacts.{kind_list}[{aid}].download_url",
                    )
                )
            digests = art.get("extracted_file_digests", {}) or {}
            for fname, entry in digests.items():
                if not isinstance(entry, dict):
                    continue
                if entry.get("sha256") is None or entry.get("size") is None:
                    errors.append(
                        ValidationError(
                            "missing_file_digest",
                            f"artifact {aid!r} extracted file {fname!r} missing size or sha256",
                            f"artifacts.{kind_list}[{aid}].extracted_file_digests.{fname}",
                        )
                    )

            # Deprecation replacement must point at an existing artifact in this release.
            dep = art.get("deprecation") or {}
            if dep.get("deprecated"):
                repl = dep.get("replacement_artifact_id")
                if repl is not None and repl not in ref.by_id:
                    errors.append(
                        ValidationError(
                            "dangling_replacement",
                            f"artifact {art.get('artifact_id')!r} deprecation.replacement_artifact_id "
                            f"{repl!r} is not a known artifact in this release",
                            f"artifacts.{kind_list}[{art.get('artifact_id')}].deprecation.replacement_artifact_id",
                        )
                    )

            # arch/os must be consistent with target_triple when both are present.
            t = art.get("target_triple")
            if t is not None:
                expected_arch, expected_os = TARGET_ARCH_OS.get(t, (None, None))
                if expected_arch is not None and art.get("arch") is not None and art.get("arch") != expected_arch:
                    errors.append(
                        ValidationError(
                            "target_arch_mismatch",
                            f"artifact {art.get('artifact_id')!r} arch {art.get('arch')!r} != target {t!r} arch {expected_arch!r}",
                            f"artifacts.{kind_list}[{art.get('artifact_id')}].arch",
                        )
                    )
                if expected_os is not None and art.get("os") is not None and art.get("os") != expected_os:
                    errors.append(
                        ValidationError(
                            "target_os_mismatch",
                            f"artifact {art.get('artifact_id')!r} os {art.get('os')!r} != target {t!r} os {expected_os!r}",
                            f"artifacts.{kind_list}[{art.get('artifact_id')}].os",
                        )
                    )
    return errors


def _check_artifact_references(manifest: dict[str, Any], ref) -> list[ValidationError]:
    """Model/runtime/bundle referential integrity and bundle target/provider consistency."""
    errors: list[ValidationError] = []

    # Model -> compatible_runtime_ids must reference existing runtimes.
    for aid, model in ref.models.items():
        for rid in model.get("model", {}).get("compatible_runtime_ids", []):
            if rid not in ref.runtimes:
                errors.append(
                    ValidationError(
                        "dangling_runtime_ref",
                        f"model {aid!r} compatible_runtime_ids references unknown runtime {rid!r}",
                        f"artifacts.models[{aid}].model.compatible_runtime_ids",
                    )
                )

    # Runtime -> supported_model_artifact_ids must reference existing models.
    for aid, runtime in ref.runtimes.items():
        for mid in runtime.get("runtime", {}).get("supported_model_artifact_ids", []):
            if mid not in ref.models:
                errors.append(
                    ValidationError(
                        "dangling_model_ref",
                        f"runtime {aid!r} supported_model_artifact_ids references unknown model {mid!r}",
                        f"artifacts.runtimes[{aid}].runtime.supported_model_artifact_ids",
                    )
                )

    # Bundle referential integrity and target/provider consistency.
    for aid, bundle in ref.bundles.items():
        mid = bundle.get("model_artifact_id")
        rid = bundle.get("runtime_artifact_id")
        if mid not in ref.models:
            errors.append(
                ValidationError(
                    "dangling_model_ref",
                    f"bundle {aid!r} model_artifact_id {mid!r} is not a known model",
                    f"artifacts.bundles[{aid}].model_artifact_id",
                )
            )
        if rid not in ref.runtimes:
            errors.append(
                ValidationError(
                    "dangling_runtime_ref",
                    f"bundle {aid!r} runtime_artifact_id {rid!r} is not a known runtime",
                    f"artifacts.bundles[{aid}].runtime_artifact_id",
                )
            )
        runtime = ref.runtimes.get(rid)
        if runtime is not None:
            rt_target = runtime.get("target_triple")
            b_target = bundle.get("target_triple")
            if b_target != rt_target:
                errors.append(
                    ValidationError(
                        "target_mismatch",
                        f"bundle {aid!r} target {b_target!r} != runtime {rid!r} target {rt_target!r}",
                        f"artifacts.bundles[{aid}].target_triple",
                    )
                )
            providers = set(runtime.get("runtime", {}).get("execution_providers", []))
            ep = bundle.get("execution_provider")
            if ep not in providers:
                errors.append(
                    ValidationError(
                        "provider_mismatch",
                        f"bundle {aid!r} execution_provider {ep!r} not in runtime {rid!r} providers {sorted(providers)!r}",
                        f"artifacts.bundles[{aid}].execution_provider",
                    )
                )
    return errors


def _check_compatibility_edges(manifest: dict[str, Any], ref) -> list[ValidationError]:
    """Compatibility edges: referential integrity + target/provider consistency."""
    errors: list[ValidationError] = []
    for i, edge in enumerate(manifest.get("compatibility", [])):
        mid = edge.get("model_artifact_id")
        rid = edge.get("runtime_artifact_id")
        if mid not in ref.models:
            errors.append(
                ValidationError(
                    "dangling_model_ref",
                    f"compatibility[{i}] model_artifact_id {mid!r} is not a known model",
                    f"compatibility[{i}].model_artifact_id",
                )
            )
        if rid not in ref.runtimes:
            errors.append(
                ValidationError(
                    "dangling_runtime_ref",
                    f"compatibility[{i}] runtime_artifact_id {rid!r} is not a known runtime",
                    f"compatibility[{i}].runtime_artifact_id",
                )
            )
        runtime = ref.runtimes.get(rid)
        model = ref.models.get(mid)
        if runtime is not None and model is not None:
            e_target = edge.get("target_triple")
            rt_target = runtime.get("target_triple")
            if e_target != rt_target:
                errors.append(
                    ValidationError(
                        "target_mismatch",
                        f"compatibility[{i}] target {e_target!r} != runtime {rid!r} target {rt_target!r}",
                        f"compatibility[{i}].target_triple",
                    )
                )
            m_target = model.get("target_triple")
            if m_target is not None and e_target is not None and m_target != e_target:
                errors.append(
                    ValidationError(
                        "target_mismatch",
                        f"compatibility[{i}] target {e_target!r} != model {mid!r} target {m_target!r}",
                        f"compatibility[{i}].target_triple",
                    )
                )
            providers = set(runtime.get("runtime", {}).get("execution_providers", []))
            ep = edge.get("execution_provider")
            if ep not in providers:
                errors.append(
                    ValidationError(
                        "provider_mismatch",
                        f"compatibility[{i}] execution_provider {ep!r} not in runtime {rid!r} providers {sorted(providers)!r}",
                        f"compatibility[{i}].execution_provider",
                    )
                )
    return errors


def _check_reciprocity(manifest: dict[str, Any], ref) -> list[ValidationError]:
    """Model/runtime declarations and compatibility edges must be reciprocal.

    Precomputes the per-model runtime sets and per-runtime model sets once in
    O(M+R) instead of re-scanning runtimes per model.
    """
    errors: list[ValidationError] = []
    if manifest.get("generation", 0) < 3:
        return errors

    edge_pairs = {
        (edge.get("model_artifact_id"), edge.get("runtime_artifact_id"))
        for edge in manifest.get("compatibility", [])
        if edge.get("status") == "supported"
    }
    # Precompute declaration sets once: model_id -> declared runtime ids,
    # runtime_id -> declared model ids, and the reverse support index.
    model_runtimes: dict[str, set[str]] = {
        mid: set(model.get("model", {}).get("compatible_runtime_ids", []))
        for mid, model in ref.models.items()
    }
    runtime_models: dict[str, set[str]] = {
        rid: set(runtime.get("runtime", {}).get("supported_model_artifact_ids", []))
        for rid, runtime in ref.runtimes.items()
    }
    supporting_runtimes: dict[str, set[str]] = {mid: set() for mid in ref.models}
    for rid, models in runtime_models.items():
        for mid in models:
            if mid in supporting_runtimes:
                supporting_runtimes[mid].add(rid)

    for mid in ref.models:
        declared = model_runtimes[mid]
        supporting = supporting_runtimes[mid]
        if supporting and not declared:
            errors.append(ValidationError(
                "empty_runtime_compatibility",
                f"model {mid!r} has supporting runtimes but compatible_runtime_ids is empty",
                f"artifacts.models[{mid}].model.compatible_runtime_ids",
            ))
        for rid in declared & set(ref.runtimes):
            if mid not in runtime_models[rid]:
                errors.append(ValidationError(
                    "asymmetric_runtime_support",
                    f"model {mid!r} declares runtime {rid!r}, but the runtime does not declare the model",
                    f"artifacts.models[{mid}].model.compatible_runtime_ids",
                ))
            if (mid, rid) not in edge_pairs:
                errors.append(ValidationError(
                    "missing_compatibility_edge",
                    f"model {mid!r} and runtime {rid!r} are reciprocal but have no supported compatibility edge",
                    "compatibility",
                ))
        for rid in supporting:
            if rid not in declared:
                errors.append(ValidationError(
                    "asymmetric_model_support",
                    f"runtime {rid!r} declares model {mid!r}, but the model does not declare the runtime",
                    f"artifacts.runtimes[{rid}].runtime.supported_model_artifact_ids",
                ))
    for mid, rid in edge_pairs:
        if mid not in model_runtimes or rid not in runtime_models:
            continue
        if rid not in model_runtimes[mid] or mid not in runtime_models[rid]:
            errors.append(ValidationError(
                "asymmetric_compatibility_edge",
                f"supported edge {mid!r} -> {rid!r} is not represented by both artifact declarations",
                "compatibility",
            ))
    return errors


# --------------------------------------------------------------------------- #
# Public entry points
# --------------------------------------------------------------------------- #


def validate_release_invariants(manifest: dict[str, Any]) -> list[ValidationError]:
    """Return a list of cross-field invariant violations for a release manifest.

    An empty list means the manifest satisfies every invariant this module
    enforces. JSON Schema structure must already have been checked separately.
    """
    ref = _index_artifacts(manifest)
    errors: list[ValidationError] = []
    errors.extend(_check_uniqueness_and_plugins(manifest, ref))
    errors.extend(_check_artifact_metadata(manifest, ref))
    errors.extend(_check_artifact_references(manifest, ref))
    errors.extend(_check_compatibility_edges(manifest, ref))
    errors.extend(_check_reciprocity(manifest, ref))
    return errors


def validate_channel_invariants(pointer: dict[str, Any]) -> list[ValidationError]:
    """Return invariant violations for a stable/candidate channel pointer."""
    errors: list[ValidationError] = []
    url = pointer.get("release_manifest_url", "")
    if url and not _is_immutable_url(url):
        errors.append(
            ValidationError(
                "mutable_manifest_url",
                "release_manifest_url is not immutable "
                "(must contain a release tag or content-addressed segment)",
                "release_manifest_url",
            )
        )
    sha = pointer.get("release_manifest_sha256", "")
    if sha and not SHA256_RE.match(sha):
        errors.append(
            ValidationError(
                "bad_manifest_digest",
                "release_manifest_sha256 is not a 64-char lowercase hex digest",
                "release_manifest_sha256",
            )
        )
    return errors


def assert_generations_monotonic(manifests: Iterable[dict[str, Any]]) -> None:
    """Assert a sequence of release manifests has non-decreasing generation and
    strictly increasing release_id when sorted by release_id.

    Used by the generator (issue #18 PR 2) and by multi-manifest tests.
    """
    items = sorted(manifests, key=lambda m: m.get("release_id", ""))
    prev_gen: int | None = None
    prev_id: str | None = None
    for m in items:
        rid = m.get("release_id", "")
        gen = m.get("generation")
        if prev_id is not None and rid == prev_id:
            raise CatalogIntegrityError(
                [ValidationError("duplicate_release_id", f"release_id {rid!r} appears twice")]
            )
        if prev_gen is not None and gen is not None and gen < prev_gen:
            raise CatalogIntegrityError(
                [
                    ValidationError(
                        "non_monotonic_generation",
                        f"generation {gen} < previous {prev_gen} at release_id {rid!r}",
                    )
                ]
            )
        prev_gen = gen
        prev_id = rid
