#!/usr/bin/env python3
"""Shared dependency release parsing, comparison, and candidate rendering helpers."""

from __future__ import annotations

import re
from typing import Any, Callable

_STABLE_SEMVER_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)$")
_PRERELEASE_RE = re.compile(r"(?:^|-)(?:rc|alpha|beta|preview|dev|pre)(?:[\d.-]|$)", re.IGNORECASE)


def parse_stable_semver(tag: str | None) -> tuple[int, int, int] | None:
    """Parse a stable ``X.Y.Z`` or ``vX.Y.Z`` version into a comparable tuple."""
    if not tag:
        return None
    match = _STABLE_SEMVER_RE.fullmatch(tag)
    if match is None:
        return None
    return (int(match.group(1)), int(match.group(2)), int(match.group(3)))


def is_prerelease_tag(tag: str) -> bool:
    """Return whether a tag carries a hyphen-delimited prerelease marker."""
    return _PRERELEASE_RE.search(tag) is not None


def compare_semver_ordered_lock(
    latest_version: str,
    lock_version: str | None,
    *,
    parse_version: Callable[[str | None], tuple[int, int, int] | None] = parse_stable_semver,
    equal_version_changed: bool | Callable[[], bool] = False,
    include_equal_change_on_fallback: bool = False,
) -> bool:
    """Compare semver-ordered upstream and locked versions.

    Newer upstream versions are updates, older upstream versions are not. When
    both versions parse equal, ``equal_version_changed`` decides whether the
    accompanying upstream payload changed (commit SHA, digest, URL, or size).
    Unparseable versions fall back to exact identity comparison.
    """
    latest_tuple = parse_version(latest_version)
    lock_tuple = parse_version(lock_version)
    if latest_tuple is not None and lock_tuple is not None:
        if latest_tuple != lock_tuple:
            return latest_tuple > lock_tuple
        return equal_version_changed() if callable(equal_version_changed) else equal_version_changed
    if include_equal_change_on_fallback:
        changed = equal_version_changed() if callable(equal_version_changed) else equal_version_changed
        return latest_version != lock_version or changed
    return latest_version != lock_version


def generate_candidate_summary(changes: dict[str, Any]) -> str:
    """Generate a Markdown summary for the candidate PR body."""
    lines = ["## Dependency update candidate", ""]
    if changes["type"] == "ort":
        pkg = changes.get("nuget_package", {})
        signers = pkg.get("signers", {})
        intel = changes.get("intel_macos", {})
        prev_intel = intel.get("previous") or {}
        lines.extend([
            "**Type:** ONNX Runtime NuGet update",
            f"**Old:** `{changes['old_tag']}` (`{changes['old_commit'][:12]}`)",
            f"**New:** `{changes['new_tag']}` (`{changes['new_commit'][:12]}`)",
        ])
        if pkg:
            lines.extend([
                f"**NuGet package:** `{pkg['id']} {pkg['version']}` (`{pkg['size']}` bytes, sha256 `{pkg['sha256']}`)",
                f"**NuGet URL:** {pkg['url']}",
                f"**Verified signers:** author `{signers.get('author', {}).get('sha256_fingerprint', 'n/a')[:16]}...`, "
                f"repository `{signers.get('repository', {}).get('sha256_fingerprint', 'n/a')[:16]}...`",
            ])
        if changes.get("ort_api_version") is not None:
            lines.append(f"**ORT C API version:** `{changes['ort_api_version']}`")

        lines.extend(["", "### Intel macOS (`x86_64-apple-darwin`) status", ""])
        if intel.get("has_nuget_osx_x64"):
            lines.append("- `Microsoft.ML.OnnxRuntime` ships `osx-x64` in this release.")
        else:
            prev_desc = (
                f"`{prev_intel.get('tag') or 'unknown'}` (`{prev_intel['artifact_id']}`, "
                f"sha256 `{prev_intel['archive_digest'][:12]}...`)"
                if prev_intel else "the previous verified `stable-v2` Intel macOS archive"
            )
            lines.extend([
                "- **Degraded (carried forward if upstream source is unavailable):** `Microsoft.ML.OnnxRuntime` on nuget.org does not ship an `osx-x64` binary.",
                f"- If `github.com/microsoft/onnxruntime` cannot be cloned, `ort-build.yml` keeps {prev_desc} and runs Rosetta smoke against it rather than failing this candidate.",
            ])

        if not changes.get("source_lock_submodules_refreshed", True):
            lines.extend([
                "",
                "### Source lock note",
                "",
                "- Derived `(tag, commit_sha)` from nuget.org without calling the GitHub API; `ort/source-lock.json` `submodules` and `deps.entries` were preserved as-is.",
            ])

        lines.extend([
            "",
            "### Required coupled changes",
            "",
            "- [ ] Verify the signed NuGet repackage and native smoke tests (`official-runtime-smoke.yml`)",
            "- [ ] Pass Linux runtime differential & performance gates (`quality-gates.yml`)",
            "- [ ] Check Intel macOS runtime build or verified carry-forward (`ort-build.yml`)",
            "- [ ] Publish and promote the v2 catalog (`catalog-release-v2.yml`) after review",
            "",
            "### Review checklist",
            "",
            "- [ ] Runtime comparison passes",
            "- [ ] NuGet signature verification and member digests match",
            "- [ ] Intel macOS status (rebuilt or carried forward) is acceptable for this release",
            "- [ ] No stable pointer changed",
        ])
    elif changes["type"] == "plugin":
        lines.extend([
            "**Type:** ONNX Runtime WebGPU plugin update (PyPI)",
            f"**Package:** `{changes['package_name']}`",
            f"**Old:** `{changes['old_version']}`",
            f"**New:** `{changes['new_version']}`",
            f"**Locked ORT compatibility:** `v{changes['ort_version']}` (C API `{changes['ort_c_api_level']}`, plugin requires `>= {changes['min_ort_version']}`)",
            "",
            "### Verified wheels",
            "",
        ])
        for target, info in sorted(changes.get("targets", {}).items()):
            lines.append(
                f"- `{target}`: `{info['filename']}` (`{info['size']}` bytes, sha256 `{info['sha256']}`)"
            )
        lines.extend([
            "",
            "### Required coupled changes",
            "",
            "- [ ] Run WebGPU plugin smoke and quality gates (`official-runtime-smoke.yml`, `quality-gates.yml`)",
            "- [ ] Validate updated `ort/plugin-lock.json` (`catalog-validate.yml`)",
            "- [ ] Publish and promote the v2 catalog (`catalog-release-v2.yml`) only after smoke passes",
        ])
    elif changes["type"] == "model":
        lines.extend([
            "**Type:** Model-weight revision update",
            f"**Model:** `{changes['model']}`",
            f"**Old commit:** `{changes['old_commit'][:12]}`" if changes.get("old_commit") else "**Old commit:** n/a",
            f"**New commit:** `{changes['new_commit'][:12]}`",
            "",
            "### Required coupled changes",
            "",
            "- [ ] Re-convert affected ONNX models (convert.yml)",
            "- [ ] Verify export fidelity and runtime compatibility",
            "- [ ] Compare candidate and stable runtime outputs",
        ])
    return "\n".join(lines) + "\n"

