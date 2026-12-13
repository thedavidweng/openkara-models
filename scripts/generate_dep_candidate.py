#!/usr/bin/env python3
"""Generate a dependency update candidate: update locks + summary.

Given a detection result (from detect_ort_release.py or
detect_model_weight_revision.py), this script:
  1. For ORT updates, verifies the release tag/commit against nuget.org's
     nuspec (no GitHub API calls), downloads the Microsoft.ML.OnnxRuntime
     NuGet package, verifies its Microsoft author + nuget.org repository
     signatures via ``dotnet nuget verify --all``, refreshes
     ``ort/nuget-lock.json`` (package metadata, signers, targets, and every
     used member's size + SHA-256) and updates ``ort/source-lock.json``.
  2. For model updates, updates ``models/source-lock.json``.
  3. Validates the updated locks.
  4. Prints a JSON + Markdown summary for the candidate PR body, explicitly
     flagging Intel macOS carry-forward when NuGet ships no ``osx-x64`` binary.

Usage::

    python scripts/generate_dep_candidate.py \\
        --ort-tag v1.32.0 --ort-commit fab30a46491a40f5e4c968b80e8a59acbbb91b53 \\
        --output candidate-summary.json

    python scripts/generate_dep_candidate.py \\
        --model htdemucs --model-commit def456 \\
        --output candidate-summary.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = ROOT / "ort" / "source-lock.json"
NUGET_LOCK_PATH = ROOT / "ort" / "nuget-lock.json"
PLUGIN_LOCK_PATH = ROOT / "ort" / "plugin-lock.json"
MODEL_LOCK_PATH = ROOT / "models" / "source-lock.json"
PACKAGE_ID = "Microsoft.ML.OnnxRuntime"
APPLE_TEAM_ID = "UBF8T346G9"
_TAG_RE = re.compile(r"^v(\d+)\.(\d+)\.(\d+)$")

sys.path.insert(0, str(ROOT / "scripts"))


def update_model_lock(model: str, commit_sha: str) -> dict[str, Any]:
    """Update the model source lock with a new weights revision commit SHA."""
    lock = json.loads(MODEL_LOCK_PATH.read_text(encoding="utf-8"))
    entry = lock.get("models", {}).get(model)
    if entry is None:
        raise SystemExit(f"ERROR: model {model!r} not in {MODEL_LOCK_PATH}")
    old_commit = entry["weights"]["commit_sha"]
    entry["weights"]["commit_sha"] = commit_sha
    MODEL_LOCK_PATH.write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {
        "type": "model",
        "model": model,
        "old_commit": old_commit,
        "new_commit": commit_sha,
        "lock_path": str(MODEL_LOCK_PATH),
    }


def _retarget_version(targets: dict[str, Any], old_version: str, new_version: str) -> dict[str, Any]:
    """Rewrite versioned root/filename/symlink strings in NuGet target specs."""
    old_major = old_version.split(".")[0]
    new_major = new_version.split(".")[0]

    def rewrite(text: str) -> str:
        updated = text.replace(f"-{old_version}", f"-{new_version}").replace(f".{old_version}", f".{new_version}")
        if old_major != new_major:
            updated = updated.replace(f".{old_major}.", f".{new_major}.")
        return updated

    updated_targets: dict[str, Any] = {}
    for target, config in targets.items():
        updated_targets[target] = {
            **config,
            "root": rewrite(config["root"]),
            "files": {rewrite(dest): source for dest, source in config["files"].items()},
            "symlinks": {rewrite(dest): rewrite(link) for dest, link in config.get("symlinks", {}).items()},
        }
    return updated_targets


def _current_intel_summary(root: Path = ROOT) -> dict[str, Any] | None:
    """Read the active Intel macOS runtime from stable-v2, if present."""
    pointer_path = root / "catalog" / "channels" / "stable-v2.json"
    if not pointer_path.is_file():
        return None
    pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
    release_path = root / "catalog" / "releases" / f"{pointer['release_id']}.json"
    if not release_path.is_file():
        return None
    release = json.loads(release_path.read_text(encoding="utf-8"))
    for runtime in release.get("artifacts", {}).get("runtimes", []):
        if runtime.get("target_triple") == "x86_64-apple-darwin" and not runtime.get("deprecation", {}).get("deprecated"):
            return {
                "release_id": pointer["release_id"],
                "artifact_id": runtime["artifact_id"],
                "filename": runtime["filename"],
                "download_url": runtime["download_url"],
                "archive_digest": runtime["archive_digest"],
                "tag": runtime.get("upstream", {}).get("tag", ""),
            }
    return None


def _validate_ort_inputs(tag: str, commit_sha: str) -> str:
    """Validate an ORT tag/commit pair against the NuGet nuspec."""
    import nuget_package

    tag_match = _TAG_RE.fullmatch(tag)
    if tag_match is None:
        raise ValueError(f"ORT tag must be stable vX.Y.Z, got {tag!r}")
    if not re.fullmatch(r"[0-9a-f]{40}", commit_sha):
        raise ValueError("ORT commit must be a full lowercase SHA")

    version = tag[1:]
    if nuget_package.nuspec_commit(PACKAGE_ID, version) != commit_sha:
        raise ValueError("ORT tag does not resolve to the requested commit")
    return version


def _inspect_nupkg_members(
    nupkg: Path,
    targets: dict[str, Any],
    common: dict[str, Any],
    old_members: dict[str, Any],
    version: str,
    old_version: str,
) -> dict[str, Any]:
    """Inspect a NuGet archive, reading each required zip member at most once."""
    import ort_api_version

    include_prefix = common["include"].rstrip("/") + "/"
    with zipfile.ZipFile(nupkg) as package:
        names = set(package.namelist())
        member_bytes: dict[str, bytes] = {}

        def read_member(name: str) -> bytes:
            if name not in member_bytes:
                member_bytes[name] = package.read(name)
            return member_bytes[name]

        def read_header(name: str) -> bytes:
            return read_member(f"{include_prefix}{name}")

        header_names = sorted(
            name for name in names
            if name.startswith(include_prefix) and not name.endswith("/")
        )
        if f"{include_prefix}onnxruntime_c_api.h" not in header_names:
            raise ValueError(f"{PACKAGE_ID} {version} is missing {include_prefix}onnxruntime_c_api.h")

        required_headers = ort_api_version.required_headers(read_header("onnxruntime_c_api.h"), read_header)
        for req_header in required_headers:
            if f"{include_prefix}{req_header}" not in header_names:
                raise ValueError(f"missing required C API header: {include_prefix}{req_header}")
        api_version = ort_api_version.parse_header(read_header("onnxruntime_c_api.h").decode("utf-8"))

        member_names: list[str] = [common["LICENSE"], common["ThirdPartyNotices.txt"], *header_names]
        for config in targets.values():
            for source in config["files"].values():
                if source not in member_names:
                    member_names.append(source)

        members: dict[str, Any] = {}
        for name in sorted(set(member_names)):
            if name not in names:
                raise ValueError(f"{PACKAGE_ID} {version} missing required member: {name}")
            data = read_member(name)
            digest = hashlib.sha256(data).hexdigest()
            entry: dict[str, Any] = {"size": len(data), "sha256": digest}
            if name == "runtimes/osx-arm64/native/libonnxruntime.dylib":
                if f"Developer ID Application: Microsoft Corporation ({APPLE_TEAM_ID})".encode() not in data:
                    raise ValueError(f"{name}: missing Microsoft Developer ID signature ({APPLE_TEAM_ID})")
                entry["apple_team_id"] = APPLE_TEAM_ID
                old_note = old_members.get(name, {}).get("note")
                if old_note:
                    entry["note"] = old_note
            if version == old_version:
                prev = old_members.get(name, {})
                if prev.get("size") == entry["size"] and prev.get("sha256") == entry["sha256"]:
                    for extra in ("pre_outage_member", "note"):
                        if extra in prev:
                            entry[extra] = prev[extra]
            members[name] = entry

    return {
        "api_version": api_version,
        "has_osx_x64": "runtimes/osx-x64/native/libonnxruntime.dylib" in names,
        "members": members,
    }


def _build_updated_ort_locks(
    tag: str,
    commit_sha: str,
    version: str,
    source_lock: dict[str, Any],
    nuget_lock: dict[str, Any],
    pkg_url: str,
    pkg_size: int,
    pkg_sha256: str,
    signers: dict[str, Any],
    common: dict[str, Any],
    targets: dict[str, Any],
    members: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build and validate the updated NuGet and source locks without writing them."""
    import nuget_package
    import repackage_nuget_runtime
    from validate_source_lock import validate_lock

    updated_nuget_lock = {
        "schema_version": nuget_lock["schema_version"],
        "upstream": {
            "project": nuget_lock["upstream"]["project"],
            "tag": tag,
            "commit_sha": commit_sha,
        },
        "package": {
            "id": PACKAGE_ID,
            "version": version,
            "url": pkg_url,
            "gallery_url": nuget_package.gallery_url(PACKAGE_ID, version),
            "size": pkg_size,
            "sha256": pkg_sha256,
            "signers": signers,
        },
        "common": common,
        "targets": targets,
        "members": members,
    }
    nuget_errors = repackage_nuget_runtime.validate_lock(updated_nuget_lock)
    if nuget_errors:
        raise ValueError("; ".join(nuget_errors))

    source_lock["upstream"]["tag"] = tag
    source_lock["upstream"]["commit_sha"] = commit_sha
    source_lock["upstream"]["release_url"] = nuget_package.gallery_url(PACKAGE_ID, version)
    source_errors = validate_lock(source_lock)
    if source_errors:
        raise ValueError("; ".join(source_errors))
    return updated_nuget_lock, source_lock


def update_ort_lock(
    tag: str,
    commit_sha: str,
    cache_dir: Path | None = None,
    reuse_cache: bool = False,
) -> dict[str, Any]:
    """Verify the NuGet release, refresh ort/nuget-lock.json and ort/source-lock.json."""
    import nuget_package

    version = _validate_ort_inputs(tag, commit_sha)
    source_lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    nuget_lock = json.loads(NUGET_LOCK_PATH.read_text(encoding="utf-8"))
    old_tag = source_lock["upstream"]["tag"]
    old_commit = source_lock["upstream"]["commit_sha"]
    old_version = nuget_lock["package"]["version"]

    pkg_url = nuget_package.package_url(PACKAGE_ID, version)
    dest = (cache_dir or (ROOT / "ort" / "nuget-cache")) / f"{PACKAGE_ID}.{version}.nupkg"
    nupkg = nuget_package.download_unpinned(pkg_url, dest, reuse_existing=reuse_cache)
    pkg_size, pkg_sha256 = nuget_package.sha256_file(nupkg)
    verify_output = nuget_package.verify_signatures(nupkg, PACKAGE_ID, version)
    signers = nuget_package.parse_signers(verify_output)

    targets = _retarget_version(nuget_lock["targets"], old_version, version)
    common = dict(nuget_lock["common"])
    inspected = _inspect_nupkg_members(
        nupkg, targets, common, nuget_lock.get("members", {}), version, old_version
    )
    updated_nuget_lock, source_lock = _build_updated_ort_locks(
        tag, commit_sha, version, source_lock, nuget_lock, pkg_url, pkg_size,
        pkg_sha256, signers, common, targets, inspected["members"]
    )

    NUGET_LOCK_PATH.write_text(json.dumps(updated_nuget_lock, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    LOCK_PATH.write_text(json.dumps(source_lock, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    previous_intel = _current_intel_summary()
    return {
        "type": "ort",
        "old_tag": old_tag,
        "new_tag": tag,
        "old_commit": old_commit,
        "new_commit": commit_sha,
        "lock_path": str(LOCK_PATH),
        "nuget_lock_path": str(NUGET_LOCK_PATH),
        "ort_api_version": inspected["api_version"],
        "nuget_package": updated_nuget_lock["package"],
        "source_lock_submodules_refreshed": False,
        "intel_macos": {
            "status": "nuget" if inspected["has_osx_x64"] else "carried-forward-on-upstream-unavailable",
            "has_nuget_osx_x64": inspected["has_osx_x64"],
            "previous": previous_intel,
        },
    }



def _locked_ort_c_api_level(nuget_lock: dict[str, Any], cache_dir: Path | None) -> int:
    import ort_api_version
    import repackage_nuget_runtime

    nupkg = repackage_nuget_runtime.fetch_verified_package(
        nuget_lock, cache_dir or (ROOT / "ort" / "nuget-cache")
    )
    include_prefix = nuget_lock["common"]["include"].rstrip("/") + "/"
    with zipfile.ZipFile(nupkg) as package:
        header = package.read(f"{include_prefix}onnxruntime_c_api.h").decode("utf-8")
    return ort_api_version.parse_header(header)


def _resolve_plugin_wheels(
    version: str,
    plugin_lock: dict[str, Any],
    locked_ort_version: str,
    resolved_api_level: int,
    cache_dir: Path | None,
    reuse_cache: bool,
) -> tuple[dict[str, Any], str, str]:
    """Download and compatibility-check every target wheel for a plugin release."""
    import plugin_package

    pypi_data = plugin_package.fetch_pypi_json(version)
    release_files = pypi_data.get("urls") or pypi_data.get("releases", {}).get(version, [])
    if not isinstance(release_files, list) or not release_files:
        raise ValueError(f"PyPI release {plugin_package.PACKAGE_NAME} {version} has no files")

    by_name = {
        f.get("filename"): f
        for f in release_files
        if isinstance(f, dict)
        and not f.get("yanked", False)
        and f.get("packagetype") in (None, "bdist_wheel")
    }

    wheel_cache = cache_dir or (ROOT / "ort" / "plugin-cache")
    updated_targets: dict[str, Any] = {}
    requires_python = ""
    min_ort_version = ""

    for target, cfg in sorted(plugin_lock["targets"].items()):
        wheel_tag = cfg["wheel_tag"]
        expected_filename = f"{plugin_package.DIST_PREFIX}-{version}-{wheel_tag}.whl"
        file_info = by_name.get(expected_filename)
        if file_info is None:
            raise ValueError(
                f"PyPI release {plugin_package.PACKAGE_NAME} {version} missing non-yanked wheel {expected_filename}"
            )
        url = file_info.get("url", "")
        expected_size = file_info.get("size")
        expected_sha256 = (file_info.get("digests") or {}).get("sha256", "")
        if not url or type(expected_size) is not int or not expected_sha256:
            raise ValueError(f"PyPI metadata incomplete for {expected_filename}")

        dest = wheel_cache / expected_filename
        if reuse_cache and dest.is_file() and plugin_package.sha256_file(dest) == (expected_size, expected_sha256):
            wheel_path = dest
        else:
            wheel_path = plugin_package.download_verified_bytes(url, dest, expected_size, expected_sha256)

        compat = plugin_package.check_wheel_compatibility(
            wheel_path,
            target,
            version,
            locked_ort_version,
            resolved_api_level,
            expected_size=expected_size,
            expected_sha256=expected_sha256,
        )
        requires_python = compat["requires_python"] or requires_python
        min_ort_version = compat["min_ort_version"]
        updated_targets[target] = {
            "wheel_tag": wheel_tag,
            "filename": expected_filename,
            "url": url,
            "size": compat["size"],
            "sha256": compat["sha256"],
            "library_member": compat["library_member"],
            "members": compat["members"],
        }
    return updated_targets, requires_python, min_ort_version


def _build_updated_plugin_lock(
    version: str,
    plugin_lock: dict[str, Any],
    nuget_lock: dict[str, Any],
    locked_ort_version: str,
    resolved_api_level: int,
    updated_targets: dict[str, Any],
    requires_python: str,
    min_ort_version: str,
) -> dict[str, Any]:
    """Build and validate the updated plugin lock without writing it."""
    import plugin_package

    updated_lock = {
        "schema_version": plugin_lock["schema_version"],
        "package": {
            "name": plugin_package.PACKAGE_NAME,
            "provider": plugin_package.PROVIDER,
            "version": version,
            "pypi_url": plugin_package.pypi_version_url(version),
            "requires_python": requires_python,
            "min_ort_version": min_ort_version,
        },
        "compatibility": {
            "ort_version": locked_ort_version,
            "ort_c_api_level": resolved_api_level,
            "ep_name": plugin_package.EP_NAME,
            "registration_name": plugin_package.REGISTRATION_NAME,
        },
        "targets": updated_targets,
    }
    errors = plugin_package.validate_lock(updated_lock, nuget_lock)
    if errors:
        raise ValueError("; ".join(errors))
    return updated_lock


def update_plugin_lock(
    plugin: str,
    version: str,
    cache_dir: Path | None = None,
    reuse_cache: bool = False,
    ort_c_api_level: int | None = None,
) -> dict[str, Any]:
    """Verify a PyPI plugin release against locked ORT and refresh ort/plugin-lock.json."""
    import plugin_package

    if plugin != plugin_package.PROVIDER:
        raise ValueError(f"unsupported plugin: {plugin!r}")
    plugin_package.parse_semver(version)

    plugin_lock = json.loads(PLUGIN_LOCK_PATH.read_text(encoding="utf-8"))
    nuget_lock = json.loads(NUGET_LOCK_PATH.read_text(encoding="utf-8"))
    old_version = plugin_lock["package"]["version"]
    locked_ort_version = nuget_lock["package"]["version"]
    resolved_api_level = (
        ort_c_api_level
        if ort_c_api_level is not None
        else _locked_ort_c_api_level(nuget_lock, cache_dir)
    )
    updated_targets, requires_python, min_ort_version = _resolve_plugin_wheels(
        version, plugin_lock, locked_ort_version, resolved_api_level, cache_dir, reuse_cache
    )
    updated_lock = _build_updated_plugin_lock(
        version, plugin_lock, nuget_lock, locked_ort_version, resolved_api_level,
        updated_targets, requires_python, min_ort_version
    )

    PLUGIN_LOCK_PATH.write_text(json.dumps(updated_lock, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {
        "type": "plugin",
        "plugin": plugin,
        "package_name": plugin_package.PACKAGE_NAME,
        "old_version": old_version,
        "new_version": version,
        "lock_path": str(PLUGIN_LOCK_PATH),
        "ort_version": locked_ort_version,
        "ort_c_api_level": resolved_api_level,
        "min_ort_version": min_ort_version,
        "targets": {
            t: {
                "filename": v["filename"],
                "size": v["size"],
                "sha256": v["sha256"],
                "url": v["url"],
            }
            for t, v in updated_targets.items()
        },
    }


# Re-exported for callers and tests that import it from this module.
from dep_release_common import generate_candidate_summary  # noqa: E402,F401


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate a dependency update candidate.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--ort-tag", help="New ORT release tag.")
    group.add_argument("--model", help="Model name for weight revision update.")
    group.add_argument("--plugin", help="Plugin name for PyPI update (e.g. webgpu).")
    parser.add_argument("--ort-commit", help="New ORT commit SHA (required with --ort-tag).")
    parser.add_argument("--model-commit", help="New model commit SHA (required with --model).")
    parser.add_argument("--plugin-version", help="New plugin version (required with --plugin).")
    parser.add_argument("--cache", type=Path, default=None,
                        help="Download cache directory (defaults to ort/nuget-cache or ort/plugin-cache).")
    parser.add_argument("--reuse-cache", action="store_true",
                        help="Reuse an existing cached package instead of re-downloading (signatures/hashes are still verified).")
    parser.add_argument("--output", type=Path, default=Path("candidate-summary.json"),
                        help="Output JSON summary path.")
    parser.add_argument("--markdown", type=Path, default=None,
                        help="Optional Markdown summary path.")
    args = parser.parse_args()

    if args.ort_tag:
        if not args.ort_commit:
            parser.error("--ort-commit is required with --ort-tag")
        changes = update_ort_lock(args.ort_tag, args.ort_commit, cache_dir=args.cache, reuse_cache=args.reuse_cache)
    elif args.plugin:
        if not args.plugin_version:
            parser.error("--plugin-version is required with --plugin")
        changes = update_plugin_lock(args.plugin, args.plugin_version, cache_dir=args.cache, reuse_cache=args.reuse_cache)
    elif args.model:
        if not args.model_commit:
            parser.error("--model-commit is required with --model")
        changes = update_model_lock(args.model, args.model_commit)
    else:
        parser.error("provide --ort-tag, --plugin, or --model")

    args.output.write_text(json.dumps(changes, indent=2, sort_keys=True) + "\n")
    print(f"summary: {args.output}")

    if args.markdown:
        args.markdown.write_text(generate_candidate_summary(changes))
        print(f"markdown: {args.markdown}")

    print(generate_candidate_summary(changes))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
