#!/usr/bin/env python3
"""Build reproducible target-specific ONNX Runtime distributions from source lock.

Reads ``ort/source-lock.json``, clones ORT at the pinned commit, configures CMake
with target-specific flags, builds the shared library, and packages a normalized
archive with licenses, notices, and a build manifest.

Usage::

    python scripts/build_runtime.py --target x86_64-apple-darwin
    python scripts/build_runtime.py --target x86_64-apple-darwin --skip-clone

The build is reproducible: the same source lock + toolchain produces the same
archive (modulo timestamps, which are fixed to the ORT commit date).

This script is the entry point for both local and CI builds. The CI workflow
calls it on native runners for each target.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = ROOT / "ort" / "source-lock.json"
BUILD_DIR = ROOT / "ort" / "build"
SOURCE_DIR = ROOT / "ort" / "source"
PACKAGES_DIR = ROOT / "ort" / "packages"

sys.path.insert(0, str(ROOT / "scripts"))
import archive_utils  # noqa: E402
import nuget_package  # noqa: E402
import ort_api_version  # noqa: E402
from runtime_toolchain import (  # noqa: E402
    _assert_toolchain,
    _find_windows_patch,
    _version_ge,
)


class UpstreamUnavailableError(RuntimeError):
    """Raised when the upstream ORT git remote cannot be cloned or fetched."""


def _load_lock() -> dict[str, Any]:
    with LOCK_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _run(cmd: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None,
         check: bool = True) -> subprocess.CompletedProcess:
    print(f"  $ {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, check=check,
                          capture_output=False)


def _sha256_file(path: Path) -> tuple[int, str]:
    return path.stat().st_size, archive_utils.sha256_file(path)


def _clone_source(lock: dict[str, Any], target_dir: Path) -> None:
    upstream = lock["upstream"]
    repo = upstream["repo"]
    commit = upstream["commit_sha"]

    # The checkout must be byte-faithful to the pinned upstream tree: the
    # packaged C API headers are verified against the exact upstream blobs
    # (scripts/verify_runtime_package.py), and Git for Windows defaults to
    # core.autocrlf=true, which rewrites ORT's `*.h text` files to CRLF on
    # checkout. Force LF on every platform (a no-op on Linux/macOS) so the
    # packaged bytes match upstream everywhere.
    faithful = ["-c", "core.autocrlf=false", "-c", "core.eol=lf"]

    if target_dir.exists() and (target_dir / ".git").is_dir():
        print(f"  source dir exists, fetching {commit}...")
        try:
            _run(["git", *faithful, "fetch", "origin", commit], cwd=target_dir)
        except subprocess.CalledProcessError as exc:
            raise UpstreamUnavailableError(f"failed to fetch {repo}@{commit}: {exc}") from exc
        _run(["git", *faithful, "checkout", commit], cwd=target_dir)
    else:
        target_dir.parent.mkdir(parents=True, exist_ok=True)
        try:
            _run(["git", "clone", "--config", "core.autocrlf=false",
                  "--config", "core.eol=lf",
                  f"https://github.com/{repo}.git", str(target_dir)])
        except subprocess.CalledProcessError as exc:
            raise UpstreamUnavailableError(f"failed to clone https://github.com/{repo}.git: {exc}") from exc
        _run(["git", "checkout", commit], cwd=target_dir)

    # Initialize and update submodules.
    _run(["git", *faithful, "submodule", "update", "--init", "--recursive",
          "--depth", "1"],
         cwd=target_dir)

    # Verify submodule SHAs against the source lock.
    _verify_submodules(lock, target_dir)


def _verify_submodules(lock: dict[str, Any], source_dir: Path) -> None:
    """Verify that every submodule SHA in the lock matches the checkout."""
    expected = lock.get("submodules", {})
    if not expected:
        return
    actual = _get_submodule_state(source_dir)
    mismatches: list[str] = []
    for path, info in expected.items():
        expected_sha = info["expected_sha"]
        actual_sha = actual.get(path)
        if actual_sha is None:
            mismatches.append(f"{path}: submodule not found in checkout")
        elif actual_sha != expected_sha:
            mismatches.append(
                f"{path}: SHA mismatch (expected {expected_sha}, got {actual_sha})"
            )
    if mismatches:
        for m in mismatches:
            print(f"  SUBMODULE MISMATCH: {m}", file=sys.stderr)
        raise RuntimeError(
            f"submodule verification failed ({len(mismatches)} mismatch(es)); "
            "the source lock does not match the ORT checkout"
        )


def _get_submodule_state(source_dir: Path) -> dict[str, str]:
    """Record the exact SHA of each submodule."""
    result = subprocess.run(
        ["git", "submodule", "status", "--recursive"],
        cwd=str(source_dir),
        capture_output=True,
        text=True,
        check=True,
    )
    submodules: dict[str, str] = {}
    for line in result.stdout.strip().split("\n"):
        if not line.strip():
            continue
        parts = line.strip().split()
        sha = parts[0].lstrip("+-")
        path = parts[1]
        submodules[path] = sha
    return submodules


def _build_target(lock: dict[str, Any], target: str, source_dir: Path,
                  build_dir: Path) -> dict[str, Any]:
    target_config = lock["targets"][target]
    cmake_args = list(target_config["cmake_args"])
    if target_config.get("deployment_target") and "darwin" in target:
        cmake_args.append(f'-DCMAKE_OSX_DEPLOYMENT_TARGET={target_config["deployment_target"]}')
    # Assert the toolchain matches the source lock before building.
    _assert_toolchain(lock, target)

    # On Windows targets, pass -DPatch_EXECUTABLE to ensure CMake uses GNU patch >= 2.8.
    if "windows" in target:
        cmake_args.append(f"-DPatch_EXECUTABLE={_find_windows_patch().as_posix()}")

    # The source header, not the release tag, defines the API level.
    ort_api_version_value = ort_api_version.parse_ort_api_version(source_dir)

    # Set SOURCE_DATE_EPOCH for reproducible builds. This environment
    # variable is respected by many build tools (cmake, gcc, clang, etc.)
    # to normalize embedded timestamps.
    env = os.environ.copy()
    env["SOURCE_DATE_EPOCH"] = str(_ort_commit_timestamp(lock))

    # Configure.
    build_dir.mkdir(parents=True, exist_ok=True)
    configure_cmd = ["cmake", "-S", str(source_dir / "cmake"), "-B", str(build_dir),
                     *cmake_args]
    _run(configure_cmd, env=env)

    # Build.
    nproc = min(os.cpu_count() or 1, 2)
    build_cmd = ["cmake", "--build", str(build_dir), "--config", "Release",
                 "--parallel", str(nproc)]
    _run(build_cmd, env=env)

    # Collect build metadata. NOTE: build_host (hostname) is intentionally
    # omitted from the manifest — it varies per build host and breaks
    # reproducibility. The OS and arch are kept because they are determined
    # by the target triple and runner, not the specific machine.
    submodules = _get_submodule_state(source_dir)
    meta: dict[str, Any] = {
        "target": target,
        "commit_sha": lock["upstream"]["commit_sha"],
        "tag": lock["upstream"]["tag"],
        "submodule_state": submodules,
        "cmake_args": cmake_args,
        "build_os": f"{platform.system()} {platform.release()}",
        "build_arch": platform.machine(),
        "ort_api_version": ort_api_version_value,
    }
    return meta


def _collect_package_files(lock: dict[str, Any], target: str, source_dir: Path,
                           build_dir: Path, payload: Path) -> None:
    """Collect runtime, header, license, and notice files into the payload."""
    target_config = lock["targets"][target]
    artifact_name = target_config["artifact_name"]
    companion_libs = target_config.get("companion_libraries", [])

    lib_path = _find_library(build_dir, artifact_name)
    if lib_path is None:
        raise FileNotFoundError(f"built library {artifact_name} not found under {build_dir}")

    intel_macos = target == "x86_64-apple-darwin"
    version = lock["upstream"]["tag"].lstrip("v")
    header_dir = payload / "include" if intel_macos else payload
    header_dir.mkdir(exist_ok=True)

    header = source_dir / ort_api_version.HEADER_REL
    for name in ort_api_version.required_headers(header.read_bytes(), lambda name: header.with_name(name).read_bytes()):
        shutil.copy2(header.with_name(name), header_dir / name)

    # Match the official macOS archive layout for the Intel build.
    if intel_macos:
        lib_dir = payload / "lib"
        lib_dir.mkdir()
        versioned = f"libonnxruntime.{version}.dylib"
        shutil.copy2(lib_path, lib_dir / versioned)
        (lib_dir / "libonnxruntime.1.dylib").symlink_to(versioned)
        (lib_dir / "libonnxruntime.dylib").symlink_to("libonnxruntime.1.dylib")
    else:
        shutil.copy2(lib_path, payload / lib_path.name)

    # Copy companion libraries.
    for comp in companion_libs:
        comp_path = _find_library(build_dir, comp)
        if comp_path:
            shutil.copy2(comp_path, payload / comp_path.name)

    # Copy licenses and notices from source.
    license_file = source_dir / "LICENSE"
    if license_file.is_file():
        shutil.copy2(license_file, payload / ("LICENSE" if intel_macos else "LICENSE.onnxruntime"))
    # ORT uses ThirdPartyNotices.txt, not NOTICE
    notice_file = source_dir / "NOTICE"
    if not notice_file.is_file():
        notice_file = source_dir / "ThirdPartyNotices.txt"
    if notice_file.is_file():
        shutil.copy2(notice_file, payload / ("ThirdPartyNotices.txt" if intel_macos else "NOTICE.onnxruntime"))
    # Third-party licenses
    tp_licenses = source_dir / "cmake" / "external" / "LICENSES"
    if tp_licenses.is_dir():
        shutil.copytree(tp_licenses, payload / "third-party-licenses", dirs_exist_ok=True)


def _write_build_manifest(lock: dict[str, Any], target: str, payload: Path,
                          build_meta: dict[str, Any]) -> None:
    """Write the reproducible build manifest for every regular payload file."""
    manifest = {
        "schema_version": "openkara.ort-build-manifest/v1",
        "target": target,
        "upstream": lock["upstream"],
        "build": build_meta,
        "toolchain": lock["toolchain"],
        "c_api_level": {
            "ort_api_version": build_meta.get("ort_api_version"),
            "ort_api_version_note": (
                "Parsed at build time from ORT_API_VERSION in "
                "include/onnxruntime/core/session/onnxruntime_c_api.h of the "
                "pinned source."
            ),
        },
        "files": {},
    }

    # Compute digests for all staged files.
    for f in sorted(payload.rglob("*")):
        if f.is_file() and not f.is_symlink():
            rel = f.relative_to(payload).as_posix()
            manifest["files"][rel] = {
                "size": f.stat().st_size,
                "sha256": archive_utils.sha256_file(f),
            }

    with (payload / "build-manifest.json").open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True, ensure_ascii=False)
        fh.write("\n")


def _package_target(lock: dict[str, Any], target: str, source_dir: Path,
                    build_dir: Path, build_meta: dict[str, Any]) -> Path:
    target_config = lock["targets"][target]
    archive_format = target_config["archive_format"]

    # Create staging directory.
    staging = BUILD_DIR / "staging" / target
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    intel_macos = target == "x86_64-apple-darwin"
    version = lock["upstream"]["tag"].lstrip("v")
    payload = staging / f"onnxruntime-osx-x64-{version}" if intel_macos else staging
    payload.mkdir(exist_ok=True)

    _collect_package_files(lock, target, source_dir, build_dir, payload)
    _write_build_manifest(lock, target, payload, build_meta)

    # Create archive with deterministic timestamps. All entries use the ORT
    # commit date as their mtime so the same source lock + toolchain produces
    # byte-identical archives across different build hosts and times.
    PACKAGES_DIR.mkdir(parents=True, exist_ok=True)
    archive_base = f"onnxruntime-{version}-openkara-{target}"
    fixed_timestamp = _ort_commit_timestamp(lock)

    if archive_format == "tar.gz":
        archive_path = PACKAGES_DIR / f"{archive_base}.tar.gz"
        _make_tar(archive_path, staging, fixed_timestamp)
    elif archive_format == "zip":
        archive_path = PACKAGES_DIR / f"{archive_base}.zip"
        _make_zip(archive_path, staging, fixed_timestamp)
    else:
        raise ValueError(f"unknown archive format: {archive_format}")

    return archive_path


def _ort_commit_timestamp(lock: dict[str, Any]) -> int:
    """Return a deterministic Unix timestamp for archive entry mtimes.

    We use 315532800 (1980-01-01 00:00:00 UTC), the earliest timestamp
    supported by both the zip and tar formats. Using a fixed timestamp
    ensures the same source lock + toolchain produces byte-identical
    archives across different build hosts and times.
    """
    return 315532800  # 1980-01-01 00:00:00 UTC (zip epoch)


def _make_tar(archive_path: Path, staging: Path, fixed_timestamp: int) -> None:
    """Create a tar.gz archive with deterministic entry timestamps and
    ordering using Python's tarfile (no external tar binary).

    The gzip wrapper uses mtime=fixed_timestamp and an empty filename in
    its header so the archive is byte-identical across runs regardless of
    the output file path.
    """
    import gzip
    import io
    import tarfile
    # Use BytesIO as the gzip target so no filename is embedded in the
    # gzip header. This ensures byte-identical output regardless of the
    # output file path.
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=fixed_timestamp, filename="") as gz:
        with tarfile.open(fileobj=gz, mode="w") as tar:
            for f in sorted(staging.rglob("*")):
                if f.is_symlink():
                    info = tarfile.TarInfo(name=f.relative_to(staging).as_posix())
                    info.type = tarfile.SYMTYPE
                    info.linkname = os.readlink(f)
                    info.mtime = fixed_timestamp
                    info.mode = 0o755
                    tar.addfile(info)
                elif f.is_file():
                    rel = f.relative_to(staging).as_posix()
                    info = tarfile.TarInfo(name=rel)
                    info.size = f.stat().st_size
                    info.mtime = fixed_timestamp
                    info.mode = 0o644
                    info.uid = 0
                    info.gid = 0
                    info.uname = ""
                    info.gname = ""
                    with f.open("rb") as fh:
                        tar.addfile(info, fh)
    archive_path.write_bytes(buf.getvalue())


def _make_zip(archive_path: Path, staging: Path, fixed_timestamp: int) -> None:
    """Create a zip archive with deterministic entry timestamps and ordering."""
    import zipfile
    from datetime import datetime, timezone
    fixed_dt = datetime.fromtimestamp(fixed_timestamp, tz=timezone.utc)
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(staging.rglob("*")):
            if f.is_file():
                rel = f.relative_to(staging).as_posix()
                info = zipfile.ZipInfo(filename=rel, date_time=fixed_dt.timetuple()[:6])
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o644 << 16
                with f.open("rb") as fh:
                    zf.writestr(info, fh.read())


def _find_library(build_dir: Path, name: str) -> Path | None:
    """Search for a library file in the build directory."""
    for pattern in [f"**/{name}", f"**/Release/{name}", f"**/{name}.dylib",
                    f"**/{name}.so", f"**/{name}.dll"]:
        matches = list(build_dir.glob(pattern))
        if matches:
            return matches[0]
    return None


def _carried_forward_intel_entry(root: Path = ROOT) -> tuple[str, dict[str, Any]]:
    pointer = json.loads((root / "catalog" / "channels" / "stable-v2.json").read_text(encoding="utf-8"))
    release_id = pointer["release_id"]
    manifest = json.loads((root / "catalog" / "releases" / f"{release_id}.json").read_text(encoding="utf-8"))
    entry = next(
        (
            r for r in manifest.get("artifacts", {}).get("runtimes", [])
            if r.get("target_triple") == "x86_64-apple-darwin"
            and not r.get("deprecation", {}).get("deprecated")
        ),
        None,
    )
    if entry is None:
        raise RuntimeError(f"no active x86_64-apple-darwin runtime found in stable-v2 release {release_id}")
    url = entry.get("download_url", "")
    if not url.startswith("https://github.com/thedavidweng/openkara-models/releases/download/"):
        raise ValueError(f"unexpected Intel carry-forward download URL: {url!r}")
    return release_id, entry


def _carry_forward_intel_archive(
    lock: dict[str, Any],
    source_dir: Path,
    root: Path = ROOT,
    packages_dir: Path | None = None,
) -> dict[str, Any]:
    release_id, entry = _carried_forward_intel_entry(root)
    dest = (packages_dir or PACKAGES_DIR) / entry["filename"]
    archive_path = nuget_package.download(
        entry["download_url"],
        dest,
        int(entry["byte_size"]),
        entry["archive_digest"],
    )
    archive_utils.unpack_runtime_headers(archive_path, source_dir)
    return {
        "target": "x86_64-apple-darwin",
        "mode": "carried-forward",
        "reason": "upstream ORT git repository unavailable and Microsoft.ML.OnnxRuntime NuGet ships no osx-x64 binary",
        "requested_tag": lock["upstream"]["tag"],
        "requested_commit": lock["upstream"]["commit_sha"],
        "carried_from_release": release_id,
        "carried_tag": entry.get("upstream", {}).get("tag", ""),
        "carried_commit": entry.get("upstream", {}).get("commit_sha", ""),
        "artifact_id": entry["artifact_id"],
        "archive": str(archive_path),
        "filename": entry["filename"],
        "download_url": entry["download_url"],
        "byte_size": entry["byte_size"],
        "archive_digest": entry["archive_digest"],
    }


def _write_status(path: Path | None, status: dict[str, Any]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(status, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build ORT from source lock.")
    parser.add_argument("--target", required=True,
                        choices=["x86_64-apple-darwin",
                                 "x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu",
                                 "x86_64-pc-windows-msvc-cpu"],
                        help="Target triple to build.")
    parser.add_argument("--skip-clone", action="store_true",
                        help="Skip cloning; use existing ort/source/ checkout.")
    parser.add_argument("--source-dir", type=Path, default=SOURCE_DIR,
                        help="Source directory (default: ort/source/).")
    parser.add_argument("--build-dir", type=Path, default=None,
                        help="Build directory (default: ort/build/<target>/).")
    parser.add_argument("--locked", action="store_true",
                        help="Verify that the checked-out source tree and "
                             "submodules exactly match the source lock before "
                             "building. Required by the verification commands "
                             "(verify_runtime_package.py, CI).")
    parser.add_argument("--allow-carry-forward", action="store_true",
                        help="For x86_64-apple-darwin only: if upstream git clone/fetch fails, "
                             "keep and verify the previous stable-v2 Intel archive instead of failing.")
    parser.add_argument("--status-json", type=Path, default=None,
                        help="Optional path to write structured build/carry-forward status JSON.")
    args = parser.parse_args()

    if args.allow_carry_forward and args.target != "x86_64-apple-darwin":
        parser.error("--allow-carry-forward is only supported for x86_64-apple-darwin")

    lock = _load_lock()
    source_dir = args.source_dir
    build_dir = args.build_dir or (BUILD_DIR / args.target)
    if not args.skip_clone:
        print(f"Cloning ORT {lock['upstream']['tag']} ({lock['upstream']['commit_sha'][:12]})...")
        try:
            _clone_source(lock, source_dir)
        except UpstreamUnavailableError as exc:
            if not args.allow_carry_forward:
                raise
            print(
                f"WARNING: {exc}; carrying forward previous verified Intel macOS archive from stable-v2.",
                file=sys.stderr,
            )
            status = _carry_forward_intel_archive(lock, source_dir)
            _write_status(args.status_json, status)
            print(f"CARRIED FORWARD: {args.target}")
            print(f"  archive: {status['archive']}")
            print(f"  tag:     {status['carried_tag']} (release {status['carried_from_release']})")
            print(f"  sha256:  {status['archive_digest']}")
            return 0
    elif not source_dir.exists():
        print(f"ERROR: source dir not found: {source_dir}", file=sys.stderr)
        return 1

    # --locked: verify the upstream commit and all submodules match the lock
    # exactly. This catches drift when --skip-clone is used with a stale or
    # manually-modified checkout.
    if args.locked:
        print("Verifying source lock...")
        if not _verify_upstream_commit(lock, source_dir):
            return 1
        _verify_submodules(lock, source_dir)
        print("  source lock verified.")

    print(f"Building for {args.target}...")
    build_meta = _build_target(lock, args.target, source_dir, build_dir)

    print(f"Packaging {args.target}...")
    archive_path = _package_target(lock, args.target, source_dir, build_dir, build_meta)

    archive_size, archive_sha = _sha256_file(archive_path)
    _write_status(args.status_json, {
        "target": args.target,
        "mode": "source-built",
        "tag": lock["upstream"]["tag"],
        "commit_sha": lock["upstream"]["commit_sha"],
        "archive": str(archive_path),
        "filename": archive_path.name,
        "byte_size": archive_size,
        "archive_digest": archive_sha,
    })
    print(f"OK: {args.target}")
    print(f"  archive: {archive_path}")
    print(f"  size:    {archive_size} bytes")
    print(f"  sha256:  {archive_sha}")
    return 0


def _verify_upstream_commit(lock: dict[str, Any], source_dir: Path) -> bool:
    """Verify the checked-out HEAD matches the source lock's commit_sha."""
    expected = lock["upstream"]["commit_sha"]
    r = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(source_dir),
        capture_output=True,
        text=True,
        check=True,
    )
    actual = r.stdout.strip()
    if actual != expected:
        print(
            f"ERROR: upstream commit mismatch (expected {expected}, got {actual})",
            file=sys.stderr,
        )
        return False
    return True


if __name__ == "__main__":
    raise SystemExit(main())
