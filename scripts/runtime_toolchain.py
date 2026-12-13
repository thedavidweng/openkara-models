#!/usr/bin/env python3
"""Toolchain probes for reproducible ONNX Runtime source builds."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any


def _version_ge(actual: str, required: str) -> bool:
    """Return True if ``actual`` >= ``required`` as a dotted version."""
    def _key(v: str) -> tuple[int, ...]:
        return tuple(int(p) for p in re.split(r"[.]", v) if p.isdigit())
    return _key(actual) >= _key(required)


def _find_windows_patch() -> Path | None:
    """The GNU patch selected for Windows builds via PATCH_EXECUTABLE.

    Never falls back to whatever patch is on PATH: Git for Windows ships
    patch 2.7.6, which rejects ORT's onnx.patch.
    """
    val = os.environ.get("PATCH_EXECUTABLE")
    return Path(val) if val else None


def _check_python(tc: dict[str, Any], errors: list[str]) -> None:
    required_py = tc.get("python_version", "3.11")
    actual_py = f"{sys.version_info.major}.{sys.version_info.minor}"
    if actual_py != required_py:
        errors.append(f"python version: expected {required_py}, got {actual_py}")


def _check_cmake(tc: dict[str, Any], errors: list[str]) -> None:
    required_cmake = tc.get("cmake_minimum_version", "3.28")
    try:
        r = subprocess.run(["cmake", "--version"], capture_output=True, text=True)
        if r.returncode != 0:
            errors.append("cmake: not found on PATH")
        else:
            first = r.stdout.strip().splitlines()[0]
            parts = first.split()
            ver = parts[-1] if parts else "0"
            if not _version_ge(ver, required_cmake):
                errors.append(
                    f"cmake version: expected >= {required_cmake}, got {ver}"
                )
    except FileNotFoundError:
        errors.append("cmake: not found on PATH")


def _check_xcode(tc: dict[str, Any], errors: list[str]) -> None:
    required_xcode = tc.get("xcode_version", "16.0")
    try:
        r = subprocess.run(["xcodebuild", "-version"], capture_output=True,
                           text=True)
        if r.returncode != 0:
            errors.append("xcodebuild: not found (Xcode not installed?)")
        else:
            first = r.stdout.strip().splitlines()[0]
            parts = first.split()
            ver = parts[-1] if parts else "0"
            if not _version_ge(ver, required_xcode):
                errors.append(
                    f"xcode version: expected >= {required_xcode}, got {ver}"
                )
    except FileNotFoundError:
        errors.append("xcodebuild: not found (Xcode not installed?)")


def _check_gcc(tc: dict[str, Any], errors: list[str]) -> None:
    required_gcc = tc.get("gcc_version", "13")
    try:
        r = subprocess.run(["gcc", "--version"], capture_output=True, text=True)
        if r.returncode != 0:
            errors.append("gcc: not found on PATH")
        else:
            first = r.stdout.strip().splitlines()[0]
            m = re.search(r"(\d+)\.", first)
            major = m.group(1) if m else "0"
            if major != str(required_gcc):
                errors.append(
                    f"gcc major version: expected {required_gcc}, got {major}"
                )
    except FileNotFoundError:
        errors.append("gcc: not found on PATH")


def _check_windows_toolchain(tc: dict[str, Any], errors: list[str]) -> None:
    required_vs = tc.get("visual_studio_version", "2022")
    # On Windows the MSVC compiler (cl.exe) is not on PATH in a plain
    # shell — it is only available after sourcing vcvarsall.bat. CMake's
    # Visual Studio generator finds MSVC via the registry/vswhere without
    # vcvars, so the build itself works, but a direct cl.exe probe fails.
    # Use vswhere (always present on GitHub Windows runners and any VS
    # install) to detect the installed Visual Studio and verify its major
    # version matches the requirement (17.x = VS 2022).
    vs_major = {"2022": 17, "2019": 16}
    expected_major = vs_major.get(str(required_vs))
    vswhere = Path(r"C:\Program Files (x86)\Microsoft Visual Studio"
                   r"\Installer\vswhere.exe")
    if expected_major is None:
        errors.append(
            f"visual_studio_version: unknown required {required_vs}"
        )
    elif not vswhere.is_file():
        errors.append("vswhere.exe: not found (Visual Studio Installer "
                      "absent)")
    else:
        r = subprocess.run(
            [str(vswhere), "-latest", "-products", "*",
             "-property", "installationVersion"],
            capture_output=True, text=True,
        )
        ver_str = r.stdout.strip()
        major = 0
        if ver_str:
            try:
                major = int(ver_str.split(".")[0])
            except ValueError:
                pass
        if major != expected_major:
            errors.append(
                f"visual studio: expected {required_vs} "
                f"(major {expected_major}), got version "
                f"{ver_str or 'none'} (major {major})"
            )

    # GNU patch >= 2.8 requirement.
    # ORT applies cmake/patches/onnx/onnx.patch to onnx v1.22.0 via FetchContent.
    # Upstream's patch has whitespace-mismatched context for scoped_resource.h;
    # GNU patch 2.8 applies it cleanly, but older patch utilities (such as
    # Git for Windows' patch 2.7.6) reject it with hunk failures.
    required_patch = tc.get("patch_minimum_version", "2.8")
    patch_exe = _find_windows_patch()
    if patch_exe is None or not patch_exe.is_file():
        errors.append(
            f"patch: not found (set PATCH_EXECUTABLE to GNU patch >= "
            f"{required_patch})"
        )
    else:
        r = subprocess.run([str(patch_exe), "--version"],
                           capture_output=True, text=True)
        m = re.search(r"(\d+(?:\.\d+)+)", r.stdout)
        ver = m.group(1) if r.returncode == 0 and m else "0"
        if not _version_ge(ver, required_patch):
            errors.append(
                f"patch version: expected >= {required_patch}, "
                f"got {ver} from {patch_exe}"
            )


def _assert_toolchain(lock: dict[str, Any], target: str) -> None:
    """Assert the local toolchain matches the source lock before building.

    Checks Python version, CMake minimum version, the configured compiler
    version, and Xcode version (on Apple targets). Fails the build on
    mismatch. This runs before any CMake invocation so a wrong toolchain is
    caught early instead of producing a broken library.
    """
    tc = lock.get("toolchain", {})
    errors: list[str] = []

    _check_python(tc, errors)
    _check_cmake(tc, errors)
    if "darwin" in target:
        _check_xcode(tc, errors)
    if "linux" in target:
        _check_gcc(tc, errors)
    elif "windows" in target:
        _check_windows_toolchain(tc, errors)

    if errors:
        for e in errors:
            print(f"  TOOLCHAIN MISMATCH: {e}", file=sys.stderr)
        details = "; ".join(errors)
        raise RuntimeError(
            f"toolchain verification failed ({len(errors)} error(s)): {details}; "
            "the local toolchain does not match ort/source-lock.json"
        )
