"""Shared helpers for the native ORT smoke, benchmark, and comparison harnesses."""
from __future__ import annotations

import hashlib
import os
import platform
import subprocess
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SMOKE_DIR = ROOT / "ort" / "smoke"
DOWNLOAD_CHUNK_SIZE = 1 << 20


def sha256_file(path: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(DOWNLOAD_CHUNK_SIZE), b""):
            digest.update(chunk)
            size += len(chunk)
    return size, digest.hexdigest()


def find_ort_library(dest: Path) -> Path:
    libraries = [
        p for p in dest.rglob("*")
        if p.is_file() and p.name.lower() in {
            "libonnxruntime.so", "libonnxruntime.dylib", "onnxruntime.dll",
        }
    ]
    if not libraries:
        libraries = [
            *dest.rglob("libonnxruntime.*.*.*.dylib"),
            *dest.rglob("libonnxruntime.so.*"),
        ]
    if len(libraries) != 1:
        raise ValueError("runtime archive must contain exactly one ORT runtime library")
    return libraries[0]


def find_plugin_library(dest: Path) -> Path:
    libraries = [
        p for p in dest.rglob("*")
        if p.is_file() and p.name.lower() in {
            "libonnxruntime_providers_webgpu.so",
            "libonnxruntime_providers_webgpu.dylib",
            "onnxruntime_providers_webgpu.dll",
        }
    ]
    if len(libraries) != 1:
        raise ValueError("plugin archive must contain exactly one WebGPU provider library")
    return libraries[0]


def build_smoke_harness(ort_source: Path, build_dir: Path) -> Path:
    """Build the C++ smoke harness via CMake and return the binary path."""
    build_dir.mkdir(parents=True, exist_ok=True)
    # Pass an absolute ORT_SOURCE_DIR so cmake's get_filename_component(...
    # ABSOLUTE) resolves the include directory correctly regardless of the
    # cmake working directory / CMAKE_CURRENT_SOURCE_DIR.
    ort_source_abs = ort_source.resolve()
    configure = [
        "cmake", "-S", str(SMOKE_DIR), "-B", str(build_dir),
        f"-DORT_SOURCE_DIR={ort_source_abs}", "-DCMAKE_BUILD_TYPE=Release",
    ]
    result = subprocess.run(configure, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"cmake configure failed:\n{result.stderr}")
    # Keep even the small harness within the shared-host two-job limit.
    build = [
        "cmake", "--build", str(build_dir), "--config", "Release",
        "--parallel", str(min(2, os.cpu_count() or 1)),
    ]
    result = subprocess.run(build, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"cmake build failed:\n{result.stderr}")
    binary = build_dir / ("ort_smoke.exe" if os.name == "nt" else "ort_smoke")
    if binary.is_file():
        return binary
    alt = build_dir / "Release" / "ort_smoke.exe"
    if alt.is_file():
        return alt
    raise FileNotFoundError(f"ort_smoke binary not found under {build_dir}")


def detect_target() -> str:
    system = platform.system()
    machine = platform.machine()
    if system == "Darwin" and machine == "arm64":
        return "aarch64-apple-darwin"
    if system == "Darwin" and machine == "x86_64":
        return "x86_64-apple-darwin"
    if system == "Linux" and machine == "x86_64":
        return "x86_64-unknown-linux-gnu"
    if system == "Linux" and machine == "aarch64":
        return "aarch64-unknown-linux-gnu"
    if system == "Windows" and machine == "AMD64":
        return "x86_64-pc-windows-msvc"
    return f"unknown-{system}-{machine}"


def stream_download_verified(
    url: str,
    dest: Path,
    expected_size: int | None = None,
    expected_sha256: str | None = None,
    *,
    timeout: int = 300,
    chunk_size: int = DOWNLOAD_CHUNK_SIZE,
) -> tuple[int, str]:
    """Stream ``url`` to ``dest`` while verifying size and SHA-256.

    At most one chunk is held in memory. The download is written to a partial
    file first so a failed transfer never replaces a verified destination.
    Returns the verified ``(size, sha256)`` pair.
    """
    if not expected_sha256:
        raise ValueError("expected_sha256 is required")
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial: Path | None = None
    digest = hashlib.sha256()
    size = 0
    try:
        # Each transfer owns an exclusively created staging file. A fixed
        # sibling path would let concurrent downloads truncate, rename, or
        # delete one another's partially written model.
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=dest.parent, prefix=f".{dest.name}.", suffix=".part", delete=False,
        ) as out:
            partial = Path(out.name)
            with urllib.request.urlopen(url, timeout=timeout) as response:  # noqa: S310
                while chunk := response.read(chunk_size):
                    out.write(chunk)
                    digest.update(chunk)
                    size += len(chunk)
        actual = (size, digest.hexdigest())
        if expected_size is not None and size != expected_size:
            raise ValueError(
                f"{url}: expected {expected_size} bytes, got {size} bytes"
            )
        if actual[1] != expected_sha256.lower():
            raise ValueError(
                f"{url}: expected sha256 {expected_sha256.lower()}, got {actual[1]}"
            )
        partial.replace(dest)
        return actual
    except BaseException:
        if partial is not None:
            partial.unlink(missing_ok=True)
        raise
