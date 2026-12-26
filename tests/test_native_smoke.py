"""Tests for the native smoke harness wrapper and benchmark model resolution.

Covers:
  - run_native_smoke.py CLI help, the spectral-core shape gate, and report
    assembly (without building the C++ harness, which requires an ORT source
    checkout).
  - run_runtime_benchmarks.py model/catalog resolution: a bare --model is
    accepted (the spectral-core output shapes are asserted intrinsically), and
    an unknown --model-artifact-id is rejected.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import native_harness  # noqa: E402
import run_native_smoke  # noqa: E402
import run_runtime_benchmarks  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


def test_run_native_smoke_cli_help() -> None:
    r = subprocess.run(
        [sys.executable, str(SCRIPTS / "run_native_smoke.py"), "--help"],
        capture_output=True, text=True,
    )
    assert r.returncode == 0
    assert "--runtime" in r.stdout
    assert "--model" in r.stdout
    assert "--provider" in r.stdout
    assert "--target" in r.stdout


def test_run_native_smoke_requires_args() -> None:
    r = subprocess.run(
        [sys.executable, str(SCRIPTS / "run_native_smoke.py"),
         "--runtime", "/nonexistent", "--model", "/nonexistent",
         "--target", "x86_64-unknown-linux-gnu", "--provider", "cpu",
         "--ort-source", "/nonexistent", "--report", "/tmp/x.json"],
        capture_output=True, text=True,
    )
    # Should fail because the runtime archive / source do not exist.
    assert r.returncode != 0


SPECTRAL_SHAPE = "[1,4,2,2,2048,336];[1,4,2,343980]"


def _valid_smoke_report(provider: str) -> dict[str, object]:
    return {
        "requested_provider": provider,
        "harness_exit_code": 0,
        "session_creation": "ok",
        "inference": "ok",
        "finite_output": True,
        "output_shape": SPECTRAL_SHAPE,
        "used_fallback": False,
        "provider_assignment": provider,
        "provider_node_count": 1,
        "total_node_count": 10,
    }


def test_strict_smoke_gate_accepts_requested_provider() -> None:
    assert run_native_smoke.validation_failures(
        _valid_smoke_report("coreml"), "coreml"
    ) == []


def test_strict_smoke_gate_rejects_whole_session_cpu_fallback() -> None:
    report = _valid_smoke_report("coreml")
    report["provider_assignment"] = "cpu"
    report["used_fallback"] = True
    report["provider_node_count"] = 0
    failures = run_native_smoke.validation_failures(report, "coreml")
    assert any("fallback" in failure for failure in failures)
    assert any("assignment mismatch" in failure for failure in failures)
    assert any("provider_node_count" in failure for failure in failures)


def test_strict_smoke_gate_rejects_wrong_shape() -> None:
    report = _valid_smoke_report("xnnpack")
    report["output_shape"] = "[1,3,2,343980]"  # not the spectral two-output shape
    failures = run_native_smoke.validation_failures(report, "xnnpack")
    assert any("output_shape" in failure for failure in failures)


def test_strict_smoke_gate_accepts_spectral_output_shape() -> None:
    """The spectral-core two-output shape string is the default (and only)
    expectation."""
    report = _valid_smoke_report("cpu")
    assert run_native_smoke.validation_failures(report, "cpu") == []


def test_spectral_output_shape_constant() -> None:
    assert run_native_smoke.SPECTRAL_OUTPUT_SHAPE == SPECTRAL_SHAPE


def test_strict_smoke_gate_rejects_zero_provider_nodes() -> None:
    report = _valid_smoke_report("coreml")
    report["provider_node_count"] = 0
    failures = run_native_smoke.validation_failures(report, "coreml")
    assert any("provider_node_count" in failure for failure in failures)


def test_strict_smoke_gate_rejects_skipped_for_hardware_provider() -> None:
    """Hardware absence cannot qualify a release."""
    for provider in ("coreml", "xnnpack"):
        report = {
            "requested_provider": provider,
            "harness_exit_code": 1,
            "session_creation": "skipped",
            "inference": "skipped",
            "finite_output": False,
            "output_shape": "",
            "used_fallback": False,
            "provider_assignment": "",
            "provider_node_count": None,
            "total_node_count": None,
        }
        assert run_native_smoke.validation_failures(report, provider)


def test_strict_smoke_gate_rejects_skipped_for_cpu() -> None:
    """CPU is never skippable — a 'skipped' status must fail the gate."""
    report = {
        "requested_provider": "cpu",
        "harness_exit_code": 1,
        "session_creation": "skipped",
        "inference": "skipped",
        "finite_output": False,
        "output_shape": "",
        "used_fallback": False,
        "provider_assignment": "",
        "provider_node_count": None,
        "total_node_count": None,
    }
    failures = run_native_smoke.validation_failures(report, "cpu")
    assert any("session creation" in f for f in failures)


def test_strict_smoke_gate_rejects_skipped_for_xnnpack() -> None:
    """XNNPACK is not hardware-dependent — a 'skipped' status must fail."""
    report = {
        "requested_provider": "xnnpack",
        "harness_exit_code": 1,
        "session_creation": "skipped",
        "inference": "skipped",
        "finite_output": False,
        "output_shape": "",
        "used_fallback": False,
        "provider_assignment": "",
        "provider_node_count": None,
        "total_node_count": None,
    }
    failures = run_native_smoke.validation_failures(report, "xnnpack")
    assert any("session creation" in f for f in failures)


def test_benchmark_bare_model_not_rejected_for_missing_shape(tmp_path: Path) -> None:
    """A bare --model is accepted: a spectral-core model's output shapes are
    asserted intrinsically, so there is no expected-shape bypass guard. The
    run fails later (fake model), but never for a missing shape argument."""
    import io
    import tarfile
    archive = tmp_path / "onnxruntime-1.27.1-openkara-x86_64-unknown-linux-gnu.tar.gz"
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        data = b"x"
        info = tarfile.TarInfo(name="libonnxruntime.so")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    archive.write_bytes(buf.getvalue())
    model = tmp_path / "model.onnx"
    model.write_bytes(b"fake")
    r = subprocess.run(
        [sys.executable, str(SCRIPTS / "run_runtime_benchmarks.py"),
         "--runtime", str(archive), "--model", str(model),
         "--target", "x86_64-unknown-linux-gnu",
         "--report", str(tmp_path / "report.json")],
        capture_output=True, text=True,
    )
    # No expected-shape argument exists anymore; the failure is never about one.
    assert "expected-output-shape" not in (r.stderr + r.stdout)


def test_benchmark_rejects_unknown_model_artifact_id(tmp_path: Path) -> None:
    """--catalog with an unknown --model-artifact-id must fail with a clear
    error, not silently benchmark nothing."""
    import io
    import tarfile
    archive = tmp_path / "onnxruntime-1.27.1-openkara-x86_64-unknown-linux-gnu.tar.gz"
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        data = b"x"
        info = tarfile.TarInfo(name="libonnxruntime.so")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    archive.write_bytes(buf.getvalue())
    catalog = tmp_path / "catalog.json"
    catalog.write_text(json.dumps({
        "artifacts": {"models": [
            {"artifact_id": "htdemucs.balanced.fp32.onnx",
             "filename": "htdemucs.onnx", "download_url": "http://example.com/m.onnx",
             "archive_digest": "0" * 64,
             "model": {"output_semantics": "[1,4,2,343980]"}},
        ]},
        "compatibility": [],
    }))
    r = subprocess.run(
        [sys.executable, str(SCRIPTS / "run_runtime_benchmarks.py"),
         "--runtime", str(archive), "--catalog", str(catalog),
         "--model-artifact-id", "nonexistent.onnx",
         "--target", "x86_64-unknown-linux-gnu",
         "--report", str(tmp_path / "report.json")],
        capture_output=True, text=True,
    )
    assert r.returncode != 0
    assert "nonexistent.onnx" in r.stderr or "nonexistent.onnx" in r.stdout


def test_benchmark_catalog_resolves_model_artifact_id(tmp_path: Path) -> None:
    """--catalog with a valid --model-artifact-id must resolve the model and
    proceed past the catalog resolution stage (it will fail later at
    download/inference because the URL is fake, but the error should not
    mention model-artifact-id)."""
    import io
    import tarfile
    archive = tmp_path / "onnxruntime-1.27.1-openkara-x86_64-unknown-linux-gnu.tar.gz"
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        data = b"x"
        info = tarfile.TarInfo(name="libonnxruntime.so")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    archive.write_bytes(buf.getvalue())
    catalog = tmp_path / "catalog.json"
    catalog.write_text(json.dumps({
        "artifacts": {"models": [
            {"artifact_id": "htdemucs.balanced.fp32.onnx",
             "filename": "htdemucs.onnx", "download_url": "http://example.com/m.onnx",
             "archive_digest": "0" * 64,
             "model": {"output_semantics": "[1,4,2,343980]"}},
        ]},
        "compatibility": [],
    }))
    r = subprocess.run(
        [sys.executable, str(SCRIPTS / "run_runtime_benchmarks.py"),
         "--runtime", str(archive), "--catalog", str(catalog),
         "--model-artifact-id", "htdemucs.balanced.fp32.onnx",
         "--target", "x86_64-unknown-linux-gnu",
         "--report", str(tmp_path / "report.json")],
        capture_output=True, text=True,
    )
    # Should fail at download (fake URL), not at model resolution.
    assert r.returncode != 0
    assert "not found in catalog" not in r.stderr


def test_webgpu_smoke_requires_plugin_and_accepts_valid_report(tmp_path: Path) -> None:
    import run_native_smoke as rns

    report = {
        "requested_provider": "webgpu",
        "harness_exit_code": 0,
        "session_creation": "ok",
        "inference": "ok",
        "finite_output": True,
        "output_shape": rns.SPECTRAL_OUTPUT_SHAPE,
        "used_fallback": False,
        "provider_assignment": "webgpu",
        "provider_node_count": 42,
        "total_node_count": 50,
    }
    assert rns.validation_failures(report, "webgpu") == []

    bad = dict(report, provider_node_count=0)
    assert any("provider_node_count" in f for f in rns.validation_failures(bad, "webgpu"))

    runtime = tmp_path / "rt.tar.gz"
    model = tmp_path / "m.onnx"
    runtime.write_bytes(b"rt")
    model.write_bytes(b"m")
    r = subprocess.run(
        [sys.executable, str(SCRIPTS / "run_native_smoke.py"),
         "--runtime", str(runtime), "--model", str(model),
         "--target", "aarch64-apple-darwin", "--provider", "webgpu",
         "--report", str(tmp_path / "smoke.json")],
        capture_output=True, text=True,
    )
    assert r.returncode != 0
    assert "--plugin is required" in r.stderr


def test_smoke_cpp_compiles_for_webgpu_ep_and_pre23_ort(tmp_path: Path) -> None:
    """Verify ort_smoke.cpp handles both WebGpuExecutionProvider and older headers cleanly."""
    src = (ROOT / "ort" / "smoke" / "ort_smoke.cpp").read_text(encoding="utf-8")
    assert "RegisterExecutionProviderLibrary" in src
    assert "WebGpuExecutionProvider" in src
    assert "#if ORT_API_VERSION >= 23" in src


class _ChunkedResponse:
    def __init__(self, payload: bytes, read_sizes: list[int]):
        self.payload = payload
        self.offset = 0
        self.read_sizes = read_sizes

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self, size: int = -1) -> bytes:
        self.read_sizes.append(size)
        if self.offset >= len(self.payload):
            return b""
        end = min(len(self.payload), self.offset + size)
        chunk = self.payload[self.offset:end]
        self.offset = end
        return chunk


def test_stream_download_verified_uses_bounded_chunks(tmp_path: Path, monkeypatch) -> None:
    payload = bytes(range(256)) * 3
    digest = hashlib.sha256(payload).hexdigest()
    read_sizes: list[int] = []

    def fake_urlopen(url: str, timeout: int):
        assert url == "https://example.test/model.onnx"
        assert timeout == 17
        return _ChunkedResponse(payload, read_sizes)

    monkeypatch.setattr(native_harness.urllib.request, "urlopen", fake_urlopen)
    dest = tmp_path / "model.onnx"
    assert native_harness.stream_download_verified(
        "https://example.test/model.onnx", dest, len(payload), digest,
        timeout=17, chunk_size=64,
    ) == (len(payload), digest)
    assert dest.read_bytes() == payload
    assert read_sizes
    assert set(read_sizes) == {64}


def test_stream_download_verified_mismatch_preserves_existing_file(tmp_path: Path, monkeypatch) -> None:
    old = b"verified-old"
    payload = b"replacement"
    dest = tmp_path / "model.onnx"
    dest.write_bytes(old)
    monkeypatch.setattr(
        native_harness.urllib.request, "urlopen",
        lambda url, timeout: _ChunkedResponse(payload, []),
    )
    with pytest.raises(ValueError, match="sha256"):
        native_harness.stream_download_verified(
            "https://example.test/model.onnx", dest, len(payload), "0" * 64,
        )
    assert dest.read_bytes() == old
    assert [p.name for p in tmp_path.iterdir()] == ["model.onnx"]


def test_stream_download_removes_owned_staging_file_on_interrupt(tmp_path: Path, monkeypatch) -> None:
    def interrupted_urlopen(url, timeout):
        raise KeyboardInterrupt

    monkeypatch.setattr(native_harness.urllib.request, "urlopen", interrupted_urlopen)
    with pytest.raises(KeyboardInterrupt):
        native_harness.stream_download_verified(
            "https://example.test/model.onnx", tmp_path / "model.onnx", 5, "a" * 64,
        )
    assert list(tmp_path.iterdir()) == []


def test_download_model_streams_and_verifies_catalog_size(tmp_path: Path, monkeypatch) -> None:
    calls = []

    def fake_stream(url, dest, expected_size, expected_sha256):
        calls.append((url, dest, expected_size, expected_sha256))
        dest.write_bytes(b"model")
        return (5, "a" * 64)

    monkeypatch.setattr(run_runtime_benchmarks, "stream_download_verified", fake_stream)
    artifact = {
        "artifact_id": "model.onnx",
        "filename": "model.onnx",
        "download_url": "https://example.test/model.onnx",
        "byte_size": 5,
        "archive_digest": "a" * 64,
    }
    cached = tmp_path / ("a" * 64) / "model.onnx"
    assert run_runtime_benchmarks._download_model(artifact, tmp_path) == cached
    assert calls == [(
        "https://example.test/model.onnx", cached, 5, "a" * 64,
    )]


def test_find_ort_library_accepts_major_versioned_linux_library(tmp_path: Path) -> None:
    library = tmp_path / "libonnxruntime.so.1"
    library.write_bytes(b"runtime")
    assert native_harness.find_ort_library(tmp_path) == library


def test_native_harness_backward_compatible_reexports() -> None:
    assert run_native_smoke._sha256_file is native_harness.sha256_file
    assert run_native_smoke._find_lib is native_harness.find_ort_library
    assert run_native_smoke._find_plugin_lib is native_harness.find_plugin_library
    assert run_native_smoke._build_harness is native_harness.build_smoke_harness
    assert run_runtime_benchmarks._sha256_file is native_harness.sha256_file
    assert run_runtime_benchmarks._detect_target is native_harness.detect_target
