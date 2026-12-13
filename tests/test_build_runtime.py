"""Tests for build_runtime.py argument parsing and reproducibility features.

These tests do not run the actual build (which requires a full ORT source
checkout and CMake toolchain). They verify the argument parser, the --locked
flag, and the archive creation functions.
"""

from __future__ import annotations

import io
import json
import os
import sys
import tarfile
import tempfile
import unittest
import zipfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

ROOT_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT_DIR / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import build_runtime as br  # noqa: E402
import runtime_toolchain as rt  # noqa: E402


class LockedFlagTests(unittest.TestCase):
    def test_locked_flag_is_parsed(self):
        """The --locked flag must be accepted by the argument parser."""
        with mock.patch.object(sys, "argv", [
            "build_runtime.py", "--target", "x86_64-apple-darwin", "--locked",
        ]):
            with mock.patch.object(br, "_load_lock", return_value={
                "upstream": {"commit_sha": "a" * 40, "tag": "v1.27.1", "repo": "microsoft/onnxruntime"},
                "submodules": {},
                "targets": {"x86_64-apple-darwin": {}},
            }):
                with mock.patch.object(br, "_clone_source"):
                    with mock.patch.object(br, "_verify_upstream_commit", return_value=True):
                        with mock.patch.object(br, "_verify_submodules"):
                            with mock.patch.object(br, "_build_target", return_value={}):
                                with mock.patch.object(br, "_package_target", return_value=Path("/tmp/fake.tar.gz")):
                                    with mock.patch.object(br, "_sha256_file", return_value=(0, "0" * 64)):
                                        with redirect_stdout(io.StringIO()):
                                            code = br.main()
        self.assertEqual(code, 0)

    def test_locked_flag_verifies_upstream_commit(self):
        """--locked must call _verify_upstream_commit and fail if it returns False."""
        fake_source = Path("/fake/source")
        with mock.patch.object(sys, "argv", [
            "build_runtime.py", "--target", "x86_64-apple-darwin",
            "--locked", "--skip-clone", "--source-dir", str(fake_source),
        ]):
            with mock.patch.object(br, "_load_lock", return_value={
                "upstream": {"commit_sha": "a" * 40, "tag": "v1.27.1", "repo": "microsoft/onnxruntime"},
                "submodules": {},
                "targets": {"x86_64-apple-darwin": {}},
            }):
                with mock.patch.object(Path, "exists", return_value=True):
                    with mock.patch.object(br, "_verify_upstream_commit", return_value=False) as mock_verify:
                        with mock.patch.object(br, "_verify_submodules") as mock_sub:
                            out = io.StringIO()
                            err = io.StringIO()
                            with redirect_stdout(out), redirect_stderr(err):
                                code = br.main()
        self.assertNotEqual(code, 0)
        mock_verify.assert_called_once()
        mock_sub.assert_not_called()

    def test_no_locked_flag_skips_verification(self):
        """Without --locked, verification is skipped."""
        fake_source = Path("/fake/source")
        with mock.patch.object(sys, "argv", [
            "build_runtime.py", "--target", "x86_64-apple-darwin",
            "--skip-clone", "--source-dir", str(fake_source),
        ]):
            with mock.patch.object(br, "_load_lock", return_value={
                "upstream": {"commit_sha": "a" * 40, "tag": "v1.27.1", "repo": "microsoft/onnxruntime"},
                "submodules": {},
                "targets": {"x86_64-apple-darwin": {}},
            }):
                with mock.patch.object(Path, "exists", return_value=True):
                    with mock.patch.object(br, "_verify_upstream_commit", return_value=True) as mock_verify:
                        with mock.patch.object(br, "_build_target", return_value={}):
                            with mock.patch.object(br, "_package_target", return_value=Path("/tmp/fake.tar.gz")):
                                with mock.patch.object(br, "_sha256_file", return_value=(0, "0" * 64)):
                                    with redirect_stdout(io.StringIO()):
                                        code = br.main()
        self.assertEqual(code, 0)
        mock_verify.assert_not_called()


class IntelPackageTests(unittest.TestCase):
    def test_official_layout_and_relative_links(self):
        target = "x86_64-apple-darwin"
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source"
            header = source / br.ort_api_version.HEADER_REL
            header.parent.mkdir(parents=True)
            header.write_text("header")
            build = root / "build"
            build.mkdir()
            (build / "libonnxruntime.dylib").write_bytes(b"library")
            lock = {"upstream": {"tag": "v1.31.1"}, "toolchain": {}, "targets": {target: {"artifact_name": "libonnxruntime.dylib", "archive_format": "tar.gz"}}}
            with mock.patch.object(br, "BUILD_DIR", root / "work"), \
                 mock.patch.object(br, "PACKAGES_DIR", root / "packages"), \
                 mock.patch.object(br.ort_api_version, "required_headers", return_value=[header.name]):
                output = br._package_target(lock, target, source, build, {})
            with tarfile.open(output) as archive:
                prefix = "onnxruntime-osx-x64-1.31.1/"
                assert archive.getmember(prefix + "include/onnxruntime_c_api.h").isfile()
                assert archive.getmember(prefix + "lib/libonnxruntime.1.31.1.dylib").isfile()
                assert archive.getmember(prefix + "lib/libonnxruntime.dylib").linkname == "libonnxruntime.1.dylib"
                manifest = json.load(archive.extractfile(prefix + "build-manifest.json"))
                assert "lib/libonnxruntime.dylib" not in manifest["files"]


class ReproducibilityTests(unittest.TestCase):
    def test_build_metadata_has_no_build_host(self):
        """_build_target must not include build_host in the returned metadata."""
        lock = {
            "upstream": {"commit_sha": "a" * 40, "tag": "v1.27.1", "repo": "microsoft/onnxruntime"},
            "submodules": {},
            "targets": {"x86_64-apple-darwin": {"cmake_args": [], "deployment_target": "14.2"}},
            "toolchain": {"python_version": "3.11", "cmake_minimum_version": "3.28",
                          "xcode_version": "16.0", "gcc_version": "13",
                          "visual_studio_version": "2022"},
        }
        with mock.patch.object(br, "_run"):
            with mock.patch.object(br, "_assert_toolchain"):
                with mock.patch.object(br.ort_api_version, "parse_ort_api_version", return_value=27):
                    with mock.patch.object(br, "_get_submodule_state", return_value={}):
                        with mock.patch.object(br.os, "cpu_count", return_value=4):
                            platform_mock = mock.MagicMock()
                            platform_mock.system = mock.Mock(return_value="Darwin")
                            platform_mock.release = mock.Mock(return_value="24.0")
                            platform_mock.machine = mock.Mock(return_value="arm64")
                            with mock.patch.object(br, "platform", platform_mock):
                                with tempfile.TemporaryDirectory() as td:
                                    source_dir = Path(td) / "source"
                                    source_dir.mkdir()
                                    build_dir = Path(td) / "build"
                                    meta = br._build_target(lock, "x86_64-apple-darwin",
                                                            source_dir, build_dir)
        self.assertNotIn("build_host", meta,
                         "build_host must not be in build metadata (reproducibility)")
        self.assertIn("-DCMAKE_OSX_DEPLOYMENT_TARGET=14.2", meta["cmake_args"])
        self.assertIn("build_os", meta)
        self.assertIn("build_arch", meta)
        self.assertEqual(meta["ort_api_version"], 27)

    def test_tar_archive_has_deterministic_timestamps(self):
        """_make_tar must produce archives with deterministic mtime for all entries."""
        with tempfile.TemporaryDirectory() as td:
            staging = Path(td) / "staging"
            staging.mkdir()
            (staging / "file1.txt").write_bytes(b"hello")
            (staging / "file2.txt").write_bytes(b"world")
            archive = Path(td) / "test.tar.gz"
            br._make_tar(archive, staging, 315532800)
            with tarfile.open(archive, "r:gz") as tar:
                for member in tar.getmembers():
                    if member.isfile():
                        self.assertEqual(member.mtime, 315532800,
                                         f"{member.name}: mtime must be deterministic")
                        self.assertEqual(member.uid, 0)
                        self.assertEqual(member.gid, 0)
                        self.assertEqual(member.uname, "")
                        self.assertEqual(member.gname, "")

    def test_zip_archive_has_deterministic_timestamps(self):
        """_make_zip must produce archives with fixed date_time for all entries."""
        with tempfile.TemporaryDirectory() as td:
            staging = Path(td) / "staging"
            staging.mkdir()
            (staging / "file1.txt").write_bytes(b"hello")
            (staging / "file2.txt").write_bytes(b"world")
            archive = Path(td) / "test.zip"
            br._make_zip(archive, staging, 315532800)
            with zipfile.ZipFile(archive, "r") as zf:
                for info in zf.infolist():
                    if not info.is_dir():
                        self.assertEqual(info.date_time, (1980, 1, 1, 0, 0, 0),
                                         f"{info.filename}: date_time must be deterministic")

    def test_tar_archives_are_byte_identical(self):
        """Regenerating a tar archive with the same content must produce
        byte-identical output (deterministic ordering + timestamps + gzip)."""
        with tempfile.TemporaryDirectory() as td:
            staging = Path(td) / "staging"
            staging.mkdir()
            (staging / "file1.txt").write_bytes(b"hello")
            (staging / "file2.txt").write_bytes(b"world")
            archive1 = Path(td) / "test1.tar.gz"
            archive2 = Path(td) / "test2.tar.gz"
            br._make_tar(archive1, staging, 315532800)
            br._make_tar(archive2, staging, 315532800)
            self.assertEqual(archive1.read_bytes(), archive2.read_bytes())

    def test_zip_archives_are_byte_identical(self):
        """Regenerating a zip archive with the same content must produce
        byte-identical output."""
        with tempfile.TemporaryDirectory() as td:
            staging = Path(td) / "staging"
            staging.mkdir()
            (staging / "file1.txt").write_bytes(b"hello")
            (staging / "file2.txt").write_bytes(b"world")
            archive1 = Path(td) / "test1.zip"
            archive2 = Path(td) / "test2.zip"
            br._make_zip(archive1, staging, 315532800)
            br._make_zip(archive2, staging, 315532800)
            self.assertEqual(archive1.read_bytes(), archive2.read_bytes())


class SubmoduleVerificationTests(unittest.TestCase):
    def test_verify_submodules_passes_on_match(self):
        lock = {"submodules": {"cmake/external/onnx": {"expected_sha": "a" * 40}}}
        with mock.patch.object(br, "_get_submodule_state", return_value={
            "cmake/external/onnx": "a" * 40,
        }):
            br._verify_submodules(lock, Path("/fake"))  # should not raise

    def test_verify_submodules_fails_on_mismatch(self):
        lock = {"submodules": {"cmake/external/onnx": {"expected_sha": "a" * 40}}}
        with mock.patch.object(br, "_get_submodule_state", return_value={
            "cmake/external/onnx": "b" * 40,
        }):
            with self.assertRaises(RuntimeError) as ctx:
                br._verify_submodules(lock, Path("/fake"))
            self.assertIn("submodule verification failed", str(ctx.exception))

    def test_verify_submodules_fails_on_missing(self):
        lock = {"submodules": {"cmake/external/onnx": {"expected_sha": "a" * 40}}}
        with mock.patch.object(br, "_get_submodule_state", return_value={}):
            with self.assertRaises(RuntimeError) as ctx:
                br._verify_submodules(lock, Path("/fake"))
            self.assertIn("submodule verification failed", str(ctx.exception))


class CloneFaithfulnessTests(unittest.TestCase):
    """The source checkout must be byte-faithful to the pinned upstream tree.

    Git for Windows defaults to core.autocrlf=true, and ORT's .gitattributes
    (`*.h text`) then rewrites the C API headers to CRLF on checkout. The
    packaged headers are byte-compared against the upstream blobs by
    verify_runtime_package.py, so a CRLF checkout fails verification on
    Windows runners (run 40189020525)."""

    def _clone_commands(self, existing: bool) -> list[list[str]]:
        source_dir = Path("/fake/ort/source")
        lock = {"upstream": {"repo": "microsoft/onnxruntime", "commit_sha": "a" * 40},
                "submodules": {}}
        commands: list[list[str]] = []

        def fake_run(cmd, *, cwd=None, env=None):
            commands.append(list(cmd))

        with mock.patch.object(Path, "exists", return_value=existing), \
             mock.patch.object(Path, "is_dir", return_value=existing), \
             mock.patch.object(Path, "mkdir"), \
             mock.patch.object(br, "_run", side_effect=fake_run), \
             mock.patch.object(br, "_verify_submodules"):
            br._clone_source(lock, source_dir)
        return commands

    def test_fresh_clone_pins_lf_line_endings(self):
        commands = self._clone_commands(existing=False)
        clone = commands[0]
        self.assertEqual(clone[:2], ["git", "clone"])
        self.assertIn("core.autocrlf=false", clone)
        self.assertIn("core.eol=lf", clone)

    def test_existing_checkout_pins_lf_line_endings(self):
        commands = self._clone_commands(existing=True)
        for cmd in commands:
            self.assertIn("core.autocrlf=false", cmd)
            self.assertIn("core.eol=lf", cmd)

    def test_submodule_update_pins_lf_line_endings(self):
        commands = self._clone_commands(existing=False)
        submodule_update = [c for c in commands if "submodule" in c]
        self.assertTrue(submodule_update)
        for cmd in submodule_update:
            self.assertIn("core.autocrlf=false", cmd)
            self.assertIn("core.eol=lf", cmd)


class ToolchainProbeTests(unittest.TestCase):
    def test_version_ge_is_reexported(self):
        self.assertIs(br._version_ge, rt._version_ge)
        self.assertTrue(br._version_ge("3.28.3", "3.28"))
        self.assertFalse(br._version_ge("3.27.9", "3.28"))

    def test_linux_toolchain_uses_linux_probes(self):
        calls: list[str] = []

        def probe(name):
            return lambda tc, errors: calls.append(name)

        with mock.patch.object(rt, "_check_python", probe("python")), \
             mock.patch.object(rt, "_check_cmake", probe("cmake")), \
             mock.patch.object(rt, "_check_xcode", probe("xcode")), \
             mock.patch.object(rt, "_check_gcc", probe("gcc")), \
             mock.patch.object(rt, "_check_windows_toolchain", probe("windows")):
            rt._assert_toolchain({"toolchain": {}}, "x86_64-unknown-linux-gnu")
        self.assertEqual(calls, ["python", "cmake", "gcc"])

    def test_darwin_toolchain_uses_xcode_probe(self):
        calls: list[str] = []

        def probe(name):
            return lambda tc, errors: calls.append(name)

        with mock.patch.object(rt, "_check_python", probe("python")), \
             mock.patch.object(rt, "_check_cmake", probe("cmake")), \
             mock.patch.object(rt, "_check_xcode", probe("xcode")), \
             mock.patch.object(rt, "_check_gcc", probe("gcc")), \
             mock.patch.object(rt, "_check_windows_toolchain", probe("windows")):
            rt._assert_toolchain({"toolchain": {}}, "aarch64-apple-darwin")
        self.assertEqual(calls, ["python", "cmake", "xcode"])

    def test_windows_toolchain_uses_windows_probe(self):
        calls: list[str] = []

        def probe(name):
            return lambda tc, errors: calls.append(name)

        with mock.patch.object(rt, "_check_python", probe("python")), \
             mock.patch.object(rt, "_check_cmake", probe("cmake")), \
             mock.patch.object(rt, "_check_xcode", probe("xcode")), \
             mock.patch.object(rt, "_check_gcc", probe("gcc")), \
             mock.patch.object(rt, "_check_windows_toolchain", probe("windows")):
            rt._assert_toolchain({"toolchain": {}}, "x86_64-pc-windows-msvc")
        self.assertEqual(calls, ["python", "cmake", "windows"])

    def test_check_gcc_reports_major_mismatch(self):
        errors: list[str] = []
        result = mock.MagicMock(returncode=0, stdout="gcc (Ubuntu 12.3.0) 12.3.0\n")
        with mock.patch.object(rt.subprocess, "run", return_value=result):
            rt._check_gcc({"gcc_version": "13"}, errors)
        self.assertEqual(errors, ["gcc major version: expected 13, got 12"])

    def test_check_cmake_reports_missing_binary(self):
        errors: list[str] = []
        with mock.patch.object(rt.subprocess, "run", side_effect=FileNotFoundError):
            rt._check_cmake({}, errors)
        self.assertEqual(errors, ["cmake: not found on PATH"])


class WindowsPatchToolchainTests(unittest.TestCase):
    """Windows targets require GNU patch >= 2.8 so FetchContent applies
    cmake/patches/onnx/onnx.patch without hunk failures on scoped_resource.h."""

    def test_find_windows_patch_prefers_env_var(self):
        with mock.patch.dict(br.os.environ, {"PATCH_EXECUTABLE": r"D:\custom\patch.exe"}):
            self.assertEqual(br._find_windows_patch(), Path(r"D:\custom\patch.exe"))

    def test_find_windows_patch_never_falls_back_to_path(self):
        with mock.patch.dict(br.os.environ, {}, clear=True):
            with mock.patch.object(br.shutil, "which", return_value=r"C:\bin\patch.exe"):
                self.assertIsNone(br._find_windows_patch())

    def test_windows_toolchain_rejects_missing_patch(self):
        lock = {
            "toolchain": {
                "python_version": f"{sys.version_info.major}.{sys.version_info.minor}",
                "cmake_minimum_version": "3.28",
                "visual_studio_version": "2022",
                "patch_minimum_version": "2.8",
            }
        }
        with mock.patch.object(Path, "is_file", return_value=True):
            with mock.patch.object(rt.subprocess, "run", return_value=mock.MagicMock(returncode=0, stdout="17.10.0\n")):
                with mock.patch.object(rt, "_find_windows_patch", return_value=None):
                    with self.assertRaises(RuntimeError) as ctx:
                        br._assert_toolchain(lock, "x86_64-pc-windows-msvc")
                    self.assertIn("patch: not found", str(ctx.exception))

    def test_windows_toolchain_rejects_patch_below_floor(self):
        lock = {
            "toolchain": {
                "python_version": f"{sys.version_info.major}.{sys.version_info.minor}",
                "cmake_minimum_version": "3.28",
                "visual_studio_version": "2022",
                "patch_minimum_version": "2.8",
            }
        }
        fake_patch = Path(r"C:\fake\patch.exe")

        def fake_run(cmd, capture_output=True, text=True):
            m = mock.MagicMock()
            m.returncode = 0
            if "vswhere" in str(cmd[0]):
                m.stdout = "17.10.0\n"
            elif "cmake" in str(cmd[0]):
                m.stdout = "cmake version 3.28.3\n"
            else:
                m.stdout = "patch 2.7.6\nCopyright (C) 2018 Free Software Foundation, Inc.\n"
            return m

        with mock.patch.object(Path, "is_file", return_value=True):
            with mock.patch.object(rt.subprocess, "run", side_effect=fake_run):
                with mock.patch.object(rt, "_find_windows_patch", return_value=fake_patch):
                    with self.assertRaises(RuntimeError) as ctx:
                        br._assert_toolchain(lock, "x86_64-pc-windows-msvc")
                    self.assertIn("patch version: expected >= 2.8, got 2.7.6", str(ctx.exception))

    def test_windows_toolchain_accepts_patch_ge_2_8(self):
        lock = {
            "toolchain": {
                "python_version": f"{sys.version_info.major}.{sys.version_info.minor}",
                "cmake_minimum_version": "3.28",
                "visual_studio_version": "2022",
                "patch_minimum_version": "2.8",
            }
        }
        fake_patch = Path(r"C:\msys64\usr\bin\patch.exe")

        def fake_run(cmd, capture_output=True, text=True):
            m = mock.MagicMock()
            m.returncode = 0
            if "vswhere" in str(cmd[0]):
                m.stdout = "17.10.0\n"
            elif "cmake" in str(cmd[0]):
                m.stdout = "cmake version 3.28.3\n"
            else:
                m.stdout = "GNU patch 2.8\nCopyright (C) 2024 Free Software Foundation, Inc.\n"
            return m

        with mock.patch.object(Path, "is_file", return_value=True):
            with mock.patch.object(rt.subprocess, "run", side_effect=fake_run):
                with mock.patch.object(rt, "_find_windows_patch", return_value=fake_patch):
                    # Should not raise
                    br._assert_toolchain(lock, "x86_64-pc-windows-msvc")

    def test_windows_build_target_injects_patch_executable(self):
        lock = {
            "upstream": {"commit_sha": "a" * 40, "tag": "v1.27.1", "repo": "microsoft/onnxruntime"},
            "submodules": {},
            "targets": {"x86_64-pc-windows-msvc": {"cmake_args": ["-DTEST=ON"]}},
            "toolchain": {"python_version": "3.11", "cmake_minimum_version": "3.28",
                          "visual_studio_version": "2022", "patch_minimum_version": "2.8"},
        }
        captured_cmds: list[list[str]] = []
        with mock.patch.object(br, "_assert_toolchain"):
            with mock.patch.object(br.ort_api_version, "parse_ort_api_version", return_value=27):
                with mock.patch.object(br, "_get_submodule_state", return_value={}):
                    with mock.patch.object(br.os, "cpu_count", return_value=2):
                        with mock.patch.object(br, "_find_windows_patch", return_value=Path("C:/msys64/usr/bin/patch.exe")):
                            with mock.patch.object(br, "_run", side_effect=lambda cmd, **kw: captured_cmds.append(cmd)):
                                with tempfile.TemporaryDirectory() as td:
                                    source_dir = Path(td) / "source"
                                    (source_dir / "cmake").mkdir(parents=True)
                                    build_dir = Path(td) / "build"
                                    meta = br._build_target(lock, "x86_64-pc-windows-msvc", source_dir, build_dir)
        self.assertIn("-DPatch_EXECUTABLE=C:/msys64/usr/bin/patch.exe", meta["cmake_args"])
        configure_cmd = captured_cmds[0]
        self.assertIn("-DPatch_EXECUTABLE=C:/msys64/usr/bin/patch.exe", configure_cmd)


if __name__ == "__main__":
    unittest.main()


class IntelCarryForwardTests(unittest.TestCase):
    def test_carry_forward_rejected_for_non_intel_target(self):
        with mock.patch.object(sys, "argv", [
            "build_runtime.py", "--target", "x86_64-unknown-linux-gnu", "--allow-carry-forward",
        ]):
            with redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    br.main()
        self.assertEqual(ctx.exception.code, 2)

    def test_carry_forward_used_when_upstream_clone_unavailable(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            status_path = root / "intel-status.json"
            fake_status = {
                "target": "x86_64-apple-darwin",
                "mode": "carried-forward",
                "carried_tag": "v1.32.0",
                "carried_from_release": "2026-11-25-001",
                "archive": str(root / "intel.tar.gz"),
                "archive_digest": "a" * 64,
            }
            with mock.patch.object(sys, "argv", [
                "build_runtime.py", "--target", "x86_64-apple-darwin", "--locked",
                "--allow-carry-forward", "--status-json", str(status_path),
            ]), mock.patch.object(br, "_load_lock", return_value={
                "upstream": {"commit_sha": "b" * 40, "tag": "v1.33.0", "repo": "microsoft/onnxruntime"},
                "submodules": {},
                "targets": {"x86_64-apple-darwin": {}},
            }), mock.patch.object(br, "_clone_source", side_effect=br.UpstreamUnavailableError("404")),                 mock.patch.object(br, "_carry_forward_intel_archive", return_value=fake_status),                 redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                code = br.main()
            self.assertEqual(code, 0)
            written = json.loads(status_path.read_text())
            self.assertEqual(written["mode"], "carried-forward")
            self.assertEqual(written["carried_tag"], "v1.32.0")

    def test_upstream_unavailable_fails_without_carry_forward_flag(self):
        with mock.patch.object(sys, "argv", [
            "build_runtime.py", "--target", "x86_64-apple-darwin", "--locked",
        ]), mock.patch.object(br, "_load_lock", return_value={
            "upstream": {"commit_sha": "b" * 40, "tag": "v1.33.0", "repo": "microsoft/onnxruntime"},
            "submodules": {},
            "targets": {"x86_64-apple-darwin": {}},
        }), mock.patch.object(br, "_clone_source", side_effect=br.UpstreamUnavailableError("404")),             redirect_stdout(io.StringIO()):
            with self.assertRaises(br.UpstreamUnavailableError):
                br.main()
