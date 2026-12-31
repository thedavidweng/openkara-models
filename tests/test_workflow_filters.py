"""Runs the provenance scripts of the Intel runtime workflow against good and bad inputs."""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import sys
import textwrap
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def workflow(name: str) -> str:
    return (ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8")


class WorkflowFiltersTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.intel = workflow("ort-build.yml")

    def test_provenance_and_smoke_fail_closed(self) -> None:
        part = self.intel.split("- name: Check runtime provenance and smoke report", 1)[1]
        match = re.search(r"python - <<'PY'\n(.*?)\n[ ]+PY", part, re.DOTALL)
        self.assertIsNotNone(match)
        script = compile(textwrap.dedent(match.group(1)), "intel_cache_eligibility", "exec")
        payload = b"runtime content"
        digest = hashlib.sha256(payload).hexdigest()
        status = {
            "target": "x86_64-apple-darwin", "mode": "source-built", "tag": "v1",
            "commit_sha": "a" * 40, "filename": "runtime.tar.gz",
            "byte_size": len(payload), "archive_digest": digest, "archive": "ort/packages/runtime.tar.gz",
        }
        report = {
            "schema_version": "openkara.native-smoke-report/v1",
            "target": "x86_64-apple-darwin", "requested_provider": "cpu",
            "provider_assignment": "cpu", "release_qualified": True,
            "runtime_archive": {"sha256": digest, "size": len(payload)},
            "runtime_digest": {"archive_name": "runtime.tar.gz"},
        }
        lock = {"upstream": {"commit_sha": "a" * 40}}

        class Capture(io.StringIO):
            def close(self) -> None:
                pass

        def run(candidate: dict | str | None, smoke: dict | str | None,
                actual_digest: str = digest) -> str:
            output = Capture()

            def read(path: Path, *args, **kwargs) -> str:
                if str(path) == "intel-status.json":
                    if candidate is None:
                        raise FileNotFoundError(str(path))
                    return candidate if isinstance(candidate, str) else json.dumps(candidate)
                if str(path) == "smoke-intel.json":
                    if smoke is None:
                        raise FileNotFoundError(str(path))
                    return smoke if isinstance(smoke, str) else json.dumps(smoke)
                if str(path) == "ort/source-lock.json":
                    return json.dumps(lock)
                raise FileNotFoundError(str(path))

            def op(path: Path, *args, **kwargs) -> Capture:
                self.assertEqual(str(path), "output")
                return output

            fake = types.SimpleNamespace(sha256_file=lambda _: actual_digest)
            with (patch.object(Path, "read_text", read),
                  patch.object(Path, "open", op),
                  patch.object(Path, "stat", lambda *args, **kwargs: types.SimpleNamespace(st_size=len(payload))),
                  patch.dict(os.environ, {"GITHUB_OUTPUT": "output"}),
                  patch.dict(sys.modules, {"archive_utils": fake}),
                  patch.object(sys, "path", list(sys.path))):
                exec(script, {})
            return output.getvalue()

        for missing_status, missing_report in ((None, report), (status, None)):
            with self.assertRaises(FileNotFoundError):
                run(missing_status, missing_report)
        for bad_status, bad_report in (("{", report), (status, "{")):
            with self.assertRaises(json.JSONDecodeError):
                run(bad_status, bad_report)
        self.assertEqual(run(status, report), "source_built=true\n")
        self.assertEqual(run(status, {**report, "release_qualified": False,
                                      "provider_assignment": ""}), "source_built=false\n")
        carried = {key: value for key, value in status.items() if key != "commit_sha"}
        carried.update(mode="carried-forward", requested_commit="a" * 40, carried_commit="b" * 40)
        self.assertEqual(run(carried, report), "source_built=false\n")
        with self.assertRaises(ValueError):
            run({**carried, "requested_commit": "b" * 40}, report)
        cached = {**status, "mode": "cached", "build_mode": "source-built"}
        self.assertEqual(run(cached, report), "source_built=false\n")
        for name, value in (("mode", "invalid"), ("target", "wrong"),
                            ("commit_sha", "b" * 40), ("byte_size", 999),
                            ("archive_digest", "0" * 64)):
            with self.subTest(status_field=name):
                with self.assertRaises((ValueError, KeyError)):
                    run({**status, name: value}, report)
        without_mode = {key: value for key, value in status.items() if key != "mode"}
        with self.assertRaises(ValueError):
            run(without_mode, report)
        for name, value in (("target", "wrong"), ("requested_provider", "webgpu"),
                            ("release_qualified", "true"),
                            ("provider_assignment", "webgpu"),
                            ("runtime_archive", {"sha256": digest, "size": 999}),
                            ("runtime_archive", {"sha256": "0" * 64, "size": len(payload)})):
            with self.subTest(report_field=name):
                with self.assertRaises((ValueError, KeyError)):
                    run(status, {**report, name: value})
        with self.assertRaises(ValueError):
            run(status, report, "0" * 64)

    def test_cached_status_preserves_verified_original_provenance(self) -> None:
        match = re.search(r'''python - "\$archive" <<'PY'\n(.*?)\n[ ]+PY''',
                          self.intel, re.DOTALL)
        self.assertIsNotNone(match)
        script = compile(textwrap.dedent(match.group(1)), "cached_intel_status", "exec")
        digest = "f" * 64
        status = {
            "target": "x86_64-apple-darwin", "mode": "source-built",
            "tag": "v1.2.3", "commit_sha": "a" * 40,
            "filename": "runtime.tar.gz", "byte_size": 42,
            "archive_digest": digest, "archive": "old/runtime.tar.gz",
        }
        lock = {"upstream": {"commit_sha": "a" * 40}}

        def run(candidate: dict, actual_digest: str = digest) -> dict:
            writes: list[str] = []

            def read(path: Path, *args, **kwargs) -> str:
                if str(path) == "intel-status.json":
                    return json.dumps(candidate)
                if str(path) == "ort/source-lock.json":
                    return json.dumps(lock)
                raise AssertionError(str(path))

            def write(path: Path, data: str, *args, **kwargs) -> int:
                self.assertEqual(str(path), "intel-status.json")
                writes.append(data)
                return len(data)

            fake = types.SimpleNamespace(sha256_file=lambda _: actual_digest)
            with (patch.object(Path, "read_text", read),
                  patch.object(Path, "write_text", write),
                  patch.object(Path, "stat", lambda *args, **kwargs: types.SimpleNamespace(st_size=42)),
                  patch.dict(sys.modules, {"archive_utils": fake}),
                  patch.object(sys, "argv", ["-", "ort/packages/runtime.tar.gz"]),
                  patch.object(sys, "path", list(sys.path))):
                exec(script, {})
            self.assertEqual(len(writes), 1)
            return json.loads(writes[0])

        result = run(status)
        self.assertEqual(result["mode"], "cached")
        self.assertEqual(result["build_mode"], "source-built")
        for name in ("tag", "commit_sha", "archive_digest", "byte_size", "target", "filename"):
            self.assertEqual(result[name], status[name])
        self.assertEqual(result["archive"], "ort/packages/runtime.tar.gz")
        for name, value in (("mode", "carried-forward"), ("commit_sha", "b" * 40),
                            ("target", "wrong"), ("filename", "wrong"), ("byte_size", 43)):
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    run({**status, name: value})
        with self.assertRaises(ValueError):
            run(status, "0" * 64)


if __name__ == "__main__":
    # The existing Ubuntu lint command runs both suites. Keep this hook
    # direct-only so local pytest/unittest discovery collects each file once.
    import test_build_runtime

    def load_tests(loader, tests, pattern):
        tests.addTests(loader.loadTestsFromModule(test_build_runtime))
        return tests

    unittest.main()
