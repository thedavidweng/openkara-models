"""Regression tests for native runtime workflow dependencies and cache provenance."""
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


def changed_paths_pattern(source: str) -> re.Pattern[str]:
    match = re.search(r"grep -Eq '([^']+)'", source)
    if not match:
        raise AssertionError("workflow has no changed-path predicate")
    return re.compile(match.group(1))


class WorkflowFiltersTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.official = workflow("official-runtime-smoke.yml")
        cls.intel = workflow("ort-build.yml")
        cls.lint = workflow("workflow-lint.yml")
        cls.mise = (ROOT / "mise.toml").read_text(encoding="utf-8")

    def test_policy_tests_run_on_existing_lint_job_and_local_gate(self) -> None:
        self.assertIn("runs-on: ubuntu-slim", self.lint)
        self.assertIn("run: python3 tests/test_workflow_filters.py", self.lint)
        self.assertIn("uses: jdx/arbitre@", self.lint)
        self.assertIn("mise run conventions", self.lint)
        self.assertIn("zizmor --no-online-audits", self.lint)
        self.assertIn("tests/test_workflow_filters.py -q", self.mise)

    def test_official_runtime_paths(self) -> None:
        pattern = changed_paths_pattern(self.official)
        for path in (
            ".github/workflows/official-runtime-smoke.yml",
            "ort/nuget-lock.json",
            "scripts/archive_utils.py",
            "scripts/native_harness.py",
            "scripts/runtime_toolchain.py",
            "scripts/verified_download.py",
            "catalog/releases/2026-07-25-005.json",
        ):
            with self.subTest(path=path):
                self.assertIsNotNone(pattern.search(path))
        for path in ("README.md", "docs/notes.md", "scripts/native_harness_extra.py",
                     "scripts/compare_runtimes.py", "scripts/native_harness.pyx",
                     "tests/test_unrelated.py", "tests/test_workflow_filters.py"):
            with self.subTest(path=path):
                self.assertIsNone(pattern.search(path))

    def test_intel_paths_and_push_scope(self) -> None:
        pattern = changed_paths_pattern(self.intel)
        exact_scripts = (
            "archive_utils", "build_runtime", "download_stable_model",
            "native_harness", "nuget_package", "ort_api_version",
            "run_native_smoke", "runtime_toolchain", "verified_download",
        )
        paths = ["scripts/" + name + ".py" for name in exact_scripts]
        paths.extend(("ort/smoke/CMakeLists.txt", "ort/source-lock.json",
                      "catalog/releases/2026-07-25-005.json"))
        for path in paths:
            with self.subTest(path=path):
                self.assertIsNotNone(pattern.search(path))
        for path in ("README.md", "docs/notes.md", "scripts/native_harness_extra.py",
                     "scripts/compare_runtimes.py", "scripts/native_harness.pyx",
                     "catalog/releases/unrelated.json", "catalog/releases/2026-07-25-005.json.bak"):
            with self.subTest(path=path):
                self.assertIsNone(pattern.search(path))
        push = self.intel.split("  push:\n", 1)[1].split("  workflow_call:\n", 1)[0]
        self.assertIn("- ort/smoke/**", push)
        self.assertIn("- catalog/releases/2026-07-25-005.json", push)
        for name in exact_scripts:
            self.assertIn("- scripts/" + name + ".py", push)
        self.assertNotIn("- scripts/**", push)

    def test_intel_cache_key_tracks_build_inputs_only(self) -> None:
        key = next(line for line in self.intel.splitlines() if "key: ort-intel-v2-" in line)
        args = re.search(r"hashFiles\((.*?)\)", key)
        self.assertIsNotNone(args)
        inputs = re.findall(r"'([^']+)'", args.group(1))
        expected = {
            "ort/source-lock.json", "scripts/archive_utils.py",
            "scripts/build_runtime.py", "scripts/nuget_package.py",
            "scripts/ort_api_version.py", "scripts/runtime_toolchain.py",
            "scripts/verified_download.py",
        }
        self.assertEqual(set(inputs), expected)
        self.assertEqual(len(inputs), len(expected))
        values = {path: path.encode() for path in expected}

        def synthetic_key() -> str:
            chunks = (hashlib.sha256(values[path]).digest() for path in sorted(inputs))
            return hashlib.sha256(b"".join(chunks)).hexdigest()

        original = synthetic_key()
        for path in sorted(expected):
            with self.subTest(path=path):
                values[path] += b" changed"
                self.assertNotEqual(synthetic_key(), original)
                values[path] = path.encode()
        values["scripts/native_harness.py"] = b"smoke-only change"
        self.assertEqual(synthetic_key(), original)

    def test_cache_save_requires_validated_main_source_build(self) -> None:
        marker = self.intel.index("- name: Cache validated source-built runtime")
        self.assertGreater(marker, self.intel.index("- name: Run full-window smoke under Rosetta"))
        save = self.intel[marker:].split("      - uses: actions/upload-artifact", 1)[0]
        condition = re.search(r"if: \$\{\{ (.*?) \}\}", save)
        self.assertIsNotNone(condition)
        self.assertEqual(
            condition.group(1),
            "github.event_name == 'push' && github.ref == 'refs/heads/main' "
            "&& steps.runtime-cache.outputs.cache-hit != 'true' "
            "&& steps.provenance.outputs.source_built == 'true'",
        )
        self.assertIn("uses: actions/cache/restore@", self.intel)
        self.assertIn("uses: actions/cache/save@", save)
        self.assertIn("steps.runtime-cache.outputs.cache-primary-key", save)
        for event, ref, hit, source_built, expected in (
            ("push", "refs/heads/main", False, True, True),
            ("push", "refs/heads/main", False, False, False),
            ("push", "refs/heads/main", True, True, False),
            ("pull_request", "refs/pull/1/merge", False, True, False),
            ("workflow_dispatch", "refs/heads/main", False, True, False),
            ("push", "refs/heads/feature", False, True, False),
        ):
            with self.subTest(event=event, ref=ref, hit=hit, source_built=source_built):
                actual = event == "push" and ref == "refs/heads/main" and not hit and source_built
                self.assertEqual(actual, expected)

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
        carried = {**status, "mode": "carried-forward", "requested_commit": "a" * 40}
        self.assertEqual(run(carried, report), "source_built=false\n")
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
    unittest.main()
