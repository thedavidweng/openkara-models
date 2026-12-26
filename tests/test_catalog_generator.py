"""Tests for the immutable release-manifest generator (issue #18 PR 2)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT_DIR / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from validate_catalog import validate_document  # noqa: E402

SPEC = ROOT_DIR / "catalog" / "specs" / "2026-07-20-001.spec.json"
RELEASE = ROOT_DIR / "catalog" / "releases" / "2026-07-20-001.json"
POINTER = ROOT_DIR / "catalog" / "channels" / "stable.json"


def _load(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _run(args: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "generate_catalog_release.py"), *args],
        capture_output=True,
        text=True,
        cwd=str(ROOT_DIR),
        **kw,
    )


class GeneratedCatalogTests(unittest.TestCase):
    def test_generated_manifest_validates(self):
        self.assertTrue(validate_document(_load(RELEASE), schema="release").ok)

    def test_generated_pointer_validates(self):
        self.assertTrue(validate_document(_load(POINTER), schema="channel").ok)

    def test_generator_output_is_exactly_the_manifest(self):
        """The generator's only output is the immutable release manifest — no
        stable pointer and no ad hoc distribution file. Asserting the exact
        output set is the positive form of the old 'latest.json must stay
        deleted' guard: any unexpected side output fails."""
        with tempfile.TemporaryDirectory() as td:
            cat = Path(td) / "cat"
            r = _run(["--spec", str(SPEC), "--catalog-dir", str(cat)])
            self.assertEqual(r.returncode, 0, r.stderr)
            written = sorted(
                p.relative_to(cat).as_posix() for p in cat.rglob("*") if p.is_file()
            )
            self.assertEqual(written, ["releases/2026-07-20-001.json"])

    def test_pointer_references_manifest_digest(self):
        import hashlib

        pointer = _load(POINTER)
        # Dynamically resolve the manifest the pointer actually references,
        # so the test works across generation advances.
        release_id = pointer["release_id"]
        manifest_path = ROOT_DIR / "catalog" / "releases" / f"{release_id}.json"
        manifest_bytes = manifest_path.read_bytes()
        self.assertEqual(
            pointer["release_manifest_sha256"], hashlib.sha256(manifest_bytes).hexdigest()
        )
        self.assertEqual(pointer["release_manifest_size"], len(manifest_bytes))


class DeterminismTests(unittest.TestCase):
    def test_regenerating_in_temp_dir_is_byte_identical(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            r1 = _run(["--spec", str(SPEC), "--catalog-dir", str(tdp / "a")])
            r2 = _run(["--spec", str(SPEC), "--catalog-dir", str(tdp / "b")])
            self.assertEqual(r1.returncode, 0, r1.stderr)
            self.assertEqual(r2.returncode, 0, r2.stderr)
            self.assertEqual(
                (tdp / "a" / "releases" / "2026-07-20-001.json").read_bytes(),
                (tdp / "b" / "releases" / "2026-07-20-001.json").read_bytes(),
            )


class GuardTests(unittest.TestCase):
    def test_non_monotonic_generation_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            # Seed an existing release at generation 5.
            seed = _load(SPEC)
            seed["release_id"] = "2026-01-01-001"
            seed["generation"] = 5
            seed_path = tdp / "seed.spec.json"
            with seed_path.open("w") as fh:
                json.dump(seed, fh)
            r_seed = _run(
                ["--spec", str(seed_path), "--catalog-dir", str(tdp / "cat")]
            )
            self.assertEqual(r_seed.returncode, 0, r_seed.stderr)
            # Now try to generate generation 1 against that catalog dir.
            r_new = _run(
                ["--spec", str(SPEC), "--catalog-dir", str(tdp / "cat")]
            )
            self.assertNotEqual(r_new.returncode, 0, r_new.stderr or r_new.stdout)
            self.assertIn("generation", (r_new.stderr + r_new.stdout).lower())

    def test_invalid_spec_does_not_write_pointer(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            bad = _load(SPEC)
            bad["artifacts"]["models"][0]["model"]["compatible_runtime_ids"] = ["nope"]
            bad_path = tdp / "bad.spec.json"
            with bad_path.open("w") as fh:
                json.dump(bad, fh)
            r = _run(
                ["--spec", str(bad_path), "--catalog-dir", str(tdp / "cat")]
            )
            self.assertNotEqual(r.returncode, 0, r.stderr or r.stdout)
            # No pointer and no manifest should be left behind on failure.
            self.assertFalse((tdp / "cat" / "channels" / "stable.json").is_file())
            self.assertFalse((tdp / "cat" / "releases").is_dir() and any((tdp / "cat" / "releases").iterdir()))

    def test_mutating_existing_release_id_rejected(self):
        """Regenerating an existing release_id with different bytes must fail;
        --force must not bypass immutability for changed content."""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            # First, generate the canonical release into a temp catalog.
            r1 = _run(
                ["--spec", str(SPEC), "--catalog-dir", str(tdp / "cat")]
            )
            self.assertEqual(r1.returncode, 0, r1.stderr)
            original = (tdp / "cat" / "releases" / "2026-07-20-001.json").read_bytes()
            # Now build a spec that produces different bytes for the same id.
            mutated = _load(SPEC)
            mutated["notes"] = "mutated notes that change the manifest bytes"
            mutated_path = tdp / "mutated.spec.json"
            with mutated_path.open("w") as fh:
                json.dump(mutated, fh)
            # Without --force: must fail.
            r2 = _run(
                ["--spec", str(mutated_path), "--catalog-dir", str(tdp / "cat")]
            )
            self.assertNotEqual(r2.returncode, 0, r2.stderr or r2.stdout)
            self.assertIn("immutable_release_id", r2.stderr)
            # The committed manifest must be untouched.
            self.assertEqual(
                (tdp / "cat" / "releases" / "2026-07-20-001.json").read_bytes(),
                original,
            )
            # With --force: still rejected because bytes differ.
            r3 = _run(
                ["--spec", str(mutated_path), "--catalog-dir", str(tdp / "cat"),
                 "--force"]
            )
            self.assertNotEqual(r3.returncode, 0, r3.stderr or r3.stdout)
            self.assertIn("immutable_release_id", r3.stderr)

    def test_idempotent_regeneration_allowed(self):
        """Regenerating the same spec into a catalog that already contains the
        identical release must succeed (idempotent)."""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            r1 = _run(
                ["--spec", str(SPEC), "--catalog-dir", str(tdp / "cat")]
            )
            self.assertEqual(r1.returncode, 0, r1.stderr)
            before = (tdp / "cat" / "releases" / "2026-07-20-001.json").read_bytes()
            # Regenerate the same spec into the same catalog dir.
            r2 = _run(
                ["--spec", str(SPEC), "--catalog-dir", str(tdp / "cat")]
            )
            self.assertEqual(r2.returncode, 0, r2.stderr)
            after = (tdp / "cat" / "releases" / "2026-07-20-001.json").read_bytes()
            self.assertEqual(before, after)


class FreshnessTests(unittest.TestCase):
    def test_committed_catalog_matches_generator(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            r = _run(
                ["--spec", str(SPEC), "--catalog-dir", str(tdp / "cat")]
            )
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(
                (tdp / "cat" / "releases" / "2026-07-20-001.json").read_bytes(),
                RELEASE.read_bytes(),
            )
            # The generator writes exactly the release manifest and nothing
            # else — no stray side output document is ever produced.
            cat = tdp / "cat"
            written = sorted(
                p.relative_to(cat).as_posix() for p in cat.rglob("*") if p.is_file()
            )
            self.assertEqual(written, ["releases/2026-07-20-001.json"])

    def test_generator_does_not_advance_stable_pointer(self):
        """The generator must NOT write catalog/channels/stable.json. The stable
        pointer is advanced only by publish_catalog_release.py after every
        referenced asset is uploaded and SHA-256-verified (issue #18 PR 4
        atomicity contract)."""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            r = _run(
                ["--spec", str(SPEC), "--catalog-dir", str(tdp / "cat")]
            )
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertFalse(
                (tdp / "cat" / "channels" / "stable.json").is_file(),
                "generate_catalog_release.py must not advance the stable pointer; "
                "use publish_catalog_release.py --execute instead.",
            )


class CatalogIoTests(unittest.TestCase):
    def test_canonical_json_roundtrip_and_file_digest(self):
        import hashlib

        import catalog_io

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "doc.json"
            doc = {"z": "é", "a": [1, 2]}
            expected = (
                json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
            ).encode("utf-8")
            self.assertEqual(catalog_io.canonical_json_bytes(doc), expected)
            catalog_io.dump_json(path, doc)
            self.assertEqual(path.read_bytes(), expected)
            self.assertEqual(catalog_io.load_json(path), doc)

            binary = Path(td) / "asset.bin"
            payload = b"asset bytes" * 100
            binary.write_bytes(payload)
            self.assertEqual(
                catalog_io.sha256_file(binary),
                (len(payload), hashlib.sha256(payload).hexdigest()),
            )


if __name__ == "__main__":
    unittest.main()
