"""Tests for the dependency detection scripts."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))


def test_is_prerelease_filters_rc() -> None:
    import detect_ort_release as d
    assert d._is_prerelease("v1.28.0-rc1") is True
    assert d._is_prerelease("v1.28.0-alpha") is True
    assert d._is_prerelease("v1.28.0-beta1") is True
    assert d._is_prerelease("v1.28.0-preview") is True
    assert d._is_prerelease("v1.28.0-dev") is True
    assert d._is_prerelease("v1.28.0-pre") is True
    assert d._is_prerelease("v1.28.0-pre.1") is True
    assert d._is_prerelease("v2.0.0-alpha.2") is True


def test_is_prerelease_no_false_positives() -> None:
    """Tags containing prerelease markers as substrings of other words."""
    import detect_ort_release as d
    assert d._is_prerelease("v1.28.0-architecture") is False
    assert d._is_prerelease("v2.0.0-march") is False
    assert d._is_prerelease("v2.0.0-mrc") is False
    assert d._is_prerelease("v1.0.0-arch") is False


def test_is_prerelease_passes_stable() -> None:
    import detect_ort_release as d
    assert d._is_prerelease("v1.27.1") is False
    assert d._is_prerelease("v1.28.0") is False


def test_compare_with_lock_no_update() -> None:
    import detect_ort_release as d
    latest = {"tag": "v1.27.1", "commit_sha": "abc123"}
    lock = {"upstream": {"tag": "v1.27.1", "commit_sha": "abc123"}}
    c = d.compare_with_lock(latest, lock)
    assert c["update_available"] is False


def test_compare_with_lock_tag_update() -> None:
    import detect_ort_release as d
    latest = {"tag": "v1.28.0", "commit_sha": "def456"}
    lock = {"upstream": {"tag": "v1.27.1", "commit_sha": "abc123"}}
    c = d.compare_with_lock(latest, lock)
    assert c["update_available"] is True
    assert c["latest_tag"] == "v1.28.0"


def test_compare_with_lock_commit_update() -> None:
    """Same tag but different commit SHA (force-push or rebase)."""
    import detect_ort_release as d
    latest = {"tag": "v1.27.1", "commit_sha": "new789"}
    lock = {"upstream": {"tag": "v1.27.1", "commit_sha": "abc123"}}
    c = d.compare_with_lock(latest, lock)
    assert c["update_available"] is True


def test_compare_with_lock_older_latest_is_not_update() -> None:
    """Issue #151: a later-published older tag must not flag the lock stale."""
    import detect_ort_release as d
    latest = {"tag": "v1.30.1", "commit_sha": "older1"}
    lock = {"upstream": {"tag": "v1.31.1", "commit_sha": "abc123"}}
    c = d.compare_with_lock(latest, lock)
    assert c["update_available"] is False


def test_compare_with_lock_semver_not_lexicographic() -> None:
    import detect_ort_release as d
    latest = {"tag": "v1.100.0", "commit_sha": "def456"}
    lock = {"upstream": {"tag": "v1.31.1", "commit_sha": "abc123"}}
    assert d.compare_with_lock(latest, lock)["update_available"] is True


def _rel(tag: str, published_at: str, prerelease: bool = False) -> dict:
    return {"tag_name": tag, "prerelease": prerelease, "published_at": published_at}


# Real publish order from microsoft/onnxruntime on 2026-11-09: v1.30.1 was
# published after v1.31.1, and plugin tags are interleaved.
_RELEASES_151 = [
    _rel("v1.30.1", "2026-10-29T22:01:54Z"),
    _rel("plugin-ep-webgpu/v0.5.0", "2026-10-29T21:30:05Z"),
    _rel("v1.31.1", "2026-10-26T19:29:51Z"),
    _rel("v1.31.0", "2026-10-09T04:51:32Z"),
    _rel("plugin-ep-cuda/v0.3.0", "2026-10-09T00:49:01Z"),
    _rel("v1.28.3", "2026-10-02T20:48:43Z"),
    _rel("v1.30.0", "2026-09-10T16:55:55Z"),
]


def test_select_latest_stable_uses_semver_not_publish_order() -> None:
    import detect_ort_release as d
    assert d.select_latest_stable(_RELEASES_151)["tag_name"] == "v1.31.1"


def test_select_latest_stable_ignores_prereleases() -> None:
    import detect_ort_release as d
    releases = [
        _rel("v1.32.0-rc1", "2026-11-05T00:00:00Z"),
        _rel("v1.32.0", "2026-11-04T00:00:00Z", prerelease=True),
        *_RELEASES_151,
    ]
    assert d.select_latest_stable(releases)["tag_name"] == "v1.31.1"


def test_select_latest_stable_no_stable_raises() -> None:
    import pytest
    import detect_ort_release as d
    with pytest.raises(RuntimeError):
        d.select_latest_stable([_rel("v1.32.0-rc1", "x"), _rel("plugin-ep-cuda/v0.3.0", "x")])


def _detect_with(monkeypatch, releases: list) -> dict:
    """Serve ``releases`` as the nuget.org version list (no plugin tags there)."""
    import detect_ort_release as d
    versions = [
        r["tag_name"].removeprefix("v") + ("-pre" if r["prerelease"] else "")
        for r in releases if "/" not in r["tag_name"]
    ]
    monkeypatch.setattr(d, "_nuget_versions", lambda: versions)
    monkeypatch.setattr(d, "_nuspec_commit", lambda version: f"sha-v{version}")
    return d.detect_latest_stable()


def test_nuget_prerelease_versions_are_ignored(monkeypatch) -> None:
    import detect_ort_release as d
    monkeypatch.setattr(d, "_nuget_versions", lambda: ["1.31.1", "1.33.0-rc.1", "1.32.0", "1.28.0-dev-20260101"])
    monkeypatch.setattr(d, "_nuspec_commit", lambda version: "a" * 40)
    latest = d.detect_latest_stable()
    assert latest["tag"] == "v1.32.0"
    assert latest["release_url"] == "https://www.nuget.org/packages/Microsoft.ML.OnnxRuntime/1.32.0"


def test_nuspec_commit_reads_repository_element(monkeypatch) -> None:
    import pytest
    import detect_ort_release as d
    commit = "fab30a46491a40f5e4c968b80e8a59acbbb91b53"
    nuspec = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<package xmlns="http://schemas.microsoft.com/packaging/2013/05/nuspec.xsd"><metadata>'
        f'<repository type="git" url="https://github.com/Microsoft/onnxruntime.git" commit="{commit}" />'
        '</metadata></package>'
    ).encode()
    monkeypatch.setattr(d, "_http_get", lambda url: nuspec)
    assert d._nuspec_commit("1.32.0") == commit
    monkeypatch.setattr(d, "_http_get", lambda url: nuspec.replace(commit.encode(), b"main"))
    with pytest.raises(RuntimeError):
        d._nuspec_commit("1.32.0")


def test_issue_151_lock_v1_31_1_is_up_to_date(monkeypatch) -> None:
    import detect_ort_release as d
    latest = _detect_with(monkeypatch, _RELEASES_151)
    assert latest["tag"] == "v1.31.1"
    lock = {"upstream": {"tag": "v1.31.1", "commit_sha": "sha-v1.31.1"}}
    c = d.compare_with_lock(latest, lock)
    assert c["update_available"] is False
    assert c["latest_tag"] == "v1.31.1"


def test_newer_stable_still_reports_update(monkeypatch) -> None:
    import detect_ort_release as d
    releases = [
        _rel("v1.30.2", "2026-11-08T00:00:00Z"),
        _rel("v1.33.0-rc1", "2026-11-07T00:00:00Z"),
        _rel("v1.32.0", "2026-11-06T00:00:00Z"),
        *_RELEASES_151,
    ]
    latest = _detect_with(monkeypatch, releases)
    assert latest["tag"] == "v1.32.0"
    lock = {"upstream": {"tag": "v1.31.1", "commit_sha": "sha-v1.31.1"}}
    c = d.compare_with_lock(latest, lock)
    assert c["update_available"] is True
    assert c["latest_tag"] == "v1.32.0"


def test_detect_ort_release_help() -> None:
    r = subprocess.run(
        [sys.executable, str(SCRIPTS / "detect_ort_release.py"), "--help"],
        capture_output=True, text=True,
    )
    assert r.returncode == 0
    assert "--json" in r.stdout


def test_detect_model_weight_revision_help() -> None:
    r = subprocess.run(
        [sys.executable, str(SCRIPTS / "detect_model_weight_revision.py"), "--help"],
        capture_output=True, text=True,
    )
    assert r.returncode == 0
    assert "--model" in r.stdout


def test_detect_model_weight_revision_unknown_model() -> None:
    r = subprocess.run(
        [sys.executable, str(SCRIPTS / "detect_model_weight_revision.py"),
         "--model", "nonexistent"],
        capture_output=True, text=True,
    )
    # argparse choices should reject it.
    assert r.returncode != 0


def test_hf_models_mapping() -> None:
    import detect_model_weight_revision as d
    assert "htdemucs" in d.HF_MODELS
    assert "htdemucs_ft" in d.HF_MODELS
    assert d.HF_MODELS["htdemucs"] == "adefossez/HTDemucs"
    assert d.HF_MODELS["htdemucs_ft"] == "adefossez/HTDemucs-ft"


# ---------------------------------------------------------------------------
# Model source lock (models/source-lock.json, issue #20)
# ---------------------------------------------------------------------------

MODEL_LOCK_PATH = ROOT / "models" / "source-lock.json"


def _load_model_lock() -> dict:
    return json.loads(MODEL_LOCK_PATH.read_text(encoding="utf-8"))


def test_model_lock_exists() -> None:
    assert MODEL_LOCK_PATH.is_file(), "models/source-lock.json must exist"


def test_model_lock_version_and_models() -> None:
    lock = _load_model_lock()
    assert lock["lock_version"] == "openkara.model-source-lock/v1"
    assert set(lock["models"].keys()) == {"htdemucs", "htdemucs_ft"}


def test_model_lock_repos_match_detector_mapping() -> None:
    """The lock's weights repos and the detector's HF mapping must agree —
    one weights authority per model."""
    import detect_model_weight_revision as d
    lock = _load_model_lock()
    for name, entry in lock["models"].items():
        assert entry["weights"]["repo"] == d.HF_MODELS[name]


def test_model_lock_commit_shas_are_40_hex() -> None:
    lock = _load_model_lock()
    for name, entry in lock["models"].items():
        sha = entry["weights"]["commit_sha"]
        assert len(sha) == 40, name
        int(sha, 16)


def test_validate_model_source_lock_passes() -> None:
    r = subprocess.run(
        [sys.executable, str(SCRIPTS / "validate_model_source_lock.py")],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    assert r.returncode == 0, r.stderr


def test_validate_model_lock_rejects_timestamp_state() -> None:
    import validate_model_source_lock as v
    lock = _load_model_lock()
    lock["models"]["htdemucs"]["weights"]["last_modified"] = "2026-07-11T13:51:42Z"
    errors = v.validate_model_lock(lock)
    assert any("timestamp state is forbidden" in e for e in errors)


def test_validate_model_lock_rejects_catalog_field_duplication() -> None:
    import validate_model_source_lock as v
    lock = _load_model_lock()
    lock["models"]["htdemucs"]["weights"]["sha256"] = "0" * 64
    errors = v.validate_model_lock(lock)
    assert any("catalog-owned artifact field" in e for e in errors)


def test_validate_model_lock_rejects_missing_model() -> None:
    import validate_model_source_lock as v
    lock = _load_model_lock()
    del lock["models"]["htdemucs_ft"]
    errors = v.validate_model_lock(lock)
    assert any("missing models" in e for e in errors)


def test_validate_model_lock_rejects_bad_sha() -> None:
    import validate_model_source_lock as v
    lock = _load_model_lock()
    lock["models"]["htdemucs"]["weights"]["commit_sha"] = "not-a-sha"
    errors = v.validate_model_lock(lock)
    assert any("commit_sha" in e for e in errors)


def test_validate_model_lock_requires_spectral_core_authority() -> None:
    import validate_model_source_lock as v
    lock = _load_model_lock()
    del lock["models"]["htdemucs"]["spectral_core"]
    errors = v.validate_model_lock(lock)
    assert any("spectral_core missing" in e for e in errors)


def test_validate_model_lock_pins_spectral_contract_version() -> None:
    import validate_model_source_lock as v
    lock = _load_model_lock()
    lock["models"]["htdemucs"]["spectral_core"]["contract"] = (
        "openkara.spectral-contract/v2"
    )
    errors = v.validate_model_lock(lock)
    assert any("spectral_core.contract" in e for e in errors)


def test_validate_model_lock_requires_spectral_sole_artifact_authority() -> None:
    """The top-level artifact_id must name the spectral-core artifact; the
    retired waveform artifact is no longer the entry's identity."""
    import validate_model_source_lock as v
    lock = _load_model_lock()
    for name, entry in lock["models"].items():
        assert entry["artifact_id"] == entry["spectral_core"]["artifact_id"], name
    lock["models"]["htdemucs"]["artifact_id"] = "htdemucs.balanced.fp32.onnx"
    errors = v.validate_model_lock(lock)
    assert any("sole artifact authority" in e for e in errors)


def test_detector_resolves_per_model_lock_entry() -> None:
    """The detector must compare against the per-model entry of the v1 lock."""
    import detect_model_weight_revision  # noqa: F401 — importability
    lock = _load_model_lock()
    for name in ("htdemucs", "htdemucs_ft"):
        entry = lock["models"][name]
        assert entry["weights"]["commit_sha"], name


def test_detect_plugin_release_ignores_prereleases_and_yanked() -> None:
    from unittest.mock import patch
    import detect_plugin_release as dp

    lock = {
        "package": {"name": "onnxruntime-ep-webgpu", "version": "0.5.0"},
        "targets": {
            "aarch64-apple-darwin": {"wheel_tag": "py3-none-macosx_14_0_universal2"},
            "x86_64-pc-windows-msvc": {"wheel_tag": "py3-none-win_amd64"},
        },
    }
    def _f(ver: str, tag: str, yanked: bool = False) -> dict:
        fn = f"onnxruntime_ep_webgpu-{ver}-{tag}.whl"
        return {
            "filename": fn,
            "packagetype": "bdist_wheel",
            "url": f"https://files.pythonhosted.org/packages/ab/cd/{'0' * 60}/{fn}",
            "size": 123,
            "digests": {"sha256": "a" * 64},
            "yanked": yanked,
        }

    pypi = {
        "releases": {
            "0.5.0": [_f("0.5.0", "py3-none-macosx_14_0_universal2"), _f("0.5.0", "py3-none-win_amd64")],
            "0.6.0": [_f("0.6.0", "py3-none-macosx_14_0_universal2"), _f("0.6.0", "py3-none-win_amd64")],
            "0.7.0a1": [_f("0.7.0a1", "py3-none-macosx_14_0_universal2"), _f("0.7.0a1", "py3-none-win_amd64")],
            "0.8.0": [_f("0.8.0", "py3-none-macosx_14_0_universal2", yanked=True), _f("0.8.0", "py3-none-win_amd64")],
            "0.9.0": [_f("0.9.0", "py3-none-macosx_14_0_universal2")],
        }
    }
    with patch.object(dp.plugin_package, "fetch_pypi_json", return_value=pypi):
        latest = dp.detect_latest_stable(lock)
    assert latest["version"] == "0.6.0"
    cmp = dp.compare_with_lock(latest, lock)
    assert cmp["update_available"] is True


def test_dep_release_common_semver_helpers() -> None:
    import dep_release_common as common

    assert common.parse_stable_semver("v1.31.1") == (1, 31, 1)
    assert common.parse_stable_semver("1.100.0") == (1, 100, 0)
    assert common.parse_stable_semver("plugin-ep-cuda/v0.3.0") is None
    assert common.is_prerelease_tag("v1.32.0-rc1") is True
    assert common.is_prerelease_tag("v1.32.0-architecture") is False


def test_dep_release_common_semver_ordered_comparison() -> None:
    import dep_release_common as common

    assert common.compare_semver_ordered_lock("v1.100.0", "v1.31.1") is True
    assert common.compare_semver_ordered_lock("v1.30.1", "v1.31.1") is False
    assert common.compare_semver_ordered_lock("v1.31.1", "v1.31.1") is False
    assert common.compare_semver_ordered_lock(
        "v1.31.1", "v1.31.1", equal_version_changed=True
    ) is True
    assert common.compare_semver_ordered_lock("other", "v1.31.1") is True


def test_dep_release_common_renders_candidate_summary() -> None:
    import dep_release_common as common

    summary = common.generate_candidate_summary({
        "type": "model",
        "model": "htdemucs",
        "old_commit": "abc123",
        "new_commit": "def456",
    })
    assert summary.startswith("## Dependency update candidate")
    assert "Model-weight revision update" in summary


def test_dep_detection_watches_shared_release_helper() -> None:
    workflow = (ROOT / ".github/workflows/dep-detection.yml").read_text()
    assert "dep_release_common" in workflow
    assert "compileall -q scripts/dep_release_common.py" in workflow
