"""Remedies loader plumbing: graceful missing/invalid, gated selection.

No medical content is asserted here — entries are opaque fixtures.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.services import care_guidance  # noqa: E402


def _point_at(monkeypatch, path):
    monkeypatch.setattr(care_guidance, "_candidate_paths",
                        lambda: [Path(path)])
    return care_guidance.load_remedies(force=True)


def test_missing_remedies_file_is_graceful(tmp_path, monkeypatch):
    data = _point_at(monkeypatch, tmp_path / "remedies.json")
    assert data["status"] == "missing"
    assert data["entries"] == {}
    assert care_guidance.remedies_status() == "missing"
    assert care_guidance.select_remedies("diabetic_foot_ulcer",
                                         urgency="green") is None


def test_invalid_remedies_file_is_graceful(tmp_path, monkeypatch):
    bad = tmp_path / "remedies.json"
    bad.write_text("{not json", encoding="utf-8")
    data = _point_at(monkeypatch, bad)
    assert data["status"].startswith("invalid:")
    assert care_guidance.select_remedies("surgical", urgency="green") is None


def test_loaded_remedies_selection_and_gating(tmp_path, monkeypatch):
    good = tmp_path / "remedies.json"
    good.write_text(json.dumps({
        "content_version": "test-1",
        "status": "draft_for_clinician_review",
        "entries": {
            "diabetic_foot_ulcer": {
                "yellow": {"codes": ["fixture_dfu"]},
                "red": {"codes": ["fixture_dfu_red_gated"]},
                "unknown": {"codes": ["fixture_dfu"]},
            },
            "uncertain": {
                "green": {"codes": ["fixture_seek_care"]},
                "yellow": {"codes": ["fixture_seek_care"]},
                "red": {"codes": ["fixture_seek_care"]},
                "unknown": {"codes": ["fixture_seek_care"]},
            },
        },
    }), encoding="utf-8")
    data = _point_at(monkeypatch, good)
    assert data["status"] == "loaded" and data["version"] == "test-1"

    snap = care_guidance.select_remedies("diabetic_foot_ulcer",
                                         urgency="yellow")
    assert snap["condition_key"] == "diabetic_foot_ulcer"
    assert snap["gated_reason"] is None
    assert snap["entry"] == {"codes": ["fixture_dfu"]}

    # Safety gating: OOD / abstained / unknown type -> uncertain entry;
    # red keeps the type entry (content itself is seek-care gated).
    for kwargs in ({"urgency": "green", "is_ood": True},
                   {"urgency": "green", "abstained": True}):
        gated = care_guidance.select_remedies("diabetic_foot_ulcer", **kwargs)
        assert gated["condition_key"] == "uncertain"
        assert gated["gated_reason"]
    red = care_guidance.select_remedies("diabetic_foot_ulcer", urgency="red")
    assert red["condition_key"] == "diabetic_foot_ulcer"
    assert red["gated_reason"] == "urgency_red"
    assert red["entry"] == {"codes": ["fixture_dfu_red_gated"]}
    unknown = care_guidance.select_remedies("burn", urgency="green")
    assert unknown["condition_key"] == "uncertain"
    assert unknown["gated_reason"] == "unknown_wound_type"
    assert snap["content_status"] == "draft_for_clinician_review"
