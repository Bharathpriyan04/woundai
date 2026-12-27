"""Day 5 SurgWound integration tests (no checkpoint required except marked)."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deep_learning.inference.surgwound import (  # noqa: E402
    HEADS, SurgWoundModel, _head_result, compose_differential, retake_issues,
)


def test_retake_codes_dark_blocks():
    issues = retake_issues({"brightness_mean": 20, "blur_score": 100, "width": 800,
                            "height": 800, "rejection_reasons": [], "warnings": []})
    assert issues[0]["code"] == "too_dark" and issues[0]["severity"] == "blocking"


def test_retake_codes_blur_glare_far():
    issues = retake_issues({"brightness_mean": 250, "blur_score": 5, "width": 100,
                            "height": 100, "rejection_reasons": ["blurry", "overexposed"],
                            "warnings": []})
    codes = {i["code"] for i in issues}
    assert {"blurry", "glare", "too_far"} <= codes


def test_abstention_and_weak_head_labelling():
    weak = _head_result("exudate", np.array([0.9, 0.04, 0.02, 0.02, 0.01, 0.01]), 0.35)
    assert weak["status"] == "low_reliability" and not weak["abstained"]
    low = _head_result("infection_risk", np.array([0.4, 0.35, 0.25]), 0.65)
    assert low["abstained"] and low["label"] == "uncertain" and len(low["top3"]) == 3


def test_differential_shape():
    p = {h: {c: 1.0 / len(HEADS[h]) for c in HEADS[h]} for h in HEADS}
    diff = compose_differential(p)
    assert len(diff) == 3
    assert abs(sum(d["confidence"] for d in diff) - 1.0) < 0.01
    assert all(d["supporting"] for d in diff)


def test_missing_checkpoint_fallback(tmp_path, monkeypatch):
    monkeypatch.delenv("SURGWOUND_CHECKPOINT", raising=False)
    monkeypatch.delenv("SURGWOUND_MODEL_PATH", raising=False)
    model = SurgWoundModel(tmp_path)
    assert not model.available and model.status.startswith("missing_checkpoint")


@pytest.mark.skipif(not os.environ.get("SURGWOUND_CHECKPOINT"),
                    reason="set SURGWOUND_CHECKPOINT to run real-model test")
def test_real_checkpoint_predict_and_symptom_override():
    model = SurgWoundModel("/nonexistent")
    assert model.available
    rng = np.random.default_rng(1)
    rgb = rng.integers(90, 200, (480, 640, 3), dtype=np.uint8)
    result = model.predict(rgb, symptom_urgency="red")
    assert result["model_version"] == "surgwound-v1"
    assert result["urgency"]["displayed_urgency"] == "red"
    assert len(result["differential"]) == 3
    assert result["infection_risk"]["top3"]
