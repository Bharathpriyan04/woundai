"""Core-5 wound-type probe + remedies integration tests.

No checkpoint required: probe config / remedies content shipped in-repo,
suppression + gating logic, and typed PDF rendering are asserted here.
Real-image prediction is verified separately against the test split.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

from deep_learning.inference.engine import _attributes, _low_confidence  # noqa: E402
from deep_learning.inference.surgwound import WOUND_TYPE_CLASSES, _head_result  # noqa: E402
from app.services import care_guidance  # noqa: E402
from app.services.pdf_report import (  # noqa: E402
    generate_clinical_pdf, generate_patient_summary_pdf)
from test_pdf_reports import make_record, pdf_text_and_pages  # noqa: E402


def test_shipped_probe_config_shape():
    cfg = json.loads((ROOT / "trained_models" / "wound_type"
                      / "wound_type_probe_config.json").read_text(encoding="utf-8"))
    assert cfg["classes"] == WOUND_TYPE_CLASSES
    assert len(cfg["head"]["weight"]) == 6
    assert all(len(row) == 1280 for row in cfg["head"]["weight"])
    assert cfg["temperature"] == 0.835
    assert cfg["abstention_threshold"] == 0.60
    assert set(cfg["ood"]["centroids"]) == set(WOUND_TYPE_CLASSES)
    assert all(len(v) == 128 for v in cfg["ood"]["centroids"].values())
    assert cfg["low_reliability_classes"] == ["normal_no_wound"]
    assert cfg["metrics_summary"]["test_macro_f1"] == 0.8002


def test_wound_type_head_result_abstain_and_low_reliability():
    probs = np.array([0.05, 0.53, 0.2, 0.1, 0.07, 0.05])
    r = _head_result("wound_type", probs, 0.60, classes=WOUND_TYPE_CLASSES)
    assert r["abstained"] and r["label"] == "uncertain"
    assert r["predicted_label"] == "diabetic_foot_ulcer" and len(r["top3"]) == 3
    normal = np.array([0.05, 0.05, 0.05, 0.05, 0.72, 0.08])
    r2 = _head_result("wound_type", normal, 0.60, classes=WOUND_TYPE_CLASSES,
                      weak=True)
    assert not r2["abstained"] and r2["status"] == "low_reliability"
    assert r2["reliability"] == "low"


def _typed_surg(label="diabetic_foot_ulcer", abstained=False):
    wt = {"label": "uncertain" if abstained else label,
          "predicted_label": label, "confidence": 0.53 if abstained else 0.97,
          "abstained": abstained,
          "status": "uncertain" if abstained else "confident",
          "distribution": {label: 0.97},
          "top3": [{"label": label, "confidence": 0.97},
                   {"label": "venous_leg_ulcer", "confidence": 0.02}]}
    return {"wound_type": wt, "surgical_heads_applicable": False,
            "infection_risk": None,
            "urgency": {"label": "uncertain", "abstained": True,
                        "displayed_urgency": "uncertain", "source": "model",
                        "guidance": "See your clinician."},
            "heads": {"infection_risk": {"label": "low", "confidence": 0.9,
                                         "distribution": {}, "status": "confident",
                                         "abstained": False, "top3": []}}}


def test_suppression_attributes_and_status_logic():
    surg = _typed_surg()
    attrs = _attributes(surg)
    assert list(attrs) == ["wound_type"]  # surgical heads suppressed
    assert _low_confidence(surg, True) is False  # confident DFU -> analyzed
    assert _low_confidence(_typed_surg(abstained=True), False) is True


def test_shipped_remedies_gating():
    care_guidance.load_remedies(force=True)
    info = care_guidance.remedies_info()
    assert info["status"] == "loaded"
    assert info["content_status"] == "draft_for_clinician_review"
    assert info["review_flag"] is True
    snap = care_guidance.select_remedies("diabetic_foot_ulcer", urgency="unknown")
    assert snap["condition_key"] == "diabetic_foot_ulcer"
    assert snap["entry"]["food_habits"] and snap["entry"]["lifestyle"]
    red = care_guidance.select_remedies("diabetic_foot_ulcer", urgency="red")
    assert red["gated_reason"] == "urgency_red"
    assert red["entry"]["gated_seek_care_only"] is True
    assert not red["entry"]["food_habits"]
    for kwargs in ({"is_ood": True}, {"abstained": True}):
        gated = care_guidance.select_remedies("pressure_injury",
                                              urgency="green", **kwargs)
        assert gated["condition_key"] == "uncertain"
        assert gated["entry"]["gated_seek_care_only"] is True


def _typed_record():
    care_guidance.load_remedies(force=True)
    surg = _typed_surg()
    surg.update({
        "healing_status": None, "signs": None, "differential": [],
        "plain_language_summary": "Wound type: Diabetic foot ulcer (97%).",
        "remedies": care_guidance.select_remedies("diabetic_foot_ulcer",
                                                  urgency="unknown"),
        "suppression_reason": "non_surgical_type:diabetic_foot_ulcer",
    })
    rec = make_record()
    rec.model_version = "surgwound-v1+wound_type_probe_v1"
    rec.attributes_json = {"wound_type": {
        "predicted": "diabetic_foot_ulcer", "confidence": 0.97,
        "status": "confident", "abstained": False,
        "top3": surg["wound_type"]["top3"]}}
    rec.ood_details_json = {"_surgwound": surg}
    return rec


def test_clinician_pdf_typed_banner_remedies_five_pages(tmp_path):
    out = tmp_path / "clinician_typed.pdf"
    rec = _typed_record()
    generate_clinical_pdf(out, "RPT-TYPED", rec, None, None, None, None,
                          [rec], None, None, tmp_path)
    text, pages = pdf_text_and_pages(out)
    assert pages == 5
    assert "Diabetic foot ulcer" in text
    assert "not applicable" in text
    assert "Care Guidance" in text
    assert "Draft content pending clinician review" in text
    assert "source-held-out" in text


def test_patient_pdf_typed_one_page(tmp_path):
    out = tmp_path / "patient_typed.pdf"
    generate_patient_summary_pdf(out, "RPT-TYPED", _typed_record(),
                                 language="en")
    text, pages = pdf_text_and_pages(out)
    assert pages == 1
    assert "Diabetic foot ulcer" in text
    assert "Infection risk:" not in text  # surgical line suppressed
    assert "Daily care guidance" in text
