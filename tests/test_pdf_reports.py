"""Day 6 PDF report tests: clinician differential + patient summary.

No extra dependencies: PDF text is extracted by inflating content
streams with zlib (ReportLab compresses them), page count from the
page tree. Tamil/Hindi render as shaped images, so those tests assert
page count + successful generation rather than extracted text.
"""
import base64
import re
import sys
import zlib
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.services.pdf_report import (  # noqa: E402
    _simple_condition_key,
    generate_clinical_pdf,
    generate_patient_summary_pdf,
)

SURGWOUND = {
    "infection_risk": {"label": "low", "confidence": 0.8413, "calibrated": True,
                       "abstained": False, "status": "confident",
                       "top3": [{"label": "low", "confidence": 0.8413}]},
    "urgency": {"label": "yellow", "predicted_label": "green", "confidence": 0.9252,
                "displayed_urgency": "yellow", "source": "symptoms",
                "guidance": "Clinic visit within 48 hours.",
                "abstained": False, "status": "confident"},
    "healing_status": {"label": "healed", "confidence": 0.81, "abstained": False,
                       "status": "confident"},
    "differential": [
        {"condition": "Normal inflammatory healing response", "confidence": 0.6309,
         "supporting": ["infection_risk low 0.84"]},
        {"condition": "Delayed healing / dehiscence risk", "confidence": 0.2561,
         "supporting": ["healing_status not_healed 0.19"]},
        {"condition": "Signs consistent with surgical site infection", "confidence": 0.113,
         "supporting": ["erythema existent 0.21"]},
    ],
    "plain_language_summary": "Infection risk: low (84% calibrated confidence). "
                              "Urgency: yellow — Clinic visit within 48 hours.",
    "retake_issues": [{"code": "too_dark", "message": "A little dark.",
                       "severity": "warning"}],
    "trained_on": "SurgWound (480+69 images, CC-BY-SA 4.0)",
    "model_status": "loaded",
    "disclaimer": "Educational decision-support prototype, not a diagnosis.",
}

ATTRIBUTES = {
    "infection_risk": {"predicted": "low", "confidence": 0.8413,
                       "status": "confident", "abstained": False, "top3": []},
    "urgency": {"predicted": "green", "confidence": 0.9252,
                "status": "confident", "abstained": False, "top3": []},
    # Weak head claiming confident in stored data must still be
    # rendered low-reliability by the PDF layer.
    "exudate": {"predicted": "non_existent", "confidence": 0.97,
                "status": "confident", "abstained": False, "top3": []},
    "edema": {"predicted": "uncertain", "confidence": 0.41,
              "status": "uncertain", "abstained": True,
              "top3": [{"label": "non_existent", "confidence": 0.41}]},
}


def make_record(surgwound=True):
    return SimpleNamespace(
        record_uid="REC-TEST1234", photo_date="2026-12-27",
        analysis_status="analyzed", model_version="surgwound-v1",
        is_synthetic_checkpoint=False, is_ood=False,
        status_message="Analysis complete.", review_status="pending_review",
        clinician_notes="", original_file=None, overlay_file=None,
        gradcam_file=None, wound_pixel_area=12000, image_total_pixels=100000,
        wound_area_percentage=12.0, segmentation_confidence=0.88,
        quality_json={"quality_score": 0.82},
        attributes_json=ATTRIBUTES if surgwound else None,
        ood_details_json={"_surgwound": SURGWOUND} if surgwound else {},
        uncertainty_warnings_json=[],
    )


def pdf_text_and_pages(path: Path):
    data = path.read_bytes()
    pages = len(re.findall(rb"/Type\s*/Page[^s]", data))
    chunks = []
    for m in re.finditer(rb"stream\r?\n(.*?)endstream", data, re.S):
        blob = m.group(1).strip()
        try:  # ReportLab default: ASCII85 + Flate
            chunks.append(zlib.decompress(
                base64.a85decode(blob, adobe=True)).decode("latin-1"))
        except Exception:
            try:
                chunks.append(zlib.decompress(blob).decode("latin-1"))
            except Exception:
                continue
    raw = "\n".join(chunks)
    # ReportLab writes text as ( ... ) Tj with escaped parens.
    texts = re.findall(r"\((?:\\.|[^()\\])*\)\s*Tj", raw)
    text = " ".join(t[1:t.rindex(")")] for t in texts)
    text = text.replace("\\(", "(").replace("\\)", ")").replace("\\\\", "\\")
    return re.sub(r"\s+", " ", text), pages


def test_clinician_pdf_differential_urgency_honesty(tmp_path):
    out = tmp_path / "clinician.pdf"
    generate_clinical_pdf(out, "RPT-TEST", make_record(), None, None, None,
                          None, [make_record()], None, None, tmp_path)
    text, pages = pdf_text_and_pages(out)
    assert pages == 5
    assert "URGENCY: YELLOW" in text
    assert "symptom override" in text  # symptom-override source shown
    assert "Normal inflammatory healing response" in text
    assert "63.1%" in text  # calibrated differential %
    assert "Infection risk: low" in text and "84.1%" in text
    assert "686 real images" in text
    assert "decision-support, not diagnosis" in text
    assert "Image-quality score" in text and "0.82" in text
    assert "REC-TEST1234" in text  # QR caption / record id
    # Weak head never confident; abstained weak head labelled uncertain.
    assert "Low reliability" in text
    assert "Uncertain (low reliability)" in text


def test_clinician_pdf_legacy_record_graceful(tmp_path):
    out = tmp_path / "legacy.pdf"
    rec = make_record(surgwound=False)
    generate_clinical_pdf(out, "RPT-LEGACY", rec, None, None, None, None,
                          [rec], None, None, tmp_path)
    text, pages = pdf_text_and_pages(out)
    assert pages == 5
    assert "Differential unavailable" in text


def test_patient_summary_en_one_page(tmp_path):
    out = tmp_path / "patient_en.pdf"
    generate_patient_summary_pdf(out, "RPT-TEST", make_record(), language="en")
    text, pages = pdf_text_and_pages(out)
    assert pages == 1
    assert "YELLOW" in text and "48 hours" in text
    assert "Healing looks normal" in text and "63.1%" in text
    assert "Fever" in text  # red-flag checklist
    assert "Not a diagnosis" in text
    assert "686 real images" in text


@pytest.mark.parametrize("lang", ["ta", "hi"])
def test_patient_summary_ta_hi_one_page(tmp_path, lang):
    out = tmp_path / f"patient_{lang}.pdf"
    generate_patient_summary_pdf(out, "RPT-TEST", make_record(), language=lang)
    _text, pages = pdf_text_and_pages(out)
    assert pages == 1
    assert out.stat().st_size > 5000


def test_patient_summary_legacy_record(tmp_path):
    out = tmp_path / "patient_legacy.pdf"
    generate_patient_summary_pdf(out, "RPT-LEGACY", make_record(surgwound=False),
                                 language="en")
    text, pages = pdf_text_and_pages(out)
    assert pages == 1
    assert "older model" in text


def test_simple_condition_key_unknown_is_other_not_normal():
    # Known surgical differential conditions keep their keys.
    assert _simple_condition_key(
        "Signs consistent with surgical site infection") == "infection"
    assert _simple_condition_key(
        "Normal inflammatory healing response") == "normal"
    assert _simple_condition_key(
        "Delayed healing / dehiscence risk") == "delayed"
    # Unknown / future wound-type conditions must never read as normal.
    for unknown in ("Diabetic foot ulcer", "Venous leg ulcer", "Burn",
                    "Not a wound / skin condition", "", None):
        assert _simple_condition_key(unknown) == "other"


def test_patient_summary_unknown_condition_not_normal(tmp_path):
    import copy
    rec = make_record()
    rec.ood_details_json = {"_surgwound": copy.deepcopy(SURGWOUND)}
    rec.ood_details_json["_surgwound"]["differential"] = [
        {"condition": "Diabetic foot ulcer", "confidence": 0.61,
         "supporting": []},
    ]
    out = tmp_path / "patient_unknown.pdf"
    generate_patient_summary_pdf(out, "RPT-UNK", rec, language="en")
    text, pages = pdf_text_and_pages(out)
    assert pages == 1
    assert "Other / uncertain" in text
    assert "Healing looks normal" not in text
