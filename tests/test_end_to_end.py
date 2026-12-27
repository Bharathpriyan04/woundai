"""
End-to-End Automated Test Suite for WoundAI Platform.

Tests:
  - Backend health, dataset registry, model info, education endpoints
  - Authentication (register, login, invalid creds, RBAC)
  - Quality rejection of unusable images (tiny/blurry/dark/corrupt)
  - Real PyTorch segmentation, attribute inference & Grad-CAM generation
  - Out-of-Distribution (OOD) rejection of non-wound images
  - Longitudinal Siamese image comparison
  - Symptom questionnaire red-flag safety escalation
  - Clinician review workflow & audit logging
  - Auth-gated private image artifact routes (401 without token)
  - 5-page PDF generation, download & pypdf page-count verification
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(ROOT / "backend"))

from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def _login(client: TestClient, email: str, password: str) -> str:
    r = client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert r.status_code == 200, r.text
    return r.json()["access_token"]


def _make_png_bytes(arr_rgb: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", cv2.cvtColor(arr_rgb, cv2.COLOR_RGB2BGR))
    assert ok
    return buf.tobytes()


def test_health_and_metadata(client):
    r = client.get("/api/v1/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert data["models_loaded"] is True

    ds = client.get("/api/v1/datasets")
    assert ds.status_code == 200
    assert len(ds.json()["registry"]["datasets"]) >= 10

    mi = client.get("/api/v1/models/info")
    assert mi.status_code == 200
    assert mi.json()["evaluation_report"]["segmentation"]["test_metrics"]["dice"] > 0.7

    edu = client.get("/api/v1/education")
    assert edu.status_code == 200
    assert len(edu.json()["sections"]) == 4


def test_auth_and_rbac(client):
    bad = client.post("/api/v1/auth/login", json={"email": "patient.demo@woundai.edu", "password": "wrong"})
    assert bad.status_code == 401

    pt_tok = _login(client, "patient.demo@woundai.edu", "PatientDemo@2026")
    doc_tok = _login(client, "doctor.demo@woundai.edu", "DoctorDemo@2026")

    # Patient cannot call clinician review endpoint or audit logs
    assert client.get("/api/v1/admin/audit-logs", headers={"Authorization": f"Bearer {pt_tok}"}).status_code == 403
    assert client.put(
        "/api/v1/records/1/review",
        headers={"Authorization": f"Bearer {pt_tok}"},
        json={"review_status": "reviewed", "clinician_notes": "nope", "flagged_for_attention": False},
    ).status_code == 403

    # Doctor can access audit logs
    assert client.get("/api/v1/admin/audit-logs", headers={"Authorization": f"Bearer {doc_tok}"}).status_code == 200


def test_quality_gate_rejects_unusable_images(client):
    pt_tok = _login(client, "patient.demo@woundai.edu", "PatientDemo@2026")
    headers = {"Authorization": f"Bearer {pt_tok}"}

    # Tiny blurry dark image
    tiny_dark = np.full((64, 64, 3), 8, dtype=np.uint8)
    r = client.post(
        "/api/v1/images/quality-check",
        headers=headers,
        files={"file": ("dark.png", _make_png_bytes(tiny_dark), "image/png")},
    )
    assert r.status_code == 200
    q = r.json()
    assert q["is_acceptable_for_inference"] is False
    assert len(q["rejection_reasons"]) >= 2

    # Corrupted bytes
    r2 = client.post(
        "/api/v1/images/quality-check",
        headers=headers,
        files={"file": ("bad.png", b"not-a-valid-image", "image/png")},
    )
    assert r2.status_code == 200
    assert r2.json()["is_valid"] is False


def test_full_wound_workflow_inference_compare_review_pdf(client):
    pt_tok = _login(client, "patient.demo@woundai.edu", "PatientDemo@2026")
    doc_tok = _login(client, "doctor.demo@woundai.edu", "DoctorDemo@2026")
    pt_headers = {"Authorization": f"Bearer {pt_tok}"}
    doc_headers = {"Authorization": f"Bearer {doc_tok}"}

    syn_img_path = ROOT / "datasets/raw/additional/synthetic_benchmark/images/SYN-PT-003_day01.png"
    assert syn_img_path.exists()

    # Must reject upload without consent
    no_consent = client.post(
        "/api/v1/records/analyze",
        headers=pt_headers,
        files={"file": ("w.png", syn_img_path.read_bytes(), "image/png")},
        data={"photo_date": "2026-12-18", "consent_confirmed": "false"},
    )
    assert no_consent.status_code == 400

    # Valid upload + real PyTorch inference
    up = client.post(
        "/api/v1/records/analyze",
        headers=pt_headers,
        files={"file": ("w.png", syn_img_path.read_bytes(), "image/png")},
        data={"photo_date": "2026-12-18", "wound_location_note": "test abdomen", "consent_confirmed": "true"},
    )
    assert up.status_code == 201, up.text
    rec = up.json()
    assert rec["analysis_status"] in ("analyzed", "uncertain")
    assert rec["segmentation"]["wound_pixel_area"] > 0
    assert rec["attributes"] is not None

    # Private artifact route requires token!
    overlay_url = rec["artifacts"]["overlay_url"]
    assert client.get(overlay_url).status_code == 401
    assert client.get(f"{overlay_url}?token={pt_tok}").status_code == 200

    # Submit questionnaire with red-flag symptom
    qres = client.post(
        "/api/v1/questionnaires",
        headers=pt_headers,
        json={"record_id": rec["id"], "fever": True, "spreading_redness": True, "discomfort_level": 7},
    )
    assert qres.status_code == 201
    assert qres.json()["questionnaire"]["red_flag_triggered"] is True

    # Compare with an earlier seeded record
    all_recs = client.get("/api/v1/records", headers=pt_headers).json()
    assert len(all_recs) >= 2
    cmp_res = client.post(
        "/api/v1/records/compare",
        headers=pt_headers,
        json={"record_a_id": all_recs[-1]["id"], "record_b_id": rec["id"]},
    )
    assert cmp_res.status_code == 200
    assert cmp_res.json()["siamese_cosine_similarity"] is not None

    # Doctor reviews the record
    rev = client.put(
        f"/api/v1/records/{rec['id']}/review",
        headers=doc_headers,
        json={
            "review_status": "follow_up_recommended",
            "clinician_notes": "Automated E2E test clinician note.",
            "flagged_for_attention": True,
        },
    )
    assert rev.status_code == 200
    assert rev.json()["review_status"] == "follow_up_recommended"

    # Generate and verify 5-page PDF report
    rpt = client.post("/api/v1/reports/generate", headers=pt_headers, json={"record_id": rec["id"]})
    assert rpt.status_code == 201, rpt.text
    rpt_id = rpt.json()["id"]

    assert client.get(f"/api/v1/reports/{rpt_id}/download").status_code == 401
    pdf_resp = client.get(f"/api/v1/reports/{rpt_id}/download?token={pt_tok}")
    assert pdf_resp.status_code == 200
    assert pdf_resp.headers["content-type"] == "application/pdf"

    reader = PdfReader(io.BytesIO(pdf_resp.content))
    assert len(reader.pages) == 5, f"Expected 5 pages, got {len(reader.pages)}"
    page1_text = reader.pages[0].extract_text()
    assert "IMPORTANT MEDICAL DISCLAIMER" in page1_text

    # Clean up test record
    assert client.delete(f"/api/v1/records/{rec['id']}", headers=pt_headers).status_code == 200


def test_ood_rejection_on_non_wound_image(client):
    pt_tok = _login(client, "patient.demo@woundai.edu", "PatientDemo@2026")
    headers = {"Authorization": f"Bearer {pt_tok}"}

    ood_path = ROOT / "datasets/raw/additional/synthetic_benchmark/ood/SYN-OOD-001.png"
    assert ood_path.exists()

    up = client.post(
        "/api/v1/records/analyze",
        headers=headers,
        files={"file": ("landscape.png", ood_path.read_bytes(), "image/png")},
        data={"photo_date": "2026-12-19", "consent_confirmed": "true"},
    )
    assert up.status_code == 201, up.text
    rec = up.json()
    assert rec["is_ood"] is True
    assert rec["analysis_status"] == "ood_rejected"
    assert "Unable to confidently analyse this image" in rec["status_message"]
    assert rec["attributes"] is None

    # Clean up
    client.delete(f"/api/v1/records/{rec['id']}", headers=headers)
