from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy.orm import Session

from app.core.config import BASE_DIR, OUTPUTS_DIR
from app.models.db_models import (
    AuditLog,
    DoctorProfile,
    MonitoringRecord,
    PatientProfile,
    QuestionnaireResponse,
    User,
)
from app.security.auth import hash_password


def log_audit(db: Session, user_id: int | None, action: str, resource_type: str, resource_id: str = "", details: str = "") -> None:
    entry = AuditLog(
        user_id=user_id,
        action=action,
        resource_type=resource_type,
        resource_id=str(resource_id),
        details=details[:500],
    )
    db.add(entry)
    db.commit()


def seed_demo_data(db: Session, inference_engine=None) -> None:
    """Create safe academic demo accounts and 3 synthetic longitudinal verification records."""
    existing = db.query(User).filter(User.email == "patient.demo@woundai.edu").first()
    if existing:
        return

    # 1. Demo Doctor
    doc_user = User(
        email="doctor.demo@woundai.edu",
        full_name="Dr. Academic Reviewer (Demo)",
        hashed_password=hash_password("DoctorDemo@2026"),
        role="doctor",
        is_demo=True,
    )
    db.add(doc_user)
    db.flush()
    doc_profile = DoctorProfile(
        user_id=doc_user.id,
        specialty="Postoperative Wound Monitoring (Educational Demo)",
        hospital_name="Academic Research Medical Centre (Demo)",
        contact_email="doctor.demo@woundai.edu",
        contact_phone="Demo — Not for emergencies",
        license_note="Educational prototype account — not a licensed clinical portal.",
    )
    db.add(doc_profile)
    db.flush()

    # 2. Demo Admin
    admin_user = User(
        email="admin.demo@woundai.edu",
        full_name="Platform Administrator (Demo)",
        hashed_password=hash_password("AdminDemo@2026"),
        role="admin",
        is_demo=True,
    )
    db.add(admin_user)

    # 3. Demo Patient
    pt_user = User(
        email="patient.demo@woundai.edu",
        full_name="Demo Patient A",
        hashed_password=hash_password("PatientDemo@2026"),
        role="patient",
        is_demo=True,
    )
    db.add(pt_user)
    db.flush()
    pt_profile = PatientProfile(
        user_id=pt_user.id,
        patient_code="DEMO-PT-1001",
        surgery_type="Educational Synthetic Case (Non-Clinical)",
        surgery_date="2026-12-01",
        primary_wound_location="abdomen",
        assigned_doctor_id=doc_profile.id,
        consent_accepted=True,
        consent_accepted_at=datetime.now(timezone.utc),
    )
    db.add(pt_profile)
    db.flush()

    # Seed 3 dated synthetic images through the REAL PyTorch inference engine if loaded
    syn_dir = BASE_DIR / "datasets" / "raw" / "additional" / "synthetic_benchmark" / "images"
    sample_dates = [
        ("SYN-PT-002_day01.png", "2026-12-04"),
        ("SYN-PT-002_day05.png", "2026-12-08"),
        ("SYN-PT-002_day09.png", "2026-12-12"),
    ]
    if inference_engine is not None and inference_engine.is_loaded and syn_dir.exists():
        for fname, pdate in sample_dates:
            fpath = syn_dir / fname
            if not fpath.exists():
                continue
            uid = f"REC-{uuid.uuid4().hex[:10].upper()}"
            res = inference_engine.analyze_image(fpath.read_bytes(), OUTPUTS_DIR, record_prefix=uid)
            seg = res.get("segmentation") or {}
            arts = res.get("artifacts") or {}
            rec = MonitoringRecord(
                record_uid=uid,
                patient_id=pt_profile.id,
                photo_date=pdate,
                wound_location_note="abdomen (synthetic demo phantom)",
                analysis_status=res["status"],
                model_version=res["model_version"],
                is_synthetic_checkpoint=res["is_synthetic_checkpoint"],
                is_ood=res["is_ood"],
                status_message=res["message"],
                original_file=arts.get("original"),
                mask_file=arts.get("mask"),
                overlay_file=arts.get("overlay"),
                gradcam_file=arts.get("gradcam"),
                quality_json=res.get("quality"),
                wound_pixel_area=seg.get("wound_pixel_area"),
                image_total_pixels=seg.get("image_total_pixels"),
                wound_area_percentage=seg.get("wound_area_percentage"),
                segmentation_confidence=seg.get("segmentation_confidence"),
                attributes_json=res.get("attributes"),
                ood_details_json=res.get("ood_details"),
                uncertainty_warnings_json=res.get("uncertainty_warnings"),
                review_status="reviewed" if pdate == "2026-12-04" else "pending_review",
                clinician_notes="Initial synthetic verification baseline recorded." if pdate == "2026-12-04" else "",
            )
            db.add(rec)
            db.flush()
            if pdate == "2026-12-12":
                db.add(QuestionnaireResponse(
                    record_id=rec.id,
                    patient_id=pt_profile.id,
                    surgery_date="2026-12-01",
                    follow_up_date=pdate,
                    wound_location="abdomen",
                    discomfort_level=2,
                    changes_noticed="Demo synthetic monitoring sequence — no real symptoms.",
                    doctor_reviewed_already=True,
                    received_care_instructions=True,
                ))

    db.commit()
