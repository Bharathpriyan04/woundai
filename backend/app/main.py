"""
FastAPI Backend — Deep Learning-Based Intelligent Surgical Wound Monitoring System.

Security highlights:
  - JWT auth with bcrypt password hashing and role-based access control
  - Strict EXIF stripping and file-type/size validation
  - NO public URLs for uploaded patient images (artifact downloads require auth + ownership)
  - Audit logging for sensitive actions
  - Zero fabricated clinical labels or medication prescriptions
"""

from __future__ import annotations

import json
import sys
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from sqlalchemy.orm import Session

# Ensure repository root is importable for `deep_learning`
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.core.config import (
    DATASETS_REGISTRY_PATH,
    OUTPUTS_DIR,
    PDFS_DIR,
    PREPROCESSING_REPORT_PATH,
    TRAINED_MODELS_DIR,
    settings,
)
from app.database.session import Base, SessionLocal, engine, get_db
from app.models.db_models import (
    AuditLog,
    DoctorProfile,
    GeneratedReport,
    MonitoringRecord,
    PatientProfile,
    QuestionnaireResponse,
    User,
)
from app.schemas.api_schemas import (
    CompareRequest,
    DoctorProfileUpdate,
    DoctorReviewUpdate,
    LoginRequest,
    PasswordResetRequest,
    PatientProfileUpdate,
    QuestionnaireCreate,
    RegisterRequest,
    ReportCreateRequest,
    TokenResponse,
)
from app.security.auth import (
    create_access_token,
    get_current_user,
    hash_password,
    require_roles,
    verify_password,
)
from app.services.pdf_report import (
    MANDATORY_DISCLAIMER,
    generate_clinical_pdf,
    generate_patient_summary_pdf,
)
from app.services.care_guidance import remedies_info, remedies_status, select_remedies
from app.services.seed import log_audit, seed_demo_data
from deep_learning.inference.engine import WoundInferenceEngine
from deep_learning.inference.surgwound import retake_issues
from deep_learning.preprocessing.image_quality import SUPPORTED_EXTENSIONS, assess_image_quality

ALLOWED_REVIEW_STATUSES = {
    "pending_review",
    "reviewed",
    "follow_up_recommended",
    "further_assessment_required",
    "closed_by_clinician",
}

# Single source for clinical payload keys persisted in
# ood_details_json["_surgwound"], serialized on records, and merged into
# the analyze response (zero-migration JSON snapshot).
CLINICAL_KEYS = ("infection_risk", "urgency", "healing_status", "signs",
                 "differential", "plain_language_summary", "retake_issues",
                 "trained_on", "model_status", "disclaimer", "wound_type",
                 "remedies", "surgical_heads_applicable",
                 "suppression_reason", "heads", "wound_type_status")


def _attach_remedies(result: Dict) -> Dict:
    """Snapshot safety-gated remedies into the analyze result.

    Bucket = displayed urgency (symptom-raised urgency drives it);
    abstained/uncertain urgency -> unknown. OOD / wound-type abstention /
    unknown type -> uncertain seek-care entry; red -> type's gated red
    entry. Content is static/versioned, never model-generated.
    """
    wt = result.get("wound_type") or {}
    urg = result.get("urgency") or {}
    displayed = (urg.get("displayed_urgency") or "").lower()
    bucket = displayed if displayed in ("green", "yellow", "red") else "unknown"
    result["remedies"] = select_remedies(
        wound_type=wt.get("label") if not wt.get("abstained") else None,
        urgency=bucket,
        is_ood=bool(result.get("is_ood")),
        abstained=bool(wt.get("abstained")) or not wt,
    )
    return result


inference_engine: Optional[WoundInferenceEngine] = None


def get_engine() -> WoundInferenceEngine:
    global inference_engine
    if inference_engine is None:
        inference_engine = WoundInferenceEngine(TRAINED_MODELS_DIR)
    return inference_engine


@asynccontextmanager
async def lifespan(_app: FastAPI):
    Base.metadata.create_all(bind=engine)
    eng = get_engine()
    if settings.DEMO_MODE:
        db = SessionLocal()
        try:
            seed_demo_data(db, inference_engine=eng)
        finally:
            db.close()
    yield


app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description=(
        "Educational research prototype for surgical wound segmentation, visual attribute analysis, "
        "longitudinal pixel-area comparison, Grad-CAM explainability, and clinician PDF reporting."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# -------------------- Serializers --------------------

def serialize_user(u: User) -> Dict:
    data: Dict = {
        "id": u.id,
        "email": u.email,
        "full_name": u.full_name,
        "role": u.role,
        "is_demo": u.is_demo,
        "preferred_language": u.preferred_language,
    }
    if u.patient_profile:
        doc_info = None
        if u.patient_profile.assigned_doctor:
            dp = u.patient_profile.assigned_doctor
            doc_info = {
                "id": dp.id,
                "name": dp.user.full_name if dp.user else "",
                "specialty": dp.specialty,
                "hospital_name": dp.hospital_name,
                "contact_email": dp.contact_email,
                "contact_phone": dp.contact_phone,
            }
        data["patient_profile"] = {
            "id": u.patient_profile.id,
            "patient_code": u.patient_profile.patient_code,
            "surgery_type": u.patient_profile.surgery_type,
            "surgery_date": u.patient_profile.surgery_date,
            "primary_wound_location": u.patient_profile.primary_wound_location,
            "consent_accepted": u.patient_profile.consent_accepted,
            "assigned_doctor": doc_info,
        }
    if u.doctor_profile:
        data["doctor_profile"] = {
            "id": u.doctor_profile.id,
            "specialty": u.doctor_profile.specialty,
            "hospital_name": u.doctor_profile.hospital_name,
            "contact_phone": u.doctor_profile.contact_phone,
            "contact_email": u.doctor_profile.contact_email,
            "license_note": u.doctor_profile.license_note,
        }
    return data


def serialize_questionnaire(q: QuestionnaireResponse | None) -> Optional[Dict]:
    if q is None:
        return None
    return {
        "id": q.id,
        "record_id": q.record_id,
        "surgery_date": q.surgery_date,
        "follow_up_date": q.follow_up_date,
        "wound_location": q.wound_location,
        "discomfort_level": q.discomfort_level,
        "changes_noticed": q.changes_noticed,
        "redness_noticed": q.redness_noticed,
        "discharge_noticed": q.discharge_noticed,
        "fever": q.fever,
        "increasing_pain": q.increasing_pain,
        "spreading_redness": q.spreading_redness,
        "increasing_swelling": q.increasing_swelling,
        "pus_discharge": q.pus_discharge,
        "unpleasant_odour": q.unpleasant_odour,
        "wound_opening": q.wound_opening,
        "significant_bleeding": q.significant_bleeding,
        "feeling_unwell": q.feeling_unwell,
        "doctor_reviewed_already": q.doctor_reviewed_already,
        "received_care_instructions": q.received_care_instructions,
        "red_flag_triggered": q.red_flag_triggered,
        "urgent_flag_triggered": q.urgent_flag_triggered,
        "created_at": q.created_at.isoformat() if q.created_at else None,
    }


def serialize_record(r: MonitoringRecord) -> Dict:
    api = settings.API_PREFIX
    return {
        "id": r.id,
        "record_uid": r.record_uid,
        "patient_id": r.patient_id,
        "patient_code": r.patient.patient_code if r.patient else "",
        "patient_name": r.patient.user.full_name if (r.patient and r.patient.user) else "",
        "photo_date": r.photo_date,
        "wound_location_note": r.wound_location_note,
        "analysis_status": r.analysis_status,
        "model_version": r.model_version,
        "is_synthetic_checkpoint": r.is_synthetic_checkpoint,
        "is_ood": r.is_ood,
        "status_message": r.status_message,
        "quality": r.quality_json,
        "segmentation": None
        if r.wound_pixel_area is None
        else {
            "wound_pixel_area": r.wound_pixel_area,
            "image_total_pixels": r.image_total_pixels,
            "wound_area_percentage": r.wound_area_percentage,
            "segmentation_confidence": r.segmentation_confidence,
            "calibration_note": "Pixel area is NOT physically calibrated (no ruler reference).",
        },
        "attributes": r.attributes_json,
        "ood_details": r.ood_details_json,
        "uncertainty_warnings": r.uncertainty_warnings_json or [],
        "artifacts": {
            "original_url": f"{api}/artifacts/{r.original_file}" if r.original_file else None,
            "mask_url": f"{api}/artifacts/{r.mask_file}" if r.mask_file else None,
            "overlay_url": f"{api}/artifacts/{r.overlay_file}" if r.overlay_file else None,
            "gradcam_url": f"{api}/artifacts/{r.gradcam_file}" if r.gradcam_file else None,
        },
        "review_status": r.review_status,
        "clinician_notes": r.clinician_notes,
        "reviewed_at": r.reviewed_at.isoformat() if r.reviewed_at else None,
        "flagged_for_attention": r.flagged_for_attention,
        **{k: ((r.ood_details_json or {}).get("_surgwound") or {}).get(k)
           for k in CLINICAL_KEYS},
        "questionnaire": serialize_questionnaire(r.questionnaire),
        "created_at": r.created_at.isoformat() if r.created_at else None,
    }


def _assert_record_access(record: MonitoringRecord, user: User) -> None:
    if user.role in ("doctor", "admin"):
        return
    if user.patient_profile and record.patient_id == user.patient_profile.id:
        return
    raise HTTPException(status_code=403, detail="Not authorized to access this monitoring record.")


# -------------------- Health & Metadata --------------------

@app.get("/")
def root():
    return {
        "name": settings.PROJECT_NAME,
        "version": settings.VERSION,
        "docs": "/docs",
        "health": f"{settings.API_PREFIX}/health",
        "disclaimer": MANDATORY_DISCLAIMER,
    }


@app.get(f"{settings.API_PREFIX}/health")
def health():
    eng = get_engine()
    return {
        "status": "ok",
        "version": settings.VERSION,
        "models_loaded": eng.is_loaded or eng.surgwound.available,
        "legacy_models_loaded": eng.is_loaded,
        "low_memory": eng.low_memory,
        "surgwound_status": eng.surgwound.status,
        "wound_type_status": eng.surgwound.wound_type_status,
        "remedies_status": remedies_status(),
        "remedies": remedies_info(),
        "model_version": ("surgwound-v1+wound_type_probe_v1"
                          if eng.surgwound.available and eng.surgwound.probe
                          else "surgwound-v1" if eng.surgwound.available
                          else eng.model_version),
        "is_synthetic_checkpoint": False if eng.surgwound.available else eng.is_synthetic_checkpoint,
        "device": str(eng.device),
        "demo_mode": settings.DEMO_MODE,
    }


@app.get(f"{settings.API_PREFIX}/datasets")
def get_datasets():
    registry = {}
    if DATASETS_REGISTRY_PATH.exists():
        registry = json.loads(DATASETS_REGISTRY_PATH.read_text(encoding="utf-8"))
    preprocessing = {}
    if PREPROCESSING_REPORT_PATH.exists():
        preprocessing = json.loads(PREPROCESSING_REPORT_PATH.read_text(encoding="utf-8"))
    return {"registry": registry, "preprocessing_report": preprocessing}


@app.get(f"{settings.API_PREFIX}/models/info")
def get_models_info():
    eng = get_engine()
    return {
        "models_loaded": eng.is_loaded or eng.surgwound.available,
        "legacy_models_loaded": eng.is_loaded,
        "low_memory": eng.low_memory,
        "surgwound_status": eng.surgwound.status,
        "wound_type_status": eng.surgwound.wound_type_status,
        "remedies_status": remedies_status(),
        "remedies": remedies_info(),
        "model_version": ("surgwound-v1+wound_type_probe_v1"
                          if eng.surgwound.available and eng.surgwound.probe
                          else "surgwound-v1" if eng.surgwound.available
                          else eng.model_version),
        "trained_on": ("SurgWound (480+69 images, CC-BY-SA 4.0) + wound-type probe on 5,070-image multi-source manifest (AZH/FUSeg/Medetec/SCIN/PIID/SurgWound); in-distribution test macro-F1 0.800, source-held-out much weaker"
                       if eng.surgwound.available and eng.surgwound.probe
                       else "SurgWound (480+69 images, CC-BY-SA 4.0)" if eng.surgwound.available
                       else "local synthetic verification benchmark"),
        "is_synthetic_checkpoint": False if eng.surgwound.available else eng.is_synthetic_checkpoint,
        "device": str(eng.device),
        "evaluation_report": eng.eval_report,
    }


@app.get(f"{settings.API_PREFIX}/education")
def get_education_content():
    return {
        "last_reviewed": "2026-12-19",
        "disclaimer": MANDATORY_DISCLAIMER,
        "sections": [
            {
                "id": "monitoring",
                "title": "Postoperative Wound Monitoring Awareness",
                "summary": "Consistent, well-lit photographs taken at scheduled follow-ups help your treating clinician track visual changes over time.",
                "points": [
                    "Follow the specific wound-care and dressing instructions provided by your treating doctor.",
                    "Keep scheduled follow-up appointments even if the wound looks better on the surface.",
                    "Avoid relying on any smartphone app or AI score as a substitute for clinical examination.",
                ],
                "source": "NHS Post-operative Wound Care Guidance (general educational reference)",
            },
            {
                "id": "hygiene",
                "title": "General Hygiene & Photography Care",
                "summary": "Simple hygiene reduces contamination risk during dressing checks and photography.",
                "points": [
                    "Wash hands thoroughly with soap and water before and after touching outer dressing areas.",
                    "Do not remove surgical staples, sutures, or adhesive strips unless instructed by your clinician.",
                    "Avoid capturing faces, hospital wristbands, or unnecessary personal details in photographs.",
                ],
                "source": "WHO Guidelines on Hand Hygiene in Health Care",
            },
            {
                "id": "nutrition",
                "title": "General Recovery Nutrition & Hydration",
                "summary": "Balanced nutrition supports normal postoperative recovery, though individual requirements vary.",
                "points": [
                    "Drink adequate water unless your doctor has placed you on a fluid restriction.",
                    "Include balanced meals with protein-containing foods, fruits, and vegetables.",
                    "Consult your doctor or registered dietitian regarding allergies, diabetes, kidney disease, or specific dietary restrictions. This platform does NOT prescribe diets or supplements.",
                ],
                "source": "CDC / MedlinePlus General Recovery Nutrition Education",
            },
            {
                "id": "warning_signs",
                "title": "When to Seek Prompt Medical Review",
                "summary": "Contact your treating healthcare professional promptly—or emergency services if severe—if you notice:",
                "points": [
                    "Fever, chills, or feeling unusually unwell.",
                    "Increasing or severe pain near the surgical site.",
                    "Spreading redness, warmth, or increasing swelling.",
                    "Pus-like discharge, unpleasant odour, wound edges opening, or significant bleeding.",
                ],
                "source": "American College of Surgeons — Postoperative Warning Signs",
            },
        ],
    }


# -------------------- Auth --------------------

@app.post(f"{settings.API_PREFIX}/auth/register", response_model=TokenResponse, status_code=201)
def register(payload: RegisterRequest, db: Session = Depends(get_db)):
    email = payload.email.strip().lower()
    if db.query(User).filter(User.email == email).first():
        raise HTTPException(status_code=400, detail="An account with this email already exists.")
    role = payload.role if payload.role in ("patient", "doctor") else "patient"
    user = User(
        email=email,
        full_name=payload.full_name.strip(),
        hashed_password=hash_password(payload.password),
        role=role,
        preferred_language=payload.preferred_language,
    )
    db.add(user)
    db.flush()

    if role == "patient":
        default_doc = db.query(DoctorProfile).first()
        db.add(PatientProfile(
            user_id=user.id,
            patient_code=f"PT-{uuid.uuid4().hex[:6].upper()}",
            assigned_doctor_id=default_doc.id if default_doc else None,
        ))
    elif role == "doctor":
        db.add(DoctorProfile(user_id=user.id, contact_email=email))

    db.commit()
    db.refresh(user)
    log_audit(db, user.id, "register", "user", str(user.id))
    token = create_access_token(user.id, user.role)
    return {"access_token": token, "token_type": "bearer", "user": serialize_user(user)}


@app.post(f"{settings.API_PREFIX}/auth/login", response_model=TokenResponse)
def login(payload: LoginRequest, db: Session = Depends(get_db)):
    email = payload.email.strip().lower()
    user = db.query(User).filter(User.email == email, User.is_active.is_(True)).first()
    if not user or not verify_password(payload.password, user.hashed_password):
        raise HTTPException(status_code=401, detail="Invalid email or password.")
    log_audit(db, user.id, "login", "user", str(user.id))
    token = create_access_token(user.id, user.role)
    return {"access_token": token, "token_type": "bearer", "user": serialize_user(user)}


@app.post(f"{settings.API_PREFIX}/auth/password-reset")
def password_reset(payload: PasswordResetRequest, db: Session = Depends(get_db)):
    """Demo-safe password reset workflow (production requires verified email OTP token)."""
    email = payload.email.strip().lower()
    user = db.query(User).filter(User.email == email).first()
    if not user:
        return {"message": "If an account matches that email, the password reset workflow has been recorded."}
    if user.is_demo:
        raise HTTPException(status_code=400, detail="Demo academic account passwords cannot be overwritten.")
    user.hashed_password = hash_password(payload.new_password)
    db.commit()
    log_audit(db, user.id, "password_reset", "user", str(user.id))
    return {"message": "Password updated successfully (prototype workflow — configure email verification in production)."}


@app.get(f"{settings.API_PREFIX}/auth/me")
def get_me(current_user: User = Depends(get_current_user)):
    return serialize_user(current_user)


@app.put(f"{settings.API_PREFIX}/profile/patient")
def update_patient_profile(
    payload: PatientProfileUpdate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if not current_user.patient_profile:
        raise HTTPException(status_code=400, detail="No patient profile associated with this account.")
    pp = current_user.patient_profile
    if payload.surgery_type is not None:
        pp.surgery_type = payload.surgery_type
    if payload.surgery_date is not None:
        pp.surgery_date = payload.surgery_date
    if payload.primary_wound_location is not None:
        pp.primary_wound_location = payload.primary_wound_location
    if payload.consent_accepted is not None:
        pp.consent_accepted = payload.consent_accepted
        if payload.consent_accepted:
            pp.consent_accepted_at = datetime.now(timezone.utc)
    if payload.preferred_language is not None:
        current_user.preferred_language = payload.preferred_language
    db.commit()
    db.refresh(current_user)
    return serialize_user(current_user)


@app.put(f"{settings.API_PREFIX}/profile/doctor")
def update_doctor_profile(
    payload: DoctorProfileUpdate,
    current_user: User = Depends(require_roles("doctor", "admin")),
    db: Session = Depends(get_db),
):
    dp = current_user.doctor_profile
    if not dp:
        dp = DoctorProfile(user_id=current_user.id)
        db.add(dp)
    if payload.specialty is not None:
        dp.specialty = payload.specialty
    if payload.hospital_name is not None:
        dp.hospital_name = payload.hospital_name
    if payload.contact_phone is not None:
        dp.contact_phone = payload.contact_phone
    if payload.contact_email is not None:
        dp.contact_email = payload.contact_email
    db.commit()
    db.refresh(current_user)
    return serialize_user(current_user)


# -------------------- Image Quality Pre-Check & Wound Analysis --------------------

@app.post(f"{settings.API_PREFIX}/images/quality-check")
async def quality_check_image(
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format '{ext}'. Allowed: JPG, JPEG, PNG, WEBP.",
        )
    data = await file.read()
    report = assess_image_quality(data, max_bytes=settings.MAX_UPLOAD_BYTES)
    payload = report.to_dict()
    payload["retake_issues"] = retake_issues(payload)
    return payload


@app.post(f"{settings.API_PREFIX}/records/analyze", status_code=201)
async def analyze_and_create_record(
    file: UploadFile = File(...),
    photo_date: str = Form(default=""),
    wound_location_note: str = Form(default=""),
    consent_confirmed: bool = Form(default=False),
    symptom_urgency: str = Form(default=""),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if not consent_confirmed:
        raise HTTPException(
            status_code=400,
            detail="Explicit privacy consent is required before uploading and analyzing an image.",
        )

    ext = Path(file.filename or "").suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file extension '{ext}'. Allowed: JPG, JPEG, PNG, WEBP.",
        )

    data = await file.read()
    if len(data) > settings.MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds the 15 MB upload limit.")

    # Resolve target patient profile
    pp = current_user.patient_profile
    if not pp:
        pp = db.query(PatientProfile).first()
        if not pp:
            raise HTTPException(status_code=400, detail="No patient profile available.")

    eng = get_engine()
    uid = f"REC-{uuid.uuid4().hex[:10].upper()}"
    result = eng.analyze_image(data, OUTPUTS_DIR, record_prefix=uid,
                               symptom_urgency=symptom_urgency.strip().lower() or None)
    result.setdefault("retake_issues", result.get("retake_issues") or [])
    _attach_remedies(result)

    pdate = photo_date.strip() or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    seg = result.get("segmentation") or {}
    arts = result.get("artifacts") or {}

    record = MonitoringRecord(
        record_uid=uid,
        patient_id=pp.id,
        photo_date=pdate,
        wound_location_note=wound_location_note.strip(),
        analysis_status=result["status"],
        model_version=result["model_version"],
        is_synthetic_checkpoint=result["is_synthetic_checkpoint"],
        is_ood=result["is_ood"],
        status_message=result["message"],
        original_file=arts.get("original"),
        mask_file=arts.get("mask"),
        overlay_file=arts.get("overlay"),
        gradcam_file=arts.get("gradcam"),
        quality_json=result.get("quality"),
        wound_pixel_area=seg.get("wound_pixel_area"),
        image_total_pixels=seg.get("image_total_pixels"),
        wound_area_percentage=seg.get("wound_area_percentage"),
        segmentation_confidence=seg.get("segmentation_confidence"),
        attributes_json=result.get("attributes"),
        ood_details_json={**(result.get("ood_details") or {}),
                          "_surgwound": {k: result.get(k) for k in CLINICAL_KEYS}},
        uncertainty_warnings_json=result.get("uncertainty_warnings"),
        review_status="pending_review",
        flagged_for_attention=result["status"] in ("ood_rejected", "uncertain"),
        consent_confirmed=True,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    log_audit(db, current_user.id, "analyze_upload", "monitoring_record", record.record_uid, result["status"])
    payload = serialize_record(record)
    payload.update({k: result.get(k) for k in CLINICAL_KEYS})
    return payload


@app.get(f"{settings.API_PREFIX}/records")
def list_records(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if current_user.role in ("doctor", "admin"):
        recs = db.query(MonitoringRecord).order_by(MonitoringRecord.photo_date.desc(), MonitoringRecord.id.desc()).all()
    elif current_user.patient_profile:
        recs = (
            db.query(MonitoringRecord)
            .filter(MonitoringRecord.patient_id == current_user.patient_profile.id)
            .order_by(MonitoringRecord.photo_date.desc(), MonitoringRecord.id.desc())
            .all()
        )
    else:
        recs = []
    return [serialize_record(r) for r in recs]


@app.get(f"{settings.API_PREFIX}/records/{{record_id}}")
def get_record(
    record_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    rec = db.query(MonitoringRecord).filter(MonitoringRecord.id == record_id).first()
    if not rec:
        raise HTTPException(status_code=404, detail="Monitoring record not found.")
    _assert_record_access(rec, current_user)
    return serialize_record(rec)


@app.delete(f"{settings.API_PREFIX}/records/{{record_id}}")
def delete_record(
    record_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    rec = db.query(MonitoringRecord).filter(MonitoringRecord.id == record_id).first()
    if not rec:
        raise HTTPException(status_code=404, detail="Monitoring record not found.")
    _assert_record_access(rec, current_user)
    for fn in (rec.original_file, rec.mask_file, rec.overlay_file, rec.gradcam_file):
        if fn:
            fp = OUTPUTS_DIR / fn
            if fp.exists():
                fp.unlink(missing_ok=True)
    db.query(GeneratedReport).filter(
        (GeneratedReport.record_id == rec.id) | (GeneratedReport.compared_record_id == rec.id)
    ).delete(synchronize_session=False)
    db.query(QuestionnaireResponse).filter(QuestionnaireResponse.record_id == rec.id).delete(synchronize_session=False)
    uid = rec.record_uid
    db.delete(rec)
    db.commit()
    log_audit(db, current_user.id, "delete_record", "monitoring_record", uid)
    return {"deleted": uid}


# -------------------- Auth-Gated Private Artifacts --------------------

@app.get(f"{settings.API_PREFIX}/artifacts/{{filename}}")
def get_artifact(
    filename: str,
    token: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
):
    """Serve private analysis PNG artifacts only after filename sanitization and auth check."""
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")
    # Allow bearer-less token query parameter specifically for <img> tags inside authenticated dashboard
    if token:
        import jwt as pyjwt
        try:
            payload = pyjwt.decode(token, settings.SECRET_KEY, algorithms=[settings.JWT_ALGORITHM])
            uid = int(payload.get("sub"))
            user = db.query(User).filter(User.id == uid, User.is_active.is_(True)).first()
            if not user:
                raise HTTPException(status_code=401, detail="Unauthorized.")
        except Exception:
            raise HTTPException(status_code=401, detail="Invalid token.")
    else:
        raise HTTPException(status_code=401, detail="Authentication token required to view protected imagery.")

    fp = OUTPUTS_DIR / filename
    if not fp.exists():
        raise HTTPException(status_code=404, detail="Artifact not found.")

    # Verify record ownership if tied to a MonitoringRecord
    rec = (
        db.query(MonitoringRecord)
        .filter(
            (MonitoringRecord.original_file == filename)
            | (MonitoringRecord.mask_file == filename)
            | (MonitoringRecord.overlay_file == filename)
            | (MonitoringRecord.gradcam_file == filename)
        )
        .first()
    )
    if rec:
        _assert_record_access(rec, user)

    return FileResponse(str(fp), media_type="image/png", headers={"Cache-Control": "private, max-age=300"})


# -------------------- Questionnaire --------------------

@app.post(f"{settings.API_PREFIX}/questionnaires", status_code=201)
def submit_questionnaire(
    payload: QuestionnaireCreate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    pp = current_user.patient_profile or db.query(PatientProfile).first()
    if not pp:
        raise HTTPException(status_code=400, detail="Patient profile not found.")

    red_flags = any([
        payload.fever,
        payload.increasing_pain,
        payload.spreading_redness,
        payload.increasing_swelling,
        payload.pus_discharge,
        payload.unpleasant_odour,
        payload.wound_opening,
        payload.significant_bleeding,
        payload.feeling_unwell,
    ])
    urgent_flags = any([
        payload.significant_bleeding,
        payload.wound_opening,
        (payload.fever and payload.feeling_unwell),
    ])

    q = QuestionnaireResponse(
        record_id=payload.record_id,
        patient_id=pp.id,
        surgery_date=payload.surgery_date,
        follow_up_date=payload.follow_up_date,
        wound_location=payload.wound_location,
        discomfort_level=payload.discomfort_level,
        changes_noticed=payload.changes_noticed,
        redness_noticed=payload.redness_noticed,
        discharge_noticed=payload.discharge_noticed,
        fever=payload.fever,
        increasing_pain=payload.increasing_pain,
        spreading_redness=payload.spreading_redness,
        increasing_swelling=payload.increasing_swelling,
        pus_discharge=payload.pus_discharge,
        unpleasant_odour=payload.unpleasant_odour,
        wound_opening=payload.wound_opening,
        significant_bleeding=payload.significant_bleeding,
        feeling_unwell=payload.feeling_unwell,
        doctor_reviewed_already=payload.doctor_reviewed_already,
        received_care_instructions=payload.received_care_instructions,
        red_flag_triggered=red_flags,
        urgent_flag_triggered=urgent_flags,
    )
    db.add(q)
    if payload.record_id and red_flags:
        rec = db.query(MonitoringRecord).filter(MonitoringRecord.id == payload.record_id).first()
        if rec:
            rec.flagged_for_attention = True
    db.commit()
    db.refresh(q)

    safety_message = (
        "URGENT: You reported potentially serious symptoms. Please seek urgent medical attention or contact local emergency services right away. Do not wait for an AI review."
        if urgent_flags
        else (
            "IMPORTANT: One or more concerning symptoms were reported. Please contact your treating healthcare professional promptly—a reassuring image analysis never overrides reported symptoms."
            if red_flags
            else "Thank you. These self-reported observations have been saved for your healthcare professional. Continue following your clinician's instructions."
        )
    )
    return {"questionnaire": serialize_questionnaire(q), "safety_message": safety_message}


# -------------------- Longitudinal Comparison --------------------

@app.post(f"{settings.API_PREFIX}/records/compare")
def compare_records(
    payload: CompareRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    rec_a = db.query(MonitoringRecord).filter(MonitoringRecord.id == payload.record_a_id).first()
    rec_b = db.query(MonitoringRecord).filter(MonitoringRecord.id == payload.record_b_id).first()
    if not rec_a or not rec_b:
        raise HTTPException(status_code=404, detail="One or both monitoring records were not found.")
    _assert_record_access(rec_a, current_user)
    _assert_record_access(rec_b, current_user)

    if not rec_a.original_file or not rec_b.original_file:
        raise HTTPException(status_code=400, detail="Both records must have stored images to compare.")
    fa = OUTPUTS_DIR / rec_a.original_file
    fb = OUTPUTS_DIR / rec_b.original_file
    if not fa.exists() or not fb.exists():
        raise HTTPException(status_code=404, detail="Stored image artifacts missing.")

    eng = get_engine()
    diff_prefix = f"CMP-{rec_a.id}-{rec_b.id}"
    comp = eng.compare_images(
        fa.read_bytes(),
        fb.read_bytes(),
        area_a_px=rec_a.wound_pixel_area or 0,
        area_b_px=rec_b.wound_pixel_area or 0,
        area_a_pct=rec_a.wound_area_percentage or 0.0,
        area_b_pct=rec_b.wound_area_percentage or 0.0,
        output_dir=OUTPUTS_DIR,
        diff_prefix=diff_prefix,
    )
    comp["record_a"] = serialize_record(rec_a)
    comp["record_b"] = serialize_record(rec_b)
    comp["diff_heatmap_url"] = f"{settings.API_PREFIX}/artifacts/{comp['diff_heatmap_file']}"
    return comp


# -------------------- Doctor Review Workflow --------------------

@app.put(f"{settings.API_PREFIX}/records/{{record_id}}/review")
def review_record(
    record_id: int,
    payload: DoctorReviewUpdate,
    current_user: User = Depends(require_roles("doctor", "admin")),
    db: Session = Depends(get_db),
):
    if payload.review_status not in ALLOWED_REVIEW_STATUSES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid review_status. Allowed: {', '.join(sorted(ALLOWED_REVIEW_STATUSES))}",
        )
    rec = db.query(MonitoringRecord).filter(MonitoringRecord.id == record_id).first()
    if not rec:
        raise HTTPException(status_code=404, detail="Monitoring record not found.")

    rec.review_status = payload.review_status
    rec.clinician_notes = payload.clinician_notes.strip()
    rec.flagged_for_attention = payload.flagged_for_attention
    rec.reviewed_by_user_id = current_user.id
    rec.reviewed_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(rec)
    log_audit(db, current_user.id, "clinician_review", "monitoring_record", rec.record_uid, payload.review_status)
    return serialize_record(rec)


# -------------------- PDF Report Generation --------------------

@app.post(f"{settings.API_PREFIX}/reports/generate", status_code=201)
def generate_report(
    payload: ReportCreateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    rec = db.query(MonitoringRecord).filter(MonitoringRecord.id == payload.record_id).first()
    if not rec:
        raise HTTPException(status_code=404, detail="Monitoring record not found.")
    _assert_record_access(rec, current_user)

    patient_profile = rec.patient
    patient_user = patient_profile.user if patient_profile else None
    doctor_profile = patient_profile.assigned_doctor if patient_profile else None
    doctor_user = doctor_profile.user if doctor_profile else None

    history = (
        db.query(MonitoringRecord)
        .filter(MonitoringRecord.patient_id == rec.patient_id)
        .order_by(MonitoringRecord.photo_date.asc())
        .all()
    )
    compared = None
    if payload.compared_record_id:
        compared = db.query(MonitoringRecord).filter(MonitoringRecord.id == payload.compared_record_id).first()
    elif len(history) >= 2:
        earlier = [h for h in history if h.id != rec.id]
        compared = earlier[-1] if earlier else None

    # Day 6: additive report_type/language; clinician remains default.
    report_type = (payload.report_type or "clinician").lower()
    language = (payload.language or "en").lower()
    if report_type not in ("clinician", "patient"):
        raise HTTPException(status_code=422, detail="report_type must be 'clinician' or 'patient'.")
    if language not in ("en", "ta", "hi"):
        raise HTTPException(status_code=422, detail="language must be 'en', 'ta' or 'hi'.")

    report_uid = f"RPT-{uuid.uuid4().hex[:8].upper()}"
    pdf_filename = (f"{report_uid}.pdf" if report_type == "clinician"
                    else f"{report_uid}-patient-{language}.pdf")
    pdf_path = PDFS_DIR / pdf_filename

    if report_type == "patient":
        generate_patient_summary_pdf(
            output_pdf_path=pdf_path,
            report_uid=report_uid,
            record=rec,
            patient_profile=patient_profile,
            patient_user=patient_user,
            language=language,
        )
    else:
        generate_clinical_pdf(
            output_pdf_path=pdf_path,
            report_uid=report_uid,
            record=rec,
            patient_profile=patient_profile,
            patient_user=patient_user,
            doctor_profile=doctor_profile,
            doctor_user=doctor_user,
            history_records=history,
            compared_record=compared,
            questionnaire=rec.questionnaire,
            outputs_dir=OUTPUTS_DIR,
        )

    rep = GeneratedReport(
        report_uid=report_uid,
        record_id=rec.id,
        compared_record_id=compared.id if compared else None,
        pdf_filename=pdf_filename,
        model_version=rec.model_version,
        created_by_user_id=current_user.id,
    )
    db.add(rep)
    db.commit()
    db.refresh(rep)
    log_audit(db, current_user.id, "generate_pdf_report", "report", report_uid)
    return {
        "id": rep.id,
        "report_uid": rep.report_uid,
        "record_id": rep.record_id,
        "report_type": report_type,
        "language": language,
        "model_version": rep.model_version,
        "created_at": rep.created_at.isoformat(),
        "download_url": f"{settings.API_PREFIX}/reports/{rep.id}/download",
    }


@app.get(f"{settings.API_PREFIX}/reports")
def list_reports(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    q = db.query(GeneratedReport).order_by(GeneratedReport.created_at.desc())
    if current_user.role == "patient" and current_user.patient_profile:
        rec_ids = [
            r.id
            for r in db.query(MonitoringRecord.id)
            .filter(MonitoringRecord.patient_id == current_user.patient_profile.id)
            .all()
        ]
        q = q.filter(GeneratedReport.record_id.in_(rec_ids)) if rec_ids else q.filter(False)
    reps = q.all()
    return [
        {
            "id": r.id,
            "report_uid": r.report_uid,
            "record_id": r.record_id,
            "model_version": r.model_version,
            "created_at": r.created_at.isoformat(),
            "download_url": f"{settings.API_PREFIX}/reports/{r.id}/download",
        }
        for r in reps
    ]


@app.get(f"{settings.API_PREFIX}/reports/{{report_id}}/download")
def download_report(
    report_id: int,
    token: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
):
    import jwt as pyjwt
    if not token:
        raise HTTPException(status_code=401, detail="Authentication token required.")
    try:
        payload = pyjwt.decode(token, settings.SECRET_KEY, algorithms=[settings.JWT_ALGORITHM])
        user = db.query(User).filter(User.id == int(payload["sub"]), User.is_active.is_(True)).first()
        if not user:
            raise HTTPException(status_code=401, detail="Unauthorized.")
    except Exception:
        raise HTTPException(status_code=401, detail="Invalid token.")

    rep = db.query(GeneratedReport).filter(GeneratedReport.id == report_id).first()
    if not rep:
        raise HTTPException(status_code=404, detail="Report not found.")
    rec = db.query(MonitoringRecord).filter(MonitoringRecord.id == rep.record_id).first()
    if rec:
        _assert_record_access(rec, user)

    fp = PDFS_DIR / rep.pdf_filename
    if not fp.exists():
        raise HTTPException(status_code=404, detail="PDF file missing.")
    return FileResponse(
        str(fp),
        media_type="application/pdf",
        filename=f"{rep.report_uid}.pdf",
    )


# -------------------- Admin Audit Logs --------------------

@app.get(f"{settings.API_PREFIX}/admin/audit-logs")
def get_audit_logs(
    current_user: User = Depends(require_roles("admin", "doctor")),
    db: Session = Depends(get_db),
):
    logs = db.query(AuditLog).order_by(AuditLog.created_at.desc()).limit(100).all()
    return [
        {
            "id": l.id,
            "user_id": l.user_id,
            "action": l.action,
            "resource_type": l.resource_type,
            "resource_id": l.resource_id,
            "details": l.details,
            "created_at": l.created_at.isoformat() if l.created_at else None,
        }
        for l in logs
    ]
