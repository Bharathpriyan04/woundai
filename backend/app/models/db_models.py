from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    JSON,
    String,
    Text,
)
from sqlalchemy.orm import relationship

from app.database.session import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    email = Column(String(255), unique=True, index=True, nullable=False)
    full_name = Column(String(255), nullable=False)
    hashed_password = Column(String(255), nullable=False)
    role = Column(String(32), nullable=False, default="patient")  # patient | doctor | admin
    is_active = Column(Boolean, default=True)
    is_demo = Column(Boolean, default=False)
    preferred_language = Column(String(12), default="en")
    created_at = Column(DateTime, default=utcnow)

    patient_profile = relationship("PatientProfile", back_populates="user", uselist=False)
    doctor_profile = relationship("DoctorProfile", back_populates="user", uselist=False)


class PatientProfile(Base):
    __tablename__ = "patient_profiles"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), unique=True, nullable=False)
    patient_code = Column(String(64), unique=True, index=True, nullable=False)
    surgery_type = Column(String(255), default="")
    surgery_date = Column(String(32), default="")
    primary_wound_location = Column(String(64), default="")
    assigned_doctor_id = Column(Integer, ForeignKey("doctor_profiles.id"), nullable=True)
    consent_accepted = Column(Boolean, default=False)
    consent_accepted_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=utcnow)

    user = relationship("User", back_populates="patient_profile")
    assigned_doctor = relationship("DoctorProfile", back_populates="patients")
    records = relationship("MonitoringRecord", back_populates="patient", order_by="desc(MonitoringRecord.photo_date)")


class DoctorProfile(Base):
    __tablename__ = "doctor_profiles"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), unique=True, nullable=False)
    specialty = Column(String(255), default="General Surgery / Wound Monitoring")
    hospital_name = Column(String(255), default="")
    contact_phone = Column(String(64), default="")
    contact_email = Column(String(255), default="")
    license_note = Column(String(255), default="Demo academic profile")

    user = relationship("User", back_populates="doctor_profile")
    patients = relationship("PatientProfile", back_populates="assigned_doctor")


class MonitoringRecord(Base):
    __tablename__ = "monitoring_records"

    id = Column(Integer, primary_key=True, index=True)
    record_uid = Column(String(64), unique=True, index=True, nullable=False)
    patient_id = Column(Integer, ForeignKey("patient_profiles.id"), nullable=False)
    photo_date = Column(String(32), nullable=False)
    wound_location_note = Column(String(128), default="")
    analysis_status = Column(String(64), nullable=False)  # analyzed | uncertain | ood_rejected | quality_rejected
    model_version = Column(String(64), nullable=False)
    is_synthetic_checkpoint = Column(Boolean, default=True)
    is_ood = Column(Boolean, default=False)
    status_message = Column(Text, default="")

    # Image artifacts (stored securely in private backend storage, served via auth-gated endpoint)
    original_file = Column(String(255), nullable=True)
    mask_file = Column(String(255), nullable=True)
    overlay_file = Column(String(255), nullable=True)
    gradcam_file = Column(String(255), nullable=True)

    # Quality & measurements
    quality_json = Column(JSON, nullable=True)
    wound_pixel_area = Column(Integer, nullable=True)
    image_total_pixels = Column(Integer, nullable=True)
    wound_area_percentage = Column(Float, nullable=True)
    segmentation_confidence = Column(Float, nullable=True)
    attributes_json = Column(JSON, nullable=True)
    ood_details_json = Column(JSON, nullable=True)
    uncertainty_warnings_json = Column(JSON, nullable=True)

    # Clinician review workflow
    review_status = Column(String(64), default="pending_review")
    # pending_review | reviewed | follow_up_recommended | further_assessment_required | closed_by_clinician
    clinician_notes = Column(Text, default="")
    reviewed_by_user_id = Column(Integer, ForeignKey("users.id"), nullable=True)
    reviewed_at = Column(DateTime, nullable=True)
    flagged_for_attention = Column(Boolean, default=False)

    consent_confirmed = Column(Boolean, default=True)
    created_at = Column(DateTime, default=utcnow)

    patient = relationship("PatientProfile", back_populates="records")
    questionnaire = relationship("QuestionnaireResponse", back_populates="record", uselist=False)
    reports = relationship("GeneratedReport", foreign_keys="[GeneratedReport.record_id]", back_populates="record")


class QuestionnaireResponse(Base):
    __tablename__ = "questionnaire_responses"

    id = Column(Integer, primary_key=True, index=True)
    record_id = Column(Integer, ForeignKey("monitoring_records.id"), nullable=True)
    patient_id = Column(Integer, ForeignKey("patient_profiles.id"), nullable=False)
    surgery_date = Column(String(32), default="")
    follow_up_date = Column(String(32), default="")
    wound_location = Column(String(128), default="")
    discomfort_level = Column(Integer, default=0)  # 0-10
    changes_noticed = Column(Text, default="")
    redness_noticed = Column(Boolean, default=False)
    discharge_noticed = Column(Boolean, default=False)
    fever = Column(Boolean, default=False)
    increasing_pain = Column(Boolean, default=False)
    spreading_redness = Column(Boolean, default=False)
    increasing_swelling = Column(Boolean, default=False)
    pus_discharge = Column(Boolean, default=False)
    unpleasant_odour = Column(Boolean, default=False)
    wound_opening = Column(Boolean, default=False)
    significant_bleeding = Column(Boolean, default=False)
    feeling_unwell = Column(Boolean, default=False)
    doctor_reviewed_already = Column(Boolean, default=False)
    received_care_instructions = Column(Boolean, default=True)
    red_flag_triggered = Column(Boolean, default=False)
    urgent_flag_triggered = Column(Boolean, default=False)
    created_at = Column(DateTime, default=utcnow)

    record = relationship("MonitoringRecord", back_populates="questionnaire")


class GeneratedReport(Base):
    __tablename__ = "generated_reports"

    id = Column(Integer, primary_key=True, index=True)
    report_uid = Column(String(64), unique=True, index=True, nullable=False)
    record_id = Column(Integer, ForeignKey("monitoring_records.id"), nullable=False)
    compared_record_id = Column(Integer, ForeignKey("monitoring_records.id"), nullable=True)
    pdf_filename = Column(String(255), nullable=False)
    model_version = Column(String(64), nullable=False)
    created_by_user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    created_at = Column(DateTime, default=utcnow)

    record = relationship("MonitoringRecord", foreign_keys=[record_id], back_populates="reports")


class AuditLog(Base):
    __tablename__ = "audit_logs"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, nullable=True)
    action = Column(String(128), nullable=False)
    resource_type = Column(String(64), nullable=False)
    resource_id = Column(String(64), default="")
    details = Column(Text, default="")
    created_at = Column(DateTime, default=utcnow)
