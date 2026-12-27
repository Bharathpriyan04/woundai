from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class RegisterRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=255)
    password: str = Field(..., min_length=6, max_length=128)
    full_name: str = Field(..., min_length=2, max_length=255)
    role: str = Field(default="patient")
    preferred_language: str = Field(default="en")


class LoginRequest(BaseModel):
    email: str
    password: str


class PasswordResetRequest(BaseModel):
    email: str
    new_password: str = Field(..., min_length=6, max_length=128)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: Dict


class PatientProfileUpdate(BaseModel):
    surgery_type: Optional[str] = None
    surgery_date: Optional[str] = None
    primary_wound_location: Optional[str] = None
    consent_accepted: Optional[bool] = None
    preferred_language: Optional[str] = None


class DoctorProfileUpdate(BaseModel):
    specialty: Optional[str] = None
    hospital_name: Optional[str] = None
    contact_phone: Optional[str] = None
    contact_email: Optional[str] = None


class QuestionnaireCreate(BaseModel):
    record_id: Optional[int] = None
    surgery_date: str = ""
    follow_up_date: str = ""
    wound_location: str = ""
    discomfort_level: int = Field(default=0, ge=0, le=10)
    changes_noticed: str = ""
    redness_noticed: bool = False
    discharge_noticed: bool = False
    fever: bool = False
    increasing_pain: bool = False
    spreading_redness: bool = False
    increasing_swelling: bool = False
    pus_discharge: bool = False
    unpleasant_odour: bool = False
    wound_opening: bool = False
    significant_bleeding: bool = False
    feeling_unwell: bool = False
    doctor_reviewed_already: bool = False
    received_care_instructions: bool = True


class DoctorReviewUpdate(BaseModel):
    review_status: str
    clinician_notes: str = ""
    flagged_for_attention: bool = False


class CompareRequest(BaseModel):
    record_a_id: int
    record_b_id: int


class ReportCreateRequest(BaseModel):
    record_id: int
    compared_record_id: Optional[int] = None
    # Day 6 (additive): "clinician" (default, 5-page) or "patient"
    # (1-page plain-language summary); language for patient summary.
    report_type: str = "clinician"
    language: str = "en"  # en | ta | hi
