from __future__ import annotations

import os
import secrets
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[3]
DATA_DIR = BASE_DIR / "storage"
UPLOADS_DIR = DATA_DIR / "uploads"
OUTPUTS_DIR = DATA_DIR / "outputs"
PDFS_DIR = DATA_DIR / "pdfs"
TRAINED_MODELS_DIR = BASE_DIR / "trained_models"
DATASETS_REGISTRY_PATH = BASE_DIR / "datasets" / "dataset_registry" / "registry.json"
PREPROCESSING_REPORT_PATH = BASE_DIR / "datasets" / "reports" / "preprocessing_report.json"

for d in (DATA_DIR, UPLOADS_DIR, OUTPUTS_DIR, PDFS_DIR):
    d.mkdir(parents=True, exist_ok=True)


class Settings:
    PROJECT_NAME: str = "WoundAI — Intelligent Surgical Wound Monitoring System"
    VERSION: str = "1.0.0"
    API_PREFIX: str = "/api/v1"

    DATABASE_URL: str = os.getenv(
        "DATABASE_URL",
        f"sqlite:///{(DATA_DIR / 'wound_ai.db').as_posix()}",
    )

    SECRET_KEY: str = os.getenv("JWT_SECRET_KEY", "") or secrets.token_urlsafe(32)
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "480"))

    CORS_ORIGINS: list[str] = [
        o.strip()
        for o in os.getenv(
            "CORS_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173,https://*.vercel.app",
        ).split(",")
        if o.strip()
    ]

    MAX_UPLOAD_BYTES: int = 15 * 1024 * 1024
    DEMO_MODE: bool = os.getenv("DEMO_MODE", "true").lower() == "true"


settings = Settings()
