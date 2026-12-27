"""
Image Quality Assessment, EXIF Sanitization, and Perceptual Hashing.

Used consistently by both the dataset preprocessing pipeline and the FastAPI
inference endpoint so unusable images are flagged before model execution.
"""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


@dataclass
class QualityReport:
    is_valid: bool
    is_acceptable_for_inference: bool
    width: int
    height: int
    aspect_ratio: float
    blur_score: float
    brightness_mean: float
    contrast_std: float
    underexposed_ratio: float
    overexposed_ratio: float
    saturation_mean: float
    file_size_bytes: int
    sha256: str
    dhash: str
    quality_score: float  # 0.0 to 1.0 heuristic composite
    warnings: List[str]
    rejection_reasons: List[str]
    guidance: List[str]

    def to_dict(self) -> Dict:
        return asdict(self)


def compute_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def compute_dhash(pil_img: Image.Image, hash_size: int = 8) -> str:
    """Compute a 64-bit perceptual difference hash (dHash) for near-duplicate detection."""
    gray = pil_img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    bits = diff.flatten()
    value = 0
    for b in bits:
        value = (value << 1) | int(b)
    return f"{value:0{hash_size * hash_size // 4}x}"


def hamming_distance_hex(h1: str, h2: str) -> int:
    return bin(int(h1, 16) ^ int(h2, 16)).count("1")


def load_and_sanitize_image(
    source: Union[bytes, str, Path],
    max_dimension: int = 2048,
) -> Tuple[Image.Image, bytes]:
    """
    Validate image integrity, fix EXIF orientation, strip all metadata (EXIF/GPS),
    convert to RGB, and return (clean_pil_image, sanitized_png_bytes).
    """
    if isinstance(source, (str, Path)):
        raw_bytes = Path(source).read_bytes()
    else:
        raw_bytes = source

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.verify()
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img = ImageOps.exif_transpose(img)
            img = img.convert("RGB")
            if max(img.size) > max_dimension:
                img.thumbnail((max_dimension, max_dimension), Image.Resampling.LANCZOS)
            # Re-encode into a fresh Image object with zero metadata/EXIF
            clean = Image.frombytes("RGB", img.size, img.tobytes())
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ValueError(f"Corrupted or unsupported image file: {exc}") from exc

    buf = io.BytesIO()
    clean.save(buf, format="PNG", optimize=True)
    return clean, buf.getvalue()


def assess_image_quality(
    source: Union[bytes, str, Path],
    min_resolution: int = 160,
    recommended_resolution: int = 384,
    blur_reject_threshold: float = 18.0,
    blur_warn_threshold: float = 60.0,
    dark_reject_mean: float = 28.0,
    bright_reject_mean: float = 238.0,
    max_bytes: int = 15 * 1024 * 1024,
) -> QualityReport:
    """Assess image quality, exposure, sharpness, resolution, and integrity."""
    if isinstance(source, (str, Path)):
        raw_bytes = Path(source).read_bytes()
    else:
        raw_bytes = source

    file_size = len(raw_bytes)
    sha = compute_sha256(raw_bytes)

    if file_size == 0 or file_size > max_bytes:
        return QualityReport(
            is_valid=False,
            is_acceptable_for_inference=False,
            width=0,
            height=0,
            aspect_ratio=0.0,
            blur_score=0.0,
            brightness_mean=0.0,
            contrast_std=0.0,
            underexposed_ratio=0.0,
            overexposed_ratio=0.0,
            saturation_mean=0.0,
            file_size_bytes=file_size,
            sha256=sha,
            dhash="",
            quality_score=0.0,
            warnings=[],
            rejection_reasons=[
                "File size is empty or exceeds the 15 MB upload limit."
            ],
            guidance=["Upload a JPG, JPEG, PNG, or WEBP image under 15 MB."],
        )

    try:
        clean_img, _ = load_and_sanitize_image(raw_bytes)
    except ValueError as exc:
        return QualityReport(
            is_valid=False,
            is_acceptable_for_inference=False,
            width=0,
            height=0,
            aspect_ratio=0.0,
            blur_score=0.0,
            brightness_mean=0.0,
            contrast_std=0.0,
            underexposed_ratio=0.0,
            overexposed_ratio=0.0,
            saturation_mean=0.0,
            file_size_bytes=file_size,
            sha256=sha,
            dhash="",
            quality_score=0.0,
            warnings=[],
            rejection_reasons=[str(exc)],
            guidance=["Re-take or re-export the photograph as a valid JPG/PNG/WEBP file."],
        )

    width, height = clean_img.size
    aspect = round(max(width, height) / max(1, min(width, height)), 3)
    dhash = compute_dhash(clean_img)

    rgb = np.asarray(clean_img, dtype=np.uint8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

    # Normalize size for scale-consistent Laplacian variance blur scoring
    norm_gray = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA)
    blur_score = float(cv2.Laplacian(norm_gray, cv2.CV_64F).var())
    brightness_mean = float(gray.mean())
    contrast_std = float(gray.std())
    underexposed_ratio = float((gray < 20).mean())
    overexposed_ratio = float((gray > 245).mean())
    saturation_mean = float(hsv[:, :, 1].mean())

    warnings: List[str] = []
    rejection_reasons: List[str] = []
    guidance: List[str] = []

    if min(width, height) < min_resolution:
        rejection_reasons.append(
            f"Image resolution ({width}×{height}) is too low (minimum {min_resolution}px per side)."
        )
        guidance.append("Move the camera closer without excessive digital zoom and capture a sharper photo.")
    elif min(width, height) < recommended_resolution:
        warnings.append(
            f"Resolution ({width}×{height}) is modest; higher resolution (≥{recommended_resolution}px) is recommended."
        )

    if aspect > 3.2:
        warnings.append(f"Unusual aspect ratio ({aspect}:1). Avoid extreme cropping.")
        guidance.append("Frame the region centered in a standard 4:3 or 16:9 orientation.")

    if blur_score < blur_reject_threshold:
        rejection_reasons.append(
            f"Image appears severely blurry (sharpness score {blur_score:.1f} < {blur_reject_threshold})."
        )
        guidance.append("Hold the camera steady, tap to focus on the skin surface, and retake.")
    elif blur_score < blur_warn_threshold:
        warnings.append(
            f"Image sharpness is low (score {blur_score:.1f}); fine details may be harder to assess."
        )

    if brightness_mean < dark_reject_mean or underexposed_ratio > 0.65:
        rejection_reasons.append(
            f"Image is too dark / underexposed (mean brightness {brightness_mean:.1f})."
        )
        guidance.append("Move to a well-lit area with indirect natural or room lighting.")
    elif brightness_mean < 55.0:
        warnings.append(f"Image is somewhat dark (mean brightness {brightness_mean:.1f}).")

    if brightness_mean > bright_reject_mean or overexposed_ratio > 0.65:
        rejection_reasons.append(
            f"Image is heavily overexposed / washed out (mean brightness {brightness_mean:.1f})."
        )
        guidance.append("Avoid direct camera flash or harsh glare; angle lighting softly.")
    elif overexposed_ratio > 0.25:
        warnings.append("Portions of the image appear overexposed or have specular glare.")

    if contrast_std < 8.0:
        rejection_reasons.append("Image has almost no visual contrast (blank or obstructed frame).")
        guidance.append("Ensure the camera lens is uncovered and the subject fills the frame clearly.")

    # Compute heuristic quality score in [0, 1]
    res_score = min(1.0, min(width, height) / float(recommended_resolution))
    sharp_score = min(1.0, blur_score / 120.0)
    light_penalty = abs(brightness_mean - 135.0) / 135.0
    light_score = max(0.0, 1.0 - light_penalty)
    contrast_score = min(1.0, contrast_std / 50.0)
    quality_score = round(
        float(0.25 * res_score + 0.30 * sharp_score + 0.25 * light_score + 0.20 * contrast_score),
        4,
    )

    if not guidance and warnings:
        guidance.append("Use steady hands, even diffuse lighting, and keep the lens perpendicular to the area.")

    return QualityReport(
        is_valid=True,
        is_acceptable_for_inference=len(rejection_reasons) == 0,
        width=width,
        height=height,
        aspect_ratio=aspect,
        blur_score=round(blur_score, 2),
        brightness_mean=round(brightness_mean, 2),
        contrast_std=round(contrast_std, 2),
        underexposed_ratio=round(underexposed_ratio, 4),
        overexposed_ratio=round(overexposed_ratio, 4),
        saturation_mean=round(saturation_mean, 2),
        file_size_bytes=file_size,
        sha256=sha,
        dhash=dhash,
        quality_score=quality_score,
        warnings=warnings,
        rejection_reasons=rejection_reasons,
        guidance=guidance,
    )
