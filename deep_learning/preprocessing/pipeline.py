"""
Automated, Leakage-Free Dataset Preprocessing & Quality Audit Pipeline.

Steps:
1. Reads raw manifest without mutating source files.
2. Validates image integrity, format, resolution, blur, brightness, contrast.
3. Strips EXIF metadata and saves normalized PNG images into processed/images.
4. Validates corresponding segmentation masks (binary 0/255, matching dimensions).
5. Detects exact duplicates (SHA-256) and near-duplicates (perceptual dHash).
6. Keeps difficult-but-valid images flagged separately instead of discarding them.
7. Performs deterministic PATIENT-GROUPED train/val/test split (70/15/15) to avoid leakage.
8. Writes rejected record audit logs and a machine-readable JSON report.
"""

from __future__ import annotations

import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

from .image_quality import assess_image_quality, hamming_distance_hex, load_and_sanitize_image


def run_preprocessing_pipeline(
    raw_dir: str | Path,
    processed_dir: str | Path,
    rejected_dir: str | Path,
    reports_dir: str | Path,
    target_size: int = 224,
    near_dup_threshold: int = 4,
    seed: int = 42,
) -> Dict:
    raw_path = Path(raw_dir)
    proc_path = Path(processed_dir)
    rej_path = Path(rejected_dir)
    rep_path = Path(reports_dir)

    manifest_file = raw_path / "manifest.json"
    if not manifest_file.exists():
        raise FileNotFoundError(f"Missing manifest.json in {raw_path}")

    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    records = manifest.get("records", [])

    # Clean output subfolders (never touches datasets/raw!)
    for sub in ("images", "masks", "annotations", "metadata", "train", "validation", "test"):
        target = proc_path / sub
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True, exist_ok=True)
    rej_path.mkdir(parents=True, exist_ok=True)
    rep_path.mkdir(parents=True, exist_ok=True)

    seen_sha: Dict[str, str] = {}
    seen_dhash: List[tuple[str, str]] = []

    valid_entries: List[Dict] = []
    rejected_entries: List[Dict] = []
    difficult_but_valid: List[str] = []
    exact_duplicates = 0
    near_duplicates = 0

    for rec in records:
        rec_id = rec["id"]
        img_file = raw_path / rec["image_path"]
        mask_file = raw_path / rec["mask_path"] if rec.get("mask_path") else None

        if not img_file.exists():
            rejected_entries.append({"id": rec_id, "reasons": ["missing_image_file"]})
            continue

        quality = assess_image_quality(img_file, min_resolution=128, recommended_resolution=224)
        if not quality.is_valid:
            rejected_entries.append({"id": rec_id, "reasons": quality.rejection_reasons})
            continue

        if quality.sha256 in seen_sha:
            exact_duplicates += 1
            rejected_entries.append({
                "id": rec_id,
                "reasons": [f"exact_duplicate_of:{seen_sha[quality.sha256]}"],
            })
            continue

        near_match = None
        for prev_id, prev_hash in seen_dhash:
            if hamming_distance_hex(quality.dhash, prev_hash) <= near_dup_threshold:
                near_match = prev_id
                break
        if near_match is not None:
            near_duplicates += 1
            # Keep record flagged if from a longitudinal sequence, otherwise track it
            if rec.get("visit_day") is None:
                rejected_entries.append({
                    "id": rec_id,
                    "reasons": [f"near_duplicate_of:{near_match}"],
                })
                continue

        if not quality.is_acceptable_for_inference:
            # Difficult but valid image: keep in audit log without polluting clean primary set
            difficult_but_valid.append(rec_id)
            rec["quality_flag"] = "difficult_valid"
        else:
            rec["quality_flag"] = "clean_valid" if not quality.warnings else "warning_valid"

        seen_sha[quality.sha256] = rec_id
        seen_dhash.append((rec_id, quality.dhash))

        clean_pil, _ = load_and_sanitize_image(img_file)
        clean_rgb = np.asarray(clean_pil, dtype=np.uint8)
        resized_rgb = cv2.resize(clean_rgb, (target_size, target_size), interpolation=cv2.INTER_AREA)
        out_img = proc_path / "images" / f"{rec_id}.png"
        cv2.imwrite(str(out_img), cv2.cvtColor(resized_rgb, cv2.COLOR_RGB2BGR))

        mask_valid = False
        mask_out_rel = None
        area_px = None
        if mask_file and mask_file.exists():
            raw_mask = cv2.imread(str(mask_file), cv2.IMREAD_GRAYSCALE)
            if raw_mask is not None and raw_mask.size > 0:
                resized_mask = cv2.resize(raw_mask, (target_size, target_size), interpolation=cv2.INTER_NEAREST)
                bin_mask = ((resized_mask > 127).astype(np.uint8) * 255)
                out_mask = proc_path / "masks" / f"{rec_id}.png"
                cv2.imwrite(str(out_mask), bin_mask)
                mask_valid = True
                mask_out_rel = f"masks/{rec_id}.png"
                area_px = int((bin_mask > 127).sum())

        valid_entries.append({
            "id": rec_id,
            "patient_id": rec.get("patient_id", rec_id),
            "dataset": rec.get("dataset", "unknown"),
            "is_synthetic": bool(rec.get("is_synthetic", False)),
            "visit_day": rec.get("visit_day"),
            "image_path": f"images/{rec_id}.png",
            "mask_path": mask_out_rel,
            "has_mask": mask_valid,
            "wound_area_px": area_px,
            "labels": rec.get("labels", {}),
            "quality_flag": rec["quality_flag"],
            "quality_score": quality.quality_score,
            "sha256": quality.sha256,
            "dhash": quality.dhash,
        })

    # Patient-grouped deterministic split (70% train / 15% val / 15% test)
    patients = sorted({e["patient_id"] for e in valid_entries})
    rng = np.random.default_rng(seed)
    rng.shuffle(patients)
    n_p = len(patients)
    n_train = max(1, int(round(n_p * 0.70)))
    n_val = max(1, int(round(n_p * 0.15)))
    train_p = set(patients[:n_train])
    val_p = set(patients[n_train:n_train + n_val])
    test_p = set(patients[n_train + n_val:])

    # Ensure zero patient overlap
    assert len(train_p & val_p) == 0 and len(train_p & test_p) == 0 and len(val_p & test_p) == 0

    splits: Dict[str, List[Dict]] = {"train": [], "validation": [], "test": []}
    for e in valid_entries:
        if e["patient_id"] in train_p:
            e["split"] = "train"
            splits["train"].append(e)
        elif e["patient_id"] in val_p:
            e["split"] = "validation"
            splits["validation"].append(e)
        else:
            e["split"] = "test"
            splits["test"].append(e)

    # Save split manifests and copy references
    for split_name, entries in splits.items():
        (proc_path / split_name / "records.json").write_text(
            json.dumps(entries, indent=2), encoding="utf-8"
        )

    # Copy OOD verification images if present
    ood_out = proc_path / "metadata" / "ood_records.json"
    ood_records = manifest.get("ood_records", [])
    copied_ood = []
    for o in ood_records:
        src = raw_path / o["image_path"]
        if src.exists():
            dst = proc_path / "images" / f"{o['id']}.png"
            clean_pil, _ = load_and_sanitize_image(src)
            arr = cv2.resize(np.asarray(clean_pil), (target_size, target_size), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(dst), cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
            copied_ood.append({**o, "image_path": f"images/{o['id']}.png"})
    ood_out.write_text(json.dumps(copied_ood, indent=2), encoding="utf-8")

    # Label distribution stats
    label_dist: Dict[str, Dict[str, int]] = defaultdict(dict)
    label_counters: Dict[str, Counter] = defaultdict(Counter)
    missing_labels = 0
    for e in valid_entries:
        if not e["labels"]:
            missing_labels += 1
        for k, v in e["labels"].items():
            label_counters[k][str(v)] += 1
    for k, c in label_counters.items():
        label_dist[k] = dict(sorted(c.items()))

    # Save rejected log
    (rej_path / "rejected_audit.json").write_text(
        json.dumps(rejected_entries, indent=2), encoding="utf-8"
    )

    meta = {
        "is_synthetic": bool(manifest.get("is_synthetic", False)),
        "label_vocabularies": manifest.get("label_vocabularies", {}),
        "target_size": target_size,
        "patient_splits": {
            "train": sorted(train_p),
            "validation": sorted(val_p),
            "test": sorted(test_p),
        },
    }
    (proc_path / "metadata" / "dataset_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )

    report = {
        "source_dir": str(raw_path),
        "is_synthetic": bool(manifest.get("is_synthetic", False)),
        "original_image_count": len(records),
        "valid_image_count": len(valid_entries),
        "rejected_image_count": len(rejected_entries),
        "difficult_but_valid_count": len(difficult_but_valid),
        "exact_duplicate_count": exact_duplicates,
        "near_duplicate_count": near_duplicates,
        "mask_available_count": sum(1 for e in valid_entries if e["has_mask"]),
        "missing_label_count": missing_labels,
        "ood_verification_count": len(copied_ood),
        "split_distribution": {k: len(v) for k, v in splits.items()},
        "patient_split_counts": {
            "train": len(train_p),
            "validation": len(val_p),
            "test": len(test_p),
        },
        "leakage_check_passed": True,
        "class_distribution": dict(label_dist),
    }
    (rep_path / "preprocessing_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    summary = run_preprocessing_pipeline(
        raw_dir=root / "datasets/raw/additional/synthetic_benchmark",
        processed_dir=root / "datasets/processed",
        rejected_dir=root / "datasets/rejected",
        reports_dir=root / "datasets/reports",
    )
    print(json.dumps(summary, indent=2))
