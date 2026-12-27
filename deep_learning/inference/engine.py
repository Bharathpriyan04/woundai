"""
Unified PyTorch Inference Engine for the FastAPI backend.

Integrates:
  1. Image Quality Gate (blur, darkness, exposure, resolution, EXIF strip)
  2. WoundAttentionUNet segmentation -> binary mask, contour overlay, pixel area
  3. MultiTaskWoundNet attribute prediction + L2 embedding extraction
  4. Out-of-Distribution (OOD) rejection using calibrated centroid similarity,
     predictive entropy, and confidence thresholds
  5. Grad-CAM interpretability heatmap overlay
  6. Siamese longitudinal feature & area comparison
"""

from __future__ import annotations

import gc
import json
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from deep_learning.inference.surgwound import (
    DISCLAIMER, SurgWoundModel, apply_low_memory_torch_settings,
    low_memory_enabled, retake_issues)
from deep_learning.preprocessing.image_quality import assess_image_quality, load_and_sanitize_image

# NOTE: legacy model/GradCAM modules are imported lazily in _load_models /
# analyze_image, and train_all is never imported here: it pulls matplotlib
# + sklearn (~100MB RSS) into the server, which OOMs a 512MB host.
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_rgb_to_tensor(rgb: np.ndarray, size: int = 128) -> torch.Tensor:
    """Identical to training/train_all.preprocess_rgb_to_tensor."""
    img = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    img = (img - _IMAGENET_MEAN) / _IMAGENET_STD
    return torch.from_numpy(img.transpose(2, 0, 1)).float()

UNKNOWN_IMAGE_MESSAGE = (
    "Unable to confidently analyse this image. The uploaded image may be outside "
    "the categories supported by the current model. Please upload a clearer image "
    "or contact a healthcare professional for an appropriate examination."
)


def _surg_clinical(surg: Optional[Dict]) -> Dict:
    """Clinical payload keys carried from SurgWound predict() to the API
    response / persistence (single source so branches cannot drift)."""
    keys = ("infection_risk", "urgency", "healing_status", "signs",
            "differential", "plain_language_summary", "wound_type",
            "surgical_heads_applicable", "suppression_reason", "heads",
            "wound_type_status")
    return {k: (surg.get(k) if surg else None) for k in keys}


def _low_confidence(surg: Optional[Dict], fallback: bool) -> bool:
    """Status uncertainty: wound-type abstention decides for typed
    non-surgical records; surgical heads decide for surgical records."""
    if not surg:
        return fallback
    wt = surg.get("wound_type")
    if wt is not None and not surg.get("surgical_heads_applicable", True):
        return bool(wt.get("abstained"))
    inf, urg = surg.get("infection_risk"), surg.get("urgency")
    return bool((inf and inf.get("abstained")) or (urg and urg.get("abstained")))


def _attributes(surg: Dict) -> Dict:
    """Attribute table: wound_type always; surgical heads only when
    applicable (raw audit values remain in surg['heads'])."""
    attrs = {}
    wt = surg.get("wound_type")
    if wt:
        attrs["wound_type"] = {"predicted": wt["label"],
                               "confidence": wt["confidence"],
                               "distribution": wt["distribution"],
                               "status": wt["status"],
                               "abstained": wt["abstained"], "top3": wt["top3"]}
    if surg.get("surgical_heads_applicable", True):
        for h, v in surg["heads"].items():
            attrs[h] = {"predicted": v["label"], "confidence": v["confidence"],
                        "distribution": v["distribution"], "status": v["status"],
                        "abstained": v["abstained"], "top3": v["top3"]}
    return attrs


class WoundInferenceEngine:
    def __init__(self, models_dir: str | Path, img_size: int = 128) -> None:
        self.models_dir = Path(models_dir)
        self.img_size = img_size
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_version = "wound-ai-v1.0.0-verification"
        self.is_loaded = False
        self.is_synthetic_checkpoint = True
        self.low_memory = low_memory_enabled()
        apply_low_memory_torch_settings()
        self.task_classes: Dict = {}
        self.ood_profile: Optional[Dict] = None
        self.eval_report: Optional[Dict] = None

        self.surgwound = SurgWoundModel(self.models_dir, device=self.device)
        self.seg_model = None
        self.attr_model = None
        self.siamese_model = None

        self._load_models()

    def _load_models(self) -> None:
        seg_path = self.models_dir / "segmentation_unet.pt"
        attr_path = self.models_dir / "attribute_multitask.pt"
        siam_path = self.models_dir / "siamese_comparator.pt"
        ood_path = self.models_dir / "ood_calibration.json"
        eval_path = self.models_dir / "evaluation_report.json"

        if eval_path.exists():
            self.eval_report = json.loads(eval_path.read_text(encoding="utf-8"))
            self.model_version = self.eval_report.get("model_version", self.model_version)
            self.is_synthetic_checkpoint = bool(self.eval_report.get("is_synthetic_benchmark", True))

        if ood_path.exists():
            self.ood_profile = json.loads(ood_path.read_text(encoding="utf-8"))

        if self.low_memory:
            # 512MB host: legacy synthetic seg/attr/siamese stay unloaded;
            # SurgWound differential is the primary result. is_loaded stays
            # False so health honestly reports legacy_models_loaded=false.
            self.is_loaded = False
            gc.collect()
            return

        from deep_learning.models.attribute_net import DEFAULT_TASK_CLASSES, MultiTaskWoundNet
        from deep_learning.models.siamese_compare import SiameseWoundComparator
        from deep_learning.models.unet_seg import WoundAttentionUNet

        self.task_classes = DEFAULT_TASK_CLASSES
        if seg_path.exists():
            ckpt = torch.load(seg_path, map_location=self.device, weights_only=True)
            base_ch = int(ckpt.get("base_channels", 16))
            seg = WoundAttentionUNet(in_channels=3, out_channels=1, base_channels=base_ch).to(self.device)
            seg.load_state_dict(ckpt["state_dict"])
            seg.eval()
            self.seg_model = seg

        if attr_path.exists():
            ckpt = torch.load(attr_path, map_location=self.device, weights_only=True)
            self.task_classes = ckpt.get("task_classes", DEFAULT_TASK_CLASSES)
            attr = MultiTaskWoundNet(task_classes=self.task_classes, backbone="compact_cnn", embedding_dim=128).to(self.device)
            attr.load_state_dict(ckpt["state_dict"])
            attr.eval()
            self.attr_model = attr

        if siam_path.exists():
            ckpt = torch.load(siam_path, map_location=self.device, weights_only=True)
            siam = SiameseWoundComparator(embedding_dim=int(ckpt.get("embedding_dim", 64))).to(self.device)
            siam.load_state_dict(ckpt["state_dict"])
            siam.eval()
            self.siamese_model = siam

        self.is_loaded = self.seg_model is not None and self.attr_model is not None

    def _check_ood(self, rgb: np.ndarray, emb: np.ndarray, appearance_probs: np.ndarray) -> Tuple[bool, float, float, float, List[str]]:
        """
        Combine calibrated embedding cosine similarity, predictive entropy,
        max softmax probability, and dermal-hue plausibility sanity check.
        """
        reasons: List[str] = []
        max_prob = float(appearance_probs.max())
        entropy = float(-(appearance_probs * np.log(np.clip(appearance_probs, 1e-8, 1.0))).sum())

        if self.ood_profile and "centroid" in self.ood_profile:
            centroid = np.asarray(self.ood_profile["centroid"], dtype=np.float32)
            cos_sim = float(emb @ centroid)
            sim_thresh = float(self.ood_profile.get("similarity_threshold", 0.50))
            ent_thresh = float(self.ood_profile.get("entropy_threshold", 0.98))
            mp_thresh = float(self.ood_profile.get("max_prob_threshold", 0.48))
        else:
            cos_sim = 0.0
            sim_thresh, ent_thresh, mp_thresh = 0.5, 0.98, 0.48

        if cos_sim < sim_thresh:
            reasons.append(f"Image embedding falls outside supported domain (similarity {cos_sim:.2f} < {sim_thresh:.2f}).")
        if entropy > ent_thresh:
            reasons.append(f"High predictive uncertainty (entropy {entropy:.2f}).")
        if max_prob < mp_thresh:
            reasons.append(f"Low top-class confidence ({max_prob * 100:.1f}%).")

        # Additional color-space plausibility check (Chai & Ngan YCrCb dermal subspace + saturation)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        sat_mean = float(hsv[:, :, 1].mean())
        ycrcb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
        cr = ycrcb[:, :, 1]
        cb = ycrcb[:, :, 2]
        skin_like_ratio = float(((cr >= 133) & (cr <= 178) & (cb >= 77) & (cb <= 127)).mean())
        if skin_like_ratio < 0.25 or sat_mean < 18 or sat_mean > 195:
            reasons.append(
                f"Visual color profile differs strongly from skin/wound imagery (dermal-tone fraction {skin_like_ratio * 100:.1f}%, sat {sat_mean:.1f})."
            )

        is_ood = len(reasons) > 0
        return is_ood, round(cos_sim, 4), round(entropy, 4), round(max_prob, 4), reasons

    def analyze_image(
        self,
        image_bytes: bytes,
        output_dir: str | Path,
        record_prefix: Optional[str] = None,
        symptom_urgency: Optional[str] = None,
    ) -> Dict:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        prefix = record_prefix or uuid.uuid4().hex[:12]

        quality = assess_image_quality(image_bytes)
        quality_dict = quality.to_dict()
        issues = retake_issues(quality_dict)
        quality_dict["retake_issues"] = issues
        # Day 4: very dark photos -> urgency-red/infection-high recall 0. Block.
        too_dark = any(i["code"] == "too_dark" and i["severity"] == "blocking" for i in issues)
        if not quality.is_valid or not quality.is_acceptable_for_inference or too_dark:
            return {
                "status": "quality_rejected",
                "model_version": "surgwound-v1" if self.surgwound.available else self.model_version,
                "model_status": self.surgwound.status,
                "is_synthetic_checkpoint": not self.surgwound.available and self.is_synthetic_checkpoint,
                "is_ood": False,
                "wound_type": None, "surgical_heads_applicable": False,
                "suppression_reason": "quality_rejected",
                "message": "Image quality is insufficient for reliable analysis. Please submit a clearer photograph.",
                "quality": quality_dict,
                "retake_issues": issues,
                "segmentation": None,
                "attributes": None,
                "artifacts": {},
                "disclaimer": DISCLAIMER,
            }

        clean_pil, clean_png = load_and_sanitize_image(image_bytes)
        rgb = np.asarray(clean_pil, dtype=np.uint8)
        if self.low_memory and max(rgb.shape[:2]) > 1024:
            scale = 1024 / max(rgb.shape[:2])
            rgb = cv2.resize(rgb, (round(rgb.shape[1] * scale), round(rgb.shape[0] * scale)),
                             interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            if ok:
                clean_png = buf.tobytes()
        orig_h, orig_w = rgb.shape[:2]

        # Save sanitized original (EXIF stripped)
        orig_file = f"{prefix}_original.png"
        (out_path / orig_file).write_bytes(clean_png)

        if not self.is_loaded and not self.surgwound.available:
            return {
                "status": "model_unavailable",
                "model_version": self.model_version,
                "is_synthetic_checkpoint": self.is_synthetic_checkpoint,
                "is_ood": True,
                "wound_type": None, "surgical_heads_applicable": False,
                "suppression_reason": "model_unavailable",
                "message": "Trained model checkpoints are not currently loaded. Run the training pipeline first.",
                "quality": quality_dict,
                "retake_issues": issues,
                "model_status": self.surgwound.status,
                "segmentation": None,
                "attributes": None,
                "artifacts": {"original": orig_file},
                "disclaimer": DISCLAIMER,
            }

        # SurgWound model first (quality gate already passed); legacy synthetic
        # segmentation/attributes remain as assistive overlay only.
        surg = self.surgwound.predict(rgb, symptom_urgency=symptom_urgency) if self.surgwound.available else None
        gc.collect()

        inp = None
        if not self.low_memory:
            inp = preprocess_rgb_to_tensor(rgb, size=self.img_size).unsqueeze(0).to(self.device)
        if self.seg_model is not None and self.attr_model is not None:
            with torch.no_grad():
                seg_logits = self.seg_model(inp)
                seg_prob_small = torch.sigmoid(seg_logits)[0, 0].cpu().numpy()
                logits_dict, emb_t = self.attr_model(inp)
                emb = emb_t[0].cpu().numpy()
                probs_dict = {k: F.softmax(v, dim=1)[0].cpu().numpy() for k, v in logits_dict.items()}
            app_probs = probs_dict.get("appearance", np.array([1.0]))
            legacy_ood, cos_sim, entropy, max_prob, ood_reasons = self._check_ood(rgb, emb, app_probs)
        else:
            seg_prob_small = np.zeros((self.img_size, self.img_size), dtype=np.float32)
            probs_dict, legacy_ood = {}, False
            cos_sim, entropy, max_prob, ood_reasons = 0.0, 0.0, 1.0, []
        # SurgWound embedding space differs from synthetic: its gate decides.
        is_ood = surg["is_ood"] if surg else legacy_ood

        if self.low_memory:
            # Skip mask/overlay/GradCAM rendering entirely (full-res float
            # arrays + legacy models are the OOM path). Frontend tolerates
            # null segmentation / artifact URLs.
            attributes = _attributes(surg) if surg else {}
            low_confidence = _low_confidence(surg, True)
            if is_ood:
                status, message = "ood_rejected", UNKNOWN_IMAGE_MESSAGE
            elif low_confidence:
                status = "uncertain"
                message = ("The image passed basic checks, but model confidence is limited. "
                           "Interpret these visual measurements cautiously and consult a healthcare professional.")
            else:
                status = "analyzed"
                message = ("Automated visual analysis complete. Results are model-generated measurements "
                           "for monitoring support only and do not constitute a medical diagnosis.")
            del rgb, clean_pil
            gc.collect()
            return {
                "status": status,
                "model_version": surg["model_version"] if surg else self.model_version,
                "trained_on": surg["trained_on"] if surg else "local synthetic verification benchmark",
                "model_status": self.surgwound.status,
                "is_synthetic_checkpoint": False if surg else self.is_synthetic_checkpoint,
                "is_ood": is_ood,
                "ood_details": surg["ood_details"] if surg else {},
                "legacy_ood_details": {"is_ood": False, "reasons": [],
                                       "note": "Legacy synthetic models disabled in low-memory mode."},
                "message": message,
                "quality": quality_dict,
                "retake_issues": issues,
                **_surg_clinical(surg),
                "disclaimer": DISCLAIMER,
                "segmentation": None,
                "attributes": None if is_ood else attributes,
                "uncertainty_warnings": ["Weak heads (exudate/edema/closure/location) are low-reliability assistive signs.",
                                         "Wound-type probe: in-distribution test macro-F1 0.800, source-held-out much weaker; normal_no_wound low-reliability. Abstains below 0.60.",
                                         "Low-memory deployment: segmentation/Grad-CAM assistive overlays disabled."],
                "artifacts": {"original": orig_file, "mask": None, "overlay": None, "gradcam": None},
                "low_memory": True,
            }

        # Upsample segmentation probability map to original image resolution
        prob_full = cv2.resize(seg_prob_small, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        bin_mask = (prob_full >= 0.5).astype(np.uint8) * 255
        wound_px = int((bin_mask > 127).sum())
        total_px = int(orig_h * orig_w)
        area_ratio = round(wound_px / max(1, total_px), 5)

        if wound_px > 0:
            seg_conf = float(prob_full[bin_mask > 127].mean())
        else:
            seg_conf = float(1.0 - prob_full.mean())

        # Render mask PNG
        mask_file = f"{prefix}_mask.png"
        cv2.imwrite(str(out_path / mask_file), bin_mask)

        # Render translucent cyan-blue overlay with contour boundary
        overlay = rgb.copy().astype(np.float32)
        tint = np.array([34, 211, 238], dtype=np.float32)
        mask_f = (bin_mask > 127).astype(np.float32)[:, :, None] * 0.42
        overlay = overlay * (1.0 - mask_f) + tint[None, None, :] * mask_f
        overlay_u8 = np.clip(overlay, 0, 255).astype(np.uint8)
        contours, _ = cv2.findContours(bin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay_u8, contours, -1, (56, 189, 248), max(2, orig_w // 180))
        overlay_file = f"{prefix}_overlay.png"
        cv2.imwrite(str(out_path / overlay_file), cv2.cvtColor(overlay_u8, cv2.COLOR_RGB2BGR))

        # Render Grad-CAM interpretability heatmap
        cam_file = f"{prefix}_gradcam.png"
        if self.attr_model is not None:
            from deep_learning.explainability.gradcam import GradCAM, render_gradcam_overlay
            cam_gen = GradCAM(self.attr_model, self.attr_model.target_layer)
            try:
                heatmap = cam_gen.generate(inp, task_name="appearance")
            finally:
                cam_gen.close()
            cam_overlay = render_gradcam_overlay(rgb, heatmap, alpha=0.45)
        else:
            cam_overlay = rgb
        cv2.imwrite(str(out_path / cam_file), cv2.cvtColor(cam_overlay, cv2.COLOR_RGB2BGR))

        # Format attribute predictions
        attributes: Dict[str, Dict] = {}
        for task, p_arr in probs_dict.items():
            idx = int(np.argmax(p_arr))
            classes = self.task_classes.get(task, [str(i) for i in range(len(p_arr))])
            attributes[task] = {
                "predicted": classes[idx],
                "confidence": round(float(p_arr[idx]), 4),
                "distribution": {c: round(float(p), 4) for c, p in zip(classes, p_arr)},
            }

        if surg:
            attributes = _attributes(surg)
        # Check uncertainty flag even if not strictly OOD
        low_confidence = _low_confidence(surg, max_prob < 0.62 or seg_conf < 0.60)
        if is_ood:
            status = "ood_rejected"
            message = UNKNOWN_IMAGE_MESSAGE
        elif low_confidence:
            status = "uncertain"
            message = (
                "The image passed basic checks, but model confidence is limited. "
                "Interpret these visual measurements cautiously and consult a healthcare professional."
            )
        else:
            status = "analyzed"
            message = (
                "Automated visual analysis complete. Results are model-generated measurements "
                "for monitoring support only and do not constitute a medical diagnosis."
            )

        return {
            "status": status,
            "model_version": surg["model_version"] if surg else self.model_version,
            "trained_on": surg["trained_on"] if surg else "local synthetic verification benchmark",
            "model_status": self.surgwound.status,
            "is_synthetic_checkpoint": False if surg else self.is_synthetic_checkpoint,
            "is_ood": is_ood,
            "ood_details": (surg["ood_details"] if surg else {
                "embedding_cosine_similarity": cos_sim,
                "predictive_entropy": entropy,
                "top_class_confidence": max_prob,
                "reasons": ood_reasons,
            }),
            "legacy_ood_details": {"is_ood": legacy_ood, "reasons": ood_reasons,
                                   "note": "Synthetic-model gate kept for reference; SurgWound gate decides."},
            "message": message,
            "quality": quality_dict,
            "retake_issues": issues,
            **_surg_clinical(surg),
            "disclaimer": DISCLAIMER,
            "segmentation": None
            if is_ood
            else {
                "wound_pixel_area": wound_px,
                "image_total_pixels": total_px,
                "wound_area_percentage": round(area_ratio * 100.0, 2),
                "segmentation_confidence": round(seg_conf, 4),
                "contour_count": len(contours),
                "calibration_note": "Pixel area is NOT physically calibrated (no reference ruler scale).",
            },
            "attributes": None if is_ood else attributes,
            "uncertainty_warnings": (["Weak heads (exudate/edema/closure/location) are low-reliability assistive signs.",
                                      "Segmentation overlay is synthetic-trained; assistive only."]
                                     if surg else ood_reasons
            + (
                ["Current checkpoint was trained on the local synthetic verification benchmark (not clinical patient data)."]
                if self.is_synthetic_checkpoint
                else []
            )),
            "artifacts": {
                "original": orig_file,
                "mask": mask_file,
                "overlay": overlay_file,
                "gradcam": cam_file,
            },
        }

    def compare_images(
        self,
        image_a_bytes: bytes,
        image_b_bytes: bytes,
        area_a_px: int,
        area_b_px: int,
        area_a_pct: float,
        area_b_pct: float,
        output_dir: str | Path,
        diff_prefix: Optional[str] = None,
    ) -> Dict:
        """Compare two dated wound images via Siamese CNN embeddings & visual difference map."""
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        prefix = diff_prefix or uuid.uuid4().hex[:12]

        pil_a, _ = load_and_sanitize_image(image_a_bytes)
        pil_b, _ = load_and_sanitize_image(image_b_bytes)
        rgb_a = cv2.resize(np.asarray(pil_a, dtype=np.uint8), (384, 384), interpolation=cv2.INTER_AREA)
        rgb_b = cv2.resize(np.asarray(pil_b, dtype=np.uint8), (384, 384), interpolation=cv2.INTER_AREA)

        # Absolute visual difference heatmap (clearly labeled as image difference, not clinical change)
        abs_diff = cv2.absdiff(rgb_a, rgb_b)
        diff_gray = cv2.cvtColor(abs_diff, cv2.COLOR_RGB2GRAY)
        diff_heat_bgr = cv2.applyColorMap(diff_gray, cv2.COLORMAP_INFERNO)
        diff_heat_rgb = cv2.cvtColor(diff_heat_bgr, cv2.COLOR_BGR2RGB)
        diff_file = f"{prefix}_diff.png"
        cv2.imwrite(str(out_path / diff_file), cv2.cvtColor(diff_heat_rgb, cv2.COLOR_RGB2BGR))

        cosine_sim = None
        change_prob = None
        if self.siamese_model is not None:
            xa = preprocess_rgb_to_tensor(rgb_a, size=self.img_size).unsqueeze(0).to(self.device)
            xb = preprocess_rgb_to_tensor(rgb_b, size=self.img_size).unsqueeze(0).to(self.device)
            with torch.no_grad():
                out = self.siamese_model(xa, xb)
                cosine_sim = round(float(out["cosine_similarity"].item()), 4)
                change_prob = round(float(out["change_probability"].item()), 4)

        pct_change = round(((area_b_pct - area_a_pct) / max(0.01, area_a_pct)) * 100.0, 2)
        px_delta = int(area_b_px - area_a_px)

        return {
            "area_a_px": int(area_a_px),
            "area_b_px": int(area_b_px),
            "area_a_percentage": round(area_a_pct, 2),
            "area_b_percentage": round(area_b_pct, 2),
            "pixel_area_delta": px_delta,
            "relative_area_change_percent": pct_change,
            "siamese_cosine_similarity": cosine_sim,
            "siamese_change_probability": change_prob,
            "diff_heatmap_file": diff_file,
            "interpretation_note": (
                "Measurement and visual comparison only. Camera distance, angle, and lighting "
                "can affect pixel area. A smaller visible area alone does not confirm medical healing."
            ),
        }
