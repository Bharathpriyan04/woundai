"""SurgWound-trained multi-task inference (Phase 1 Day 5).

EfficientNet-B0, 8 heads, exact albumentations clean preprocessing from
training (Day 4: a PIL reimplementation halved urgency-red recall), 5-view
TTA, per-head temperature calibration and abstention thresholds from
trained_models/surgwound_v1/config.json. Decision-support only.
"""
from __future__ import annotations

import gc
import json
import os
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
# torchvision is deliberately NOT imported: it costs ~88MB RSS, which
# matters on a 512MB host. _EfficientNetB0Features below mirrors
# torchvision's efficientnet_b0 feature stack exactly (same module tree /
# state_dict keys, verified numerically against torchvision in tests).

IMG_SIZE = 224
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

HEADS: Dict[str, List[str]] = {
    "location": ["abdomen", "ankle", "facial", "manus", "patella", "cervical", "other", "uncertain"],
    "closure": ["invisible", "sutures", "staples", "adhesives", "uncertain"],
    "erythema": ["non_existent", "existent", "uncertain"],
    "exudate": ["non_existent", "serous", "sanguineous", "purulent", "seropurulent", "uncertain"],
    "edema": ["non_existent", "existent", "uncertain"],
    "healing_status": ["healed", "not_healed"],
    "infection_risk": ["low", "medium", "high"],
    "urgency": ["green", "yellow", "red"],
}
WEAK_HEADS = {"exudate", "edema", "closure", "location"}
WOUND_TYPE_CLASSES = ["surgical", "diabetic_foot_ulcer", "pressure_injury",
                      "venous_leg_ulcer", "normal_no_wound", "related_skin_condition"]
WOUND_TYPE_LABELS = {
    "surgical": "Surgical wound", "diabetic_foot_ulcer": "Diabetic foot ulcer",
    "pressure_injury": "Pressure injury", "venous_leg_ulcer": "Venous leg ulcer",
    "normal_no_wound": "Normal / no wound seen",
    "related_skin_condition": "Related skin condition (not a wound)",
    "uncertain": "Uncertain wound type",
}
DISCLAIMER = ("Educational decision-support prototype, not a diagnosis. "
              "Seek clinician review for concerning signs.")
URGENCY_ORDER = {"green": 0, "yellow": 1, "red": 2}


def low_memory_enabled() -> bool:
    """LOW_MEMORY=true trims inference for 512MB hosts (Render free):
    single torch thread, 1-view instead of 5-view TTA, legacy assistive
    models not loaded. Unset/false = full local behaviour."""
    return os.environ.get("LOW_MEMORY", "").strip().lower() in ("1", "true", "yes")


def apply_low_memory_torch_settings() -> None:
    if not low_memory_enabled():
        return
    try:
        torch.set_num_threads(1)
    except Exception:
        pass
    try:
        torch.set_num_interop_threads(1)
    except Exception:
        pass
URGENCY_GUIDANCE = {
    "green": "Home care — keep monitoring, photograph again in 2 days.",
    "yellow": "Clinic visit within 48 hours.",
    "red": "Seek urgent/emergency care now.",
    "uncertain": "We could not assess this photo reliably — retake in good light or contact your clinician.",
}


def _conv_bn_act(cin, cout, k, stride=1, groups=1, act=True):
    layers = [nn.Conv2d(cin, cout, k, stride, padding=(k - 1) // 2,
                        groups=groups, bias=False),
              nn.BatchNorm2d(cout)]
    if act:
        layers.append(nn.SiLU(inplace=True))
    return nn.Sequential(*layers)


class _SqueezeExcitation(nn.Module):
    def __init__(self, cin, squeeze):
        super().__init__()
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(cin, squeeze, 1)
        self.fc2 = nn.Conv2d(squeeze, cin, 1)

    def forward(self, x):
        s = self.avgpool(x)
        s = F.silu(self.fc1(s), inplace=True)
        s = torch.sigmoid(self.fc2(s))
        return x * s


class _MBConv(nn.Module):
    def __init__(self, cin, cout, kernel, stride, expand):
        super().__init__()
        self.use_res_connect = stride == 1 and cin == cout
        expanded = cin * expand
        layers = []
        if expanded != cin:
            layers.append(_conv_bn_act(cin, expanded, 1))
        layers.append(_conv_bn_act(expanded, expanded, kernel, stride,
                                   groups=expanded))
        layers.append(_SqueezeExcitation(expanded, max(1, cin // 4)))
        layers.append(_conv_bn_act(expanded, cout, 1, act=False))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        out = self.block(x)
        return x + out if self.use_res_connect else out


def _efficientnet_b0_features() -> nn.Sequential:
    # (in, out, kernel, stride, expand, repeats) — torchvision B0 config
    stages = [(32, 16, 3, 1, 1, 1), (16, 24, 3, 2, 6, 2),
              (24, 40, 5, 2, 6, 2), (40, 80, 3, 2, 6, 3),
              (80, 112, 5, 1, 6, 3), (112, 192, 5, 2, 6, 4),
              (192, 320, 3, 1, 6, 1)]
    layers = [_conv_bn_act(3, 32, 3, stride=2)]
    for cin, cout, k, s, e, n in stages:
        blocks = [_MBConv(cin, cout, k, s, e)]
        blocks += [_MBConv(cout, cout, k, 1, e) for _ in range(n - 1)]
        layers.append(nn.Sequential(*blocks))
    layers.append(_conv_bn_act(320, 1280, 1))
    return nn.Sequential(*layers)


class SurgWoundNet(nn.Module):
    """Mirrors training/train_surgwound.py MultiTaskWoundNet exactly."""

    def __init__(self, dropout: float = 0.3):
        super().__init__()
        self.features = _efficientnet_b0_features()
        self.pool = nn.AdaptiveAvgPool2d(1)
        feat_dim = 1280
        self.dropout = nn.Dropout(dropout)
        self.embedding = nn.Linear(feat_dim, 128)
        self.heads = nn.ModuleDict({h: nn.Linear(feat_dim, len(c)) for h, c in HEADS.items()})

    def forward(self, x):
        logits, emb, _f = self.forward_with_features(x)
        return logits, emb

    def forward_with_features(self, x):
        """Same forward, also exposing the 1280-d pooled features the
        wound-type linear probe reads (no extra pass, no state_dict change).
        Dropout is identity in eval, so features match probe training."""
        f = self.pool(self.features(x)).flatten(1)
        f = self.dropout(f)
        logits = {h: head(f) for h, head in self.heads.items()}
        emb = F.normalize(self.embedding(f), dim=1)
        return logits, emb, f


def clean_transform():
    """EXACT training-time clean transform. Do not reimplement with PIL."""
    import albumentations as A
    from albumentations.pytorch import ToTensorV2

    return A.Compose([
        A.LongestMaxSize(IMG_SIZE),
        A.PadIfNeeded(IMG_SIZE, IMG_SIZE, border_mode=0, fill=(114, 114, 114)),
        A.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ToTensorV2(),
    ])


def retake_issues(quality: Dict) -> List[Dict]:
    """Structured retake codes from the existing quality report dict."""
    issues: List[Dict] = []
    reasons = " ".join(quality.get("rejection_reasons") or []).lower()
    warnings = " ".join(quality.get("warnings") or []).lower()
    bright = float(quality.get("brightness_mean") or 0)
    blur = float(quality.get("blur_score") or 0)
    w, h = int(quality.get("width") or 0), int(quality.get("height") or 0)

    def add(code, message, severity):
        if code not in {i["code"] for i in issues}:
            issues.append({"code": code, "message": message, "severity": severity})

    # Very dark must block: Day 4 corruption curve, red/high recall -> 0.
    if bright and bright < 40 or "too dark" in reasons:
        add("too_dark", "Too dark — face a window or turn on a light, then retake.", "blocking")
    elif bright and bright < 55 or "somewhat dark" in warnings:
        add("too_dark", "A little dark — brighter, even light will help.", "warning")
    if "overexposed" in reasons or "glare" in warnings:
        add("glare", "Glare / washed out — avoid direct flash, angle the light softly.", "blocking" if "overexposed" in reasons else "warning")
    if "blurry" in reasons or (blur and blur < 18):
        add("blurry", "Blurry — hold steady, tap to focus on the wound, then retake.", "blocking")
    elif "sharpness is low" in warnings:
        add("blurry", "Slightly soft focus — hold steady and tap to focus.", "warning")
    if w and h and min(w, h) < 160:
        add("too_far", "Too far / too small — move closer so the wound fills the frame.", "blocking")
    elif w and h and min(w, h) < 384:
        add("too_far", "Move a little closer so the wound fills more of the frame.", "warning")
    if "contrast" in reasons:
        add("blank_or_obstructed", "Almost no detail visible — check the lens is uncovered.", "blocking")
    return issues


def _head_result(head: str, probs: np.ndarray, threshold: float,
                 classes: Optional[List[str]] = None,
                 weak: Optional[bool] = None) -> Dict:
    classes = classes or HEADS[head]
    is_weak = (head in WEAK_HEADS) if weak is None else weak
    order = np.argsort(-probs)
    top = int(order[0])
    label, conf = classes[top], float(probs[top])
    abstained = conf < threshold or label == "uncertain"
    if is_weak:
        status = "uncertain" if abstained else "low_reliability"
    else:
        status = "uncertain" if abstained else "confident"
    return {
        "label": "uncertain" if abstained else label,
        "predicted_label": label,
        "confidence": round(conf, 4),
        "calibrated": True,
        "abstained": bool(abstained),
        "status": status,
        "reliability": "low" if is_weak else "decision_support",
        "top3": [{"label": classes[int(i)], "confidence": round(float(probs[int(i)]), 4)}
                 for i in order[:3]],
        "distribution": {c: round(float(p), 4) for c, p in zip(classes, probs)},
    }


def compose_differential(p: Dict[str, Dict[str, float]]) -> List[Dict]:
    """Rule-composed, auditable differential from calibrated probabilities."""
    inf = p["infection_risk"]
    ery = p["erythema"].get("existent", 0.0)
    pur = p["exudate"].get("purulent", 0.0) + p["exudate"].get("seropurulent", 0.0)
    not_healed = p["healing_status"].get("not_healed", 0.0)
    edema = p["edema"].get("existent", 0.0)
    scores = [
        ("Signs consistent with surgical site infection",
         0.55 * (inf.get("medium", 0) + inf.get("high", 0)) + 0.25 * ery + 0.20 * pur,
         [f"infection_risk medium+high {inf.get('medium',0)+inf.get('high',0):.2f}",
          f"erythema existent {ery:.2f}", f"purulent exudate {pur:.2f}"]),
        ("Normal inflammatory healing response",
         0.5 * inf.get("low", 0) + 0.25 * edema + 0.25 * (1 - not_healed),
         [f"infection_risk low {inf.get('low',0):.2f}", f"edema existent {edema:.2f}"]),
        ("Delayed healing / dehiscence risk",
         0.6 * not_healed + 0.4 * inf.get("high", 0),
         [f"healing_status not_healed {not_healed:.2f}",
          f"infection_risk high {inf.get('high',0):.2f}"]),
    ]
    total = sum(s for _, s, _ in scores) or 1.0
    out = [{"condition": c, "confidence": round(s / total, 4), "supporting": sup}
           for c, s, sup in scores]
    return sorted(out, key=lambda d: -d["confidence"])


class SurgWoundModel:
    def __init__(self, models_dir: str | Path, device: Optional[torch.device] = None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        base = Path(models_dir) / "surgwound_v1"
        self.checkpoint_path = Path(os.environ.get(
            "SURGWOUND_CHECKPOINT", os.environ.get(
                "SURGWOUND_MODEL_PATH", str(base / "final_best.pt"))))
        self.config_path = Path(os.environ.get(
            "SURGWOUND_CONFIG", str(base / "config.json")))
        self.model: Optional[SurgWoundNet] = None
        self.config: Dict = {}
        self.status = "missing_checkpoint"
        self._transform = None
        self.models_dir = Path(models_dir)
        self.probe: Optional[Dict] = None
        self.wound_type_status = "missing_probe_config"
        self.low_memory = low_memory_enabled()
        apply_low_memory_torch_settings()
        self._load()

    def _load(self) -> None:
        if not self.checkpoint_path.exists():
            self.status = f"missing_checkpoint:{self.checkpoint_path}"
            return
        try:
            ckpt = torch.load(self.checkpoint_path, map_location=self.device, weights_only=True)
            model = SurgWoundNet().to(self.device)
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            for p in model.parameters():
                p.requires_grad_(False)
            self.model = model
            self.checkpoint_meta = {k: ckpt.get(k) for k in
                                    ("epoch", "backbone", "img_size", "vocab", "trained_on")}
            if self.config_path.exists():
                self.config = json.loads(self.config_path.read_text(encoding="utf-8"))
            self._load_probe()
            del ckpt
            gc.collect()
            self.status = "loaded"
        except Exception as exc:  # graceful fallback, never crash backend
            self.model = None
            self.status = f"load_failed:{type(exc).__name__}:{exc}"

    def _load_probe(self) -> None:
        """Wound-type linear probe (frozen-backbone features). Graceful
        missing/invalid: feature off, legacy surgical behaviour kept."""
        path = Path(os.environ.get(
            "WOUNDAI_WOUND_TYPE_PROBE_PATH",
            str(self.models_dir / "wound_type" / "wound_type_probe_config.json")))
        if not path.exists():
            self.wound_type_status = f"missing_probe_config:{path}"
            return
        try:
            cfg = json.loads(path.read_text(encoding="utf-8"))
            weight = np.asarray(cfg["head"]["weight"], dtype=np.float64)
            bias = np.asarray(cfg["head"]["bias"], dtype=np.float64)
            classes = list(cfg["classes"])
            if weight.shape != (len(classes), 1280) or bias.shape != (len(classes),):
                raise ValueError(f"probe weight shape {weight.shape}")
            centroids = {k: np.asarray(v, dtype=np.float64)
                         for k, v in (cfg.get("ood", {}).get("centroids") or {}).items()}
            self.probe = {
                "config": cfg, "classes": classes, "weight": weight, "bias": bias,
                "temperature": float(cfg.get("temperature", 1.0)),
                "threshold": float(cfg.get("abstention_threshold", 0.60)),
                "centroids": centroids,
                "similarity_thresholds": cfg.get("ood", {}).get("similarity_thresholds") or {},
                "low_reliability_classes": set(cfg.get("low_reliability_classes") or []),
                "model_version": cfg.get("model_version", "wound_type_probe_v1"),
            }
            self.wound_type_status = f"loaded:{self.probe['model_version']}"
        except Exception as exc:
            self.probe = None
            self.wound_type_status = f"probe_load_failed:{type(exc).__name__}:{exc}"

    @property
    def available(self) -> bool:
        return self.model is not None

    def _tensor(self, rgb: np.ndarray) -> torch.Tensor:
        if self.low_memory:
            return self._tensor_cv2(rgb)
        if self._transform is None:
            self._transform = clean_transform()
        return self._transform(image=rgb)["image"].unsqueeze(0).to(self.device)

    def _tensor_cv2(self, rgb: np.ndarray) -> torch.Tensor:
        """Exact cv2 replica of clean_transform() (LongestMaxSize 224
        INTER_LINEAR, PadIfNeeded centre constant 114, ImageNet normalize)
        so low-memory mode never imports albumentations (+43MB RSS).
        Verified tensor-identical to the albumentations path in tests;
        full mode keeps the original transform untouched."""
        h, w = rgb.shape[:2]
        scale = IMG_SIZE / max(h, w)
        img = cv2.resize(rgb, (round(w * scale), round(h * scale)),
                         interpolation=cv2.INTER_LINEAR)
        ph, pw = IMG_SIZE - img.shape[0], IMG_SIZE - img.shape[1]
        img = cv2.copyMakeBorder(img, ph // 2, ph - ph // 2, pw // 2,
                                 pw - pw // 2, cv2.BORDER_CONSTANT,
                                 value=(114, 114, 114))
        arr = (img.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).to(self.device)

    @torch.no_grad()
    def predict(self, rgb: np.ndarray, symptom_urgency: Optional[str] = None) -> Dict:
        """rgb: HxWx3 uint8. Returns differential payload (Day 4 contract)
        plus wound_type (probe), union OOD gate and surgical-head
        suppression for non-surgical / abstained types."""
        assert self.model is not None
        if self.low_memory:
            views = [rgb]  # 1-view: TTA x5 OOMs on 512MB hosts
        else:
            views = [rgb, np.fliplr(rgb).copy(), np.flipud(rgb).copy()]
            for angle in (10, -10):
                m = cv2.getRotationMatrix2D((rgb.shape[1] / 2, rgb.shape[0] / 2), angle, 1.0)
                views.append(cv2.warpAffine(rgb, m, (rgb.shape[1], rgb.shape[0]),
                                            borderMode=cv2.BORDER_REPLICATE))
        temps = self.config.get("temperatures", {})
        thresholds = self.config.get("thresholds", {})
        prob_sum: Dict[str, np.ndarray] = {}
        type_prob_sum = None
        emb_sum = None
        for view in views:  # TTA, calibrated per view then averaged
            logits, emb, feats = self.model.forward_with_features(self._tensor(view))
            emb_sum = emb[0].cpu().numpy() if emb_sum is None else emb_sum + emb[0].cpu().numpy()
            for head, lg in logits.items():
                t = float(temps.get(head, 1.0))
                probs = F.softmax(lg[0] / t, dim=0).cpu().numpy()
                prob_sum[head] = probs if head not in prob_sum else prob_sum[head] + probs
            if self.probe is not None:
                # Linear probe on the same pooled features: no extra pass.
                f = feats[0].cpu().numpy().astype(np.float64)
                lg = (self.probe["weight"] @ f + self.probe["bias"]) / self.probe["temperature"]
                lg = lg - lg.max()
                tp = np.exp(lg) / np.exp(lg).sum()
                type_prob_sum = tp if type_prob_sum is None else type_prob_sum + tp
            del logits, emb, feats
        n_views = len(views)
        del views
        gc.collect()
        probs = {h: v / n_views for h, v in prob_sum.items()}
        emb = emb_sum / n_views
        emb = emb / (np.linalg.norm(emb) + 1e-9)

        heads = {h: _head_result(h, probs[h], float(thresholds.get(h, 0.5))) for h in HEADS}
        prob_dicts = {h: heads[h]["distribution"] for h in HEADS}

        # ---- Wound type (probe) ----
        wound_type = None
        if self.probe is not None and type_prob_sum is not None:
            type_probs = type_prob_sum / n_views
            top_label = self.probe["classes"][int(np.argmax(type_probs))]
            wound_type = _head_result(
                "wound_type", type_probs, self.probe["threshold"],
                classes=self.probe["classes"],
                weak=top_label in self.probe["low_reliability_classes"])
            wound_type.update({
                "source": "probe",
                "model_version": self.probe["model_version"],
                "display_label": WOUND_TYPE_LABELS.get(wound_type["label"], wound_type["label"]),
                "low_reliability": top_label in self.probe["low_reliability_classes"],
                "note": ("In-distribution test macro-F1 0.800; source-held-out "
                         "performance is much weaker (see README). "
                         "normal_no_wound is low-reliability (test F1 0.533)."),
            })

        # ---- OOD gate: union of per-type centroids + type-head rescue ----
        # Reject only on double rejection. Legacy single-centroid behaviour
        # is kept exactly when the probe config is absent.
        ood_cfg = self.config.get("ood", {})
        centroid = ood_cfg.get("centroid")
        cos_sim = float(emb @ np.asarray(centroid, dtype=np.float64)) if centroid else None
        per_type_cosine: Dict[str, float] = {}
        rescued_by = None
        if self.probe is not None and self.probe["centroids"]:
            for cls, cen in self.probe["centroids"].items():
                per_type_cosine[cls] = round(float(emb @ cen), 4)
            best_cls = max(per_type_cosine, key=per_type_cosine.get)
            centroid_pass = per_type_cosine[best_cls] >= float(
                self.probe["similarity_thresholds"].get(best_cls, 0.30))
            head_pass = bool(wound_type and not wound_type["abstained"]
                             and wound_type["confidence"] >= self.probe["threshold"])
            is_ood = not (centroid_pass or head_pass)
            rescued_by = ("centroid" if centroid_pass
                          else "wound_type_head" if head_pass else None)
            gate = "union_centroid+head_rescue"
        elif centroid:
            is_ood = cos_sim < float(ood_cfg.get("similarity_threshold", 0.30))
            gate = "surgwound_embedding_centroid"
        else:
            is_ood, gate = False, "none"

        # ---- Surgical-head applicability ----
        # Infection/urgency/healing/signs/differential are surgical-site
        # semantics. Suppress (payload-level) unless the type is confidently
        # surgical; raw values stay under `heads` for audit.
        if wound_type is None:
            applicable, suppression_reason = True, None
        elif wound_type["abstained"]:
            applicable = False
            suppression_reason = "wound_type_uncertain"
        elif wound_type["label"] != "surgical":
            applicable = False
            suppression_reason = f"non_surgical_type:{wound_type['label']}"
        else:
            applicable, suppression_reason = True, None
        for h in heads.values():
            h["applicability"] = ("applicable" if applicable
                                  else "surgical_only_not_applicable")

        # ---- Urgency ----
        urgency = dict(heads["urgency"])
        if applicable:
            model_label = urgency["predicted_label"]
            displayed, source = model_label, "model"
            if symptom_urgency in URGENCY_ORDER and URGENCY_ORDER[symptom_urgency] > URGENCY_ORDER[model_label]:
                displayed, source = symptom_urgency, "symptoms"
            elif symptom_urgency in URGENCY_ORDER and symptom_urgency == model_label:
                source = "both"
            urgency.update({"label": "uncertain" if urgency["abstained"] and source == "model" else displayed,
                            "displayed_urgency": displayed, "source": source,
                            "guidance": URGENCY_GUIDANCE[displayed if not urgency["abstained"] or source != "model" else "uncertain"]})
        else:
            # No surgical urgency model for this type: symptoms only,
            # otherwise honestly uncertain (never a reassuring green).
            if symptom_urgency in URGENCY_ORDER:
                displayed, source = symptom_urgency, "symptoms"
                urgency.update({"label": displayed, "displayed_urgency": displayed,
                                "source": source, "abstained": False,
                                "status": "uncertain",
                                "guidance": URGENCY_GUIDANCE[displayed]})
            else:
                displayed = "uncertain"
                urgency.update({
                    "label": "uncertain", "displayed_urgency": "uncertain",
                    "source": "model", "abstained": True, "status": "uncertain",
                    "guidance": ("Surgical urgency model not applicable to this "
                                 "wound type — please see your clinician for "
                                 "assessment and follow the care guidance below.")})
            urgency["applicability"] = "surgical_only_not_applicable"

        # ---- Plain-language summary per branch ----
        if wound_type is not None and not applicable:
            if wound_type["abstained"]:
                summary = ("Wound type: uncertain — the photo could not be "
                           "classified reliably. Surgical infection/urgency "
                           "estimates are not shown. Please contact your clinician.")
            elif wound_type["label"] == "normal_no_wound":
                summary = ("No wound seen in this photo (low reliability — "
                           "this can be wrong). If you have a wound or symptoms, "
                           "please contact your clinician.")
            elif wound_type["label"] == "related_skin_condition":
                summary = ("This looks like a related skin condition rather than "
                           "a wound. Please see a doctor / dermatologist for "
                           "assessment; surgical wound estimates are not shown.")
            else:
                summary = (f"Wound type: {wound_type['display_label']} "
                           f"({wound_type['confidence']:.0%} calibrated confidence). "
                           "Surgical infection/urgency estimates do not apply to "
                           "this wound type and are not shown.")
        elif wound_type is not None:
            summary = (f"Wound type: Surgical wound "
                       f"({wound_type['confidence']:.0%} calibrated confidence). "
                       f"Infection risk: {heads['infection_risk']['label']} "
                       f"({heads['infection_risk']['confidence']:.0%} calibrated confidence). "
                       f"Urgency: {displayed} — {URGENCY_GUIDANCE.get(displayed, '')}")
        else:
            summary = (f"Infection risk: {heads['infection_risk']['label']} "
                       f"({heads['infection_risk']['confidence']:.0%} calibrated confidence). "
                       f"Urgency: {displayed} — {URGENCY_GUIDANCE[displayed]}")

        return {
            "model_version": ("surgwound-v1+wound_type_probe_v1"
                              if wound_type is not None else "surgwound-v1"),
            "trained_on": ("SurgWound (480+69 images, CC-BY-SA 4.0) + wound-type "
                           "probe on 5,070-image multi-source manifest "
                           "(AZH/FUSeg/Medetec/SCIN/PIID/SurgWound)"
                           if wound_type is not None
                           else "SurgWound (480+69 images, CC-BY-SA 4.0)"),
            "model_status": self.status,
            "wound_type_status": self.wound_type_status,
            "is_synthetic_checkpoint": False,
            "is_ood": bool(is_ood),
            "ood_details": {"embedding_cosine_similarity": round(cos_sim, 4) if cos_sim is not None else None,
                            "similarity_threshold": ood_cfg.get("similarity_threshold"),
                            "gate": gate,
                            "per_type_cosine": per_type_cosine,
                            "rescued_by": rescued_by,
                            "note": ood_cfg.get("note", "Recalibrate with real non-wound photos.")},
            "wound_type": wound_type,
            "surgical_heads_applicable": applicable,
            "suppression_reason": suppression_reason,
            "infection_risk": heads["infection_risk"] if applicable else None,
            "urgency": urgency,
            "healing_status": heads["healing_status"] if applicable else None,
            "signs": ({h: heads[h] for h in ("erythema", "exudate", "edema", "closure", "location")}
                      if applicable else None),
            "heads": heads,
            "differential": compose_differential(prob_dicts) if applicable else [],
            "plain_language_summary": summary,
            "disclaimer": DISCLAIMER,
        }
