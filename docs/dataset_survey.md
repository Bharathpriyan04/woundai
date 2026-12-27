# Multi-Dataset Survey, Provenance & Research Gap Analysis

> **Academic Integrity Statement:** All dataset counts, papers, licenses, and access conditions below were checked against official repositories and published papers as of 2026-12-19. In this offline sandbox environment, external downloads from Hugging Face, GitHub, UIB, Kaggle, and Grand Challenge were blocked by proxy (`HTTP 403`). Therefore, **no external clinical dataset is claimed to be downloaded here**. The repository provides exact, reproducible ingestion scripts for authorized download, plus a clearly labeled **synthetic non-clinical tissue-patch benchmark** for end-to-end software, training-loop, and inference verification.

## 1. Master Dataset Comparison

| Dataset | Wound Category | Reported Images | Segmentation Masks | Expert Annotations | Longitudinal | Access Status |
|---|---|---:|---|---|---|---|
| **SurgWound (SurgWound-Bench)** | Postoperative surgical wounds | 686 (137 test) | No | Yes (OSU Wexner) | No | `requires_network_download` (CC-BY-SA-4.0) |
| **REDSCAR** | Postoperative abdominal (staples) | 394 (232 valid, 162 low-res) | Yes (`GT_WOUND_MASK`) | Yes (infection 0/1) | No | `requires_permission` (UIB portal) |
| **AZH Wound Segmentation** | Chronic wounds / foot ulcers (aux) | ~1,109 | Yes | Yes | No | `requires_network_download` |
| **FUSeg** | Diabetic foot ulcers (aux) | 1,210 (1,010/200) | Yes | Yes | No | `requires_network_download` |
| **DFUC 2020** | Diabetic foot ulcers (aux) | ~4,000 | No (bounding boxes) | Yes (NHS) | No | `requires_permission` (EULA) |
| **DFUC 2021** | Diabetic foot ulcers (aux) | 15,683 patches | No (class labels) | Yes | No | `requires_permission` (EULA) |
| **PI-Net / MIPI** | Pressure injuries (separate) | Verify Zenodo | Yes | Yes | No | `requires_verification` |
| **PIID** | Pressure injuries Stages 1–4 | 1,091 (299×299) | No | Yes | No | `requires_network_download` |
| **Kaggle Wound Seg (leoscode)** | Mixed chronic/general | 2,760 | Yes (derived) | Mixed | No | `requires_permission` (provenance check required) |
| **Roboflow Basic Wound** | General wounds (exploratory) | Verify project | No | No | No | `optional_exploratory` |
| **Synthetic Benchmark (Local)** | Non-clinical verification phantom | 120 + 30 OOD | Yes (exact) | Synthetic | Yes (simulated) | `available_local` |

## 2. Why Multi-Dataset Separation Matters

- **Surgical wounds ≠ Diabetic foot ulcers ≠ Pressure injuries.** Mixing labels across etiologies causes severe clinical semantic drift. This platform keeps **SurgWound** and **REDSCAR** strictly as surgical-wound sources, treats **AZH/FUSeg** purely as auxiliary segmentation pretraining/robustness sources, and isolates **PIID/PI-Net** as separate wound-type categories.
- **Leakage prevention across aggregated datasets.** Aggregated collections like `leoscode/wound-segmentation-images` pull from Medetec, FUSeg, and WSNet. Our preprocessing pipeline (`deep_learning/preprocessing/pipeline.py`) computes both SHA-256 exact hashes and perceptual difference hashes (`dHash`) across *all* ingested datasets to flag cross-dataset duplicates before splitting.
- **Real-world image quality.** REDSCAR specifically documents 162 low-resolution (`<=500×500`) smartphone captures alongside 232 valid captures. Our quality gate flags blurry, dark, or overexposed images rather than silently producing confident predictions.

## 3. Literature Review & Research Gap

1. **Xu et al. (*npj Digital Medicine*) — SurgWound-Bench:** Establishes 686 expert-annotated surgical wound images with 8 structured clinical attributes (location, healing status, closure method, exudate, erythema, edema, infection risk, urgency) and VQA/report benchmarks, highlighting VLM/CNN reliability gaps on subtle wound findings.
2. **Wang et al. (*Scientific Reports*, 2020) — Fully Automatic Wound Segmentation:** Demonstrates DCNN segmentation on chronic wound clinic photography (AZH), establishing Dice/IoU baselines but without surgical-wound uncertainty handling or longitudinal patient-device quality gates.
3. **Wang et al. (arXiv:2201.00414) — FUSeg Challenge:** Evaluates segmentation generalization on 1,210 foot ulcer images from 889 patients; limited to diabetic foot ulcers.
4. **Oota et al. (WACV 2023) — WSNet:** Advances wound segmentation architectures across multi-source wound images.
5. **Cassidy et al. (2020/2021) & Yap et al. (2021) — DFUC 2020 & 2021:** Standardize bounding-box detection and infection/ischaemia classification for diabetic foot ulcers under strict NHS ethics/EULA access.
6. **Ay et al. (*Neural Computing and Applications*, 2022) — PIID:** Applies transfer learning to 1,091 pressure injury stage photographs (Stages 1–4).
7. **UIB SCOPIA/UGIVIA — REDSCAR (NCT05485233):** Demonstrates remote postoperative abdominal wound capture from real patient smartphones, exposing resolution and framing challenges.

### Identified Research Gap & Project Contributions

This project does **not** claim a novel deep learning backbone. Its practical, engineering-oriented contributions are:
1. **Unified pre-inference quality gating** (resolution, blur/Laplacian variance, brightness, clipping/exposure, corruption, EXIF stripping) before running any model.
2. **Uncertainty-aware Out-of-Distribution (OOD) rejection** combining energy/entropy scoring, Mahalanobis/feature-distance checks against in-distribution embeddings, and calibrated confidence thresholds so non-wound or unsupported photos are safely rejected.
3. **Integrated surgical-monitoring workflow** connecting segmentation (`U-Net`), multi-task attribute analysis (`EfficientNet`/CNN), Siamese longitudinal feature comparison, and `Grad-CAM` visual explanations into a clinician-reviewable workflow.
4. **Cross-dataset leakage-free preprocessing** with exact + perceptual deduplication, rejected-file audit trails, and patient/case-grouped splits.
5. **Safety-first patient UX** ensuring patient-reported red-flag symptoms always override reassuring image predictions, with zero medication prescribing and automated 5-page clinician PDF reports.

## 4. Official Citation References

- Xu, J., Yin, C., Chatzipanagiotou, O. P., Tsilimigras, D. I., Clear, K., Yao, B., Cao, W., Wang, D., Pawlik, T. M., & Zhang, P. *SurgWound-Bench: A Benchmark for Surgical Wound Diagnosis.* npj Digital Medicine. Dataset: `https://huggingface.co/datasets/xuxuxuxuxu/SurgWound`
- Wang, C., Anisuzzaman, D. M., Williamson, V., Dhar, M. K., Rostami, B., Niezgoda, J., Gopalakrishnan, S., & Yu, Z. (2020). *Fully Automatic Wound Segmentation with Deep Convolutional Neural Networks.* Scientific Reports, 10, 21897.
- Oota, S. R., Rowtula, V., Mohammed, S., Liu, M., & Gupta, M. (2023). *WSNet: Towards an Effective Method for Wound Image Segmentation.* IEEE/CVF WACV 2023.
- Cassidy, B., et al. (2020/2021). *The DFUC 2020 Dataset: Analysis Towards Diabetic Foot Ulcer Detection.* arXiv:2004.11853.
- Yap, M. H., et al. (2021). *Analysis Towards Classification of Infection and Ischaemia of Diabetic Foot Ulcers.* arXiv:2104.03068.
- Ay, B., Tasar, B., Utlu, Z., Ay, K., & Aydin, G. (2022). *Deep transfer learning-based visual classification of pressure injuries stages.* Neural Computing and Applications, 34, 16157–16168.
- University of the Balearic Islands (UIB) SCOPIA/UGIVIA & IdISBa. *REDSCAR Dataset.* `https://redscar.uib.es/dataset.html`
