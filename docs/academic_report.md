# Deep Learning-Based Intelligent Surgical Wound Monitoring and Healing Progress Assessment System

> **Update (2026-12-27):** The attribute model has since been retrained on real data
> (SurgWound, 686 images, CC-BY-SA 4.0): 5-fold CV macro-F1 0.438 ± 0.024, official
> test macro-F1 0.423, with calibrated infection-risk/urgency heads, differential
> output, and abstention. The synthetic-benchmark metrics in this report are
> non-clinical verification only and are superseded as performance claims by the
> README "Honest results" section. Segmentation/Grad-CAM/comparator remain
> synthetic-trained assistive overlays pending real-mask data (e.g. REDSCAR).


**Subtitle:** An AI-Powered System for Automated Wound Segmentation, Longitudinal Image Analysis, and Early Identification of Concerning Healing Changes.

---

## 1. Abstract
Postoperative surgical wound monitoring between scheduled clinic visits relies heavily on subjective patient self-observation. This project presents **WoundAI**, an educational research prototype combining a five-module PyTorch deep learning pipeline (`WoundAttentionUNet`, `MultiTaskWoundNet`, `SiameseWoundComparator`, `GradCAM`, and a composite Out-of-Distribution uncertainty gate) with a pre-inference image quality validator, a role-based FastAPI + SQLAlchemy backend, a 3D interactive React/Three.js frontend, and automated 5-page ReportLab PDF clinical reporting. To maintain strict medical safety and data governance, the system enforces explicit privacy consent, EXIF metadata removal, non-prescriptive education, red-flag symptom escalation, and honest benchmark disclosures.

## 2. Problem Statement
1. Patients discharged after surgery frequently struggle to judge whether changes in redness, swelling, exudate, or incision appearance warrant prompt clinical review.
2. Smartphone photographs captured at home suffer from blur, low light, glare, poor framing, and lack of physical scale calibration.
3. Conventional AI demos silently classify arbitrary or blurry images into disease categories without uncertainty rejection or clinician oversight.

## 3. Existing System
- Manual follow-up visits and ad-hoc photo sharing via unencrypted messaging apps without structured timelines or quality checks.
- Single-dataset academic segmentation scripts (e.g., chronic-ulcer-only models) lacking patient-facing guidance, OOD handling, explainability, or clinician review workflows.

## 4. Proposed System
An integrated, safety-first web platform implementing:
- Pre-inference quality gating (resolution, Laplacian sharpness, brightness, contrast, exposure, corruption, EXIF stripping).
- Multi-task visual analysis and wound-region segmentation with Grad-CAM heatmaps.
- Composite OOD rejection (embedding cosine similarity + predictive entropy + confidence threshold + YCrCb dermal-tone subspace sanity check).
- Longitudinal image comparison with uncalibrated pixel-area trends and Siamese change detection.
- Separate Patient and Doctor dashboards, multilingual interface (English, Tamil, Hindi), accessibility controls, and automated 5-page PDF reports.

## 5. Research Gap
See [dataset_survey.md](dataset_survey.md) for the complete literature comparison against **SurgWound-Bench**, **REDSCAR**, **AZH Wound**, **FUSeg**, **WSNet**, **DFUC 2020/2021**, and **PIID**. Rather than claiming a novel CNN backbone, this project addresses practical deployment gaps: pre-inference quality gating, composite OOD safety rejection, cross-dataset provenance separation, patient-grouped leakage prevention, and clinician-in-the-loop PDF reporting.

## 6. Objectives
1. Catalog and document multi-dataset surgical and auxiliary wound sources with license and access compliance.
2. Build a leakage-free preprocessing pipeline with exact (SHA-256) and perceptual (`dHash`) deduplication.
3. Implement and train PyTorch segmentation, multi-task attribute, Siamese comparison, and Grad-CAM models.
4. Deploy a secure FastAPI + SQLAlchemy backend (SQLite local / PostgreSQL production) with JWT RBAC.
5. Deliver a cinematic, accessible, responsive 3D React/Three.js frontend.
6. Automate structured 5-page PDF reports with mandatory medical disclaimers on every page.
7. Verify end-to-end behavior through automated testing.

## 7. System Requirements
- **Software:** Python 3.10+, Node.js 20+, PyTorch, Torchvision, FastAPI, SQLAlchemy, Alembic, OpenCV, Scikit-learn, ReportLab, React 18, TypeScript, Vite, Tailwind CSS, Three.js / React Three Fiber, Framer Motion, GSAP, Recharts, Pytest.
- **Hardware (Local Dev/Demo):** Standard CPU workstation (no GPU required for compact verification models). GPU (e.g., Google Colab T4) recommended for `EfficientNet-B0` training on full `SurgWound` / `REDSCAR` datasets.

## 8. System Architecture
Detailed Mermaid diagrams for system architecture, database ER schema, and the inference/safety pipeline are located in [architecture.md](architecture.md).

## 9. Dataset Descriptions
A master registry of 10 real medical datasets plus the local synthetic verification benchmark is maintained in `datasets/dataset_registry/registry.json` and `registry.csv`. External downloads were blocked by proxy (`HTTP 403`) in this build environment, so no restricted or external clinical dataset is claimed as downloaded.

## 10. Dataset Preprocessing
Implemented in `deep_learning/preprocessing/pipeline.py` and `image_quality.py`:
- Format/corruption check, EXIF orientation correction, complete metadata stripping.
- Blur (Laplacian variance), brightness, contrast, under/over-exposure scoring.
- Exact SHA-256 and perceptual 64-bit `dHash` duplicate checks.
- Difficult-but-valid images retained and flagged (`difficult_valid`).
- Deterministic 70/15/15 patient-grouped train/validation/test split with zero patient overlap (`leakage_check_passed: true`).

## 11. Deep Learning Methodology
- **Segmentation:** `DiceBCELoss` (0.6 Dice + 0.4 BCE), AdamW optimizer, cosine annealing LR scheduler, early stopping.
- **Attribute Analysis:** Multi-head CrossEntropyLoss with `ignore_index=-100`, L2-normalized 128-d embedding projection for OOD calibration.
- **Longitudinal Comparison:** Shared-encoder Siamese network trained on consecutive same-patient visits with `BCEWithLogitsLoss`.
- **Explainability:** Forward/backward hook `GradCAM` generating `TURBO` blended attention maps.

## 12. Model Architectures
1. `WoundAttentionUNet` (`deep_learning/models/unet_seg.py`) — 4-stage encoder-decoder with additive attention gates.
2. `MultiTaskWoundNet` (`deep_learning/models/attribute_net.py`) — Configurable `compact_cnn` (CPU-ready) or `efficientnet_b0` (Colab GPU) backbone with 6 attribute heads.
3. `SiameseWoundComparator` (`deep_learning/models/siamese_compare.py`) — 64-d shared CNN encoder + difference classification head.
4. `GradCAM` (`deep_learning/explainability/gradcam.py`).

## 13. Implementation
- **Backend:** `backend/app/main.py` (REST API), `models/db_models.py` (SQLAlchemy ORM), `security/auth.py` (bcrypt + JWT RBAC), `services/pdf_report.py` (5-page ReportLab generator).
- **Frontend:** `frontend/src/threejs/` (3D tissue layers & timeline), `pages/LandingPage.tsx`, `pages/AnalyzePage.tsx`, `dashboards/PatientDashboard.tsx`, `dashboards/DoctorDashboard.tsx`, `pages/ResearchPage.tsx`, `pages/EducationPage.tsx`.

## 14. Results & 15. Performance Evaluation
See `trained_models/evaluation_report.json` and the live `/research` page for exact metrics measured on the held-out **patient-grouped synthetic verification benchmark** (120 images + 30 OOD samples; **NOT real clinical patient wounds**):
- **Attention U-Net Segmentation (Test Split):** Dice `0.9060`, IoU `0.8281`, Precision `0.9074`, Recall `0.9046`.
- **Multi-Task Attribute CNN (Test Split):** Location `15%` (expected near-random on synthetic uniform dermal backgrounds), Closure `65%`, Erythema `95%`, Exudate `85%`, Edema `100%`, Appearance `85%`.
- **Siamese Longitudinal Comparator (15 test pairs):** Change-detection accuracy `80%`, mean cosine similarity `0.3068`.
- **Composite OOD Gate (YCrCb + embedding + entropy):** `100%` rejection on 30 non-wound synthetic OOD samples (`30/30`), with `80%` acceptance on in-distribution test samples (`16/20`).

Visual plots generated in `datasets/reports/`: `training_curves.png`, `confusion_matrix_appearance.png`, `gradcam_sample.png`.

## 16. Limitations
- Current checkpoints are trained on a **local synthetic tissue-patch verification benchmark**, not clinical patient wounds.
- Pixel area is **uncalibrated** without a physical scale marker (ruler/fiducial).
- Location classification cannot be meaningfully inferred from cropped synthetic patches lacking anatomical context.
- Single-view 2D photos cannot detect deep tissue infection, abscess, or systemic complications.

## 17. Ethical Considerations
- Strict non-prescriptive communication (zero drug/dosage/supplement recommendations).
- Patient-reported red-flag symptoms always override reassuring image outputs.
- Informed consent checkbox, EXIF stripping, bcrypt hashing, auth-gated private imagery, audit logs, and zero redistribution of restricted datasets.

## 18. Future Enhancement
- Train GPU `EfficientNet-B0` and `U-Net++` models in Google Colab on licensed `SurgWound` + `REDSCAR` datasets.
- Add physical fiducial/coin calibration for metric area estimation (cm²).
- Integrate email-verified password reset, encrypted object storage (S3/GCS), and institutional ethics review before any clinical pilot.

## 19. Conclusion
WoundAI delivers a complete, verified, safety-oriented full-stack deep learning application linking data engineering, multi-model PyTorch inference, composite OOD safety, clinician review workflows, automated 5-page PDF reporting, and a cinematic 3D web interface.

## 20. References
See Section 4 of [dataset_survey.md](dataset_survey.md) for verified peer-reviewed citations and official dataset URLs.

---

## Semester Review Presentation Outline (10 Slides)
1. **Title & SDG Alignment** (SDG 3, 9, 10)
2. **Clinical Problem & Safety Motivation**
3. **Literature Survey & Research Gap** (`SurgWound`, `REDSCAR`, `AZH`/`FUSeg`, `DFUC`, `PIID`)
4. **System Architecture & 3D Platform Demo**
5. **Multi-Dataset Registry & Leakage-Free Preprocessing Pipeline**
6. **Deep Learning Models** (`Attention U-Net`, `Multi-Task CNN`, `Siamese CNN`, `Grad-CAM`)
7. **Image Quality Gate & Composite OOD Rejection**
8. **Live Verification Results & Honest Limitations**
9. **Patient/Doctor Dashboards & 5-Page Automated PDF Report**
10. **Privacy, Deployment Architecture & Future Clinical Roadmap**
