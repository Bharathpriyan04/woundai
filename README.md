# WoundAI — Deep Learning-Based Intelligent Surgical Wound Monitoring System

Wound monitoring from patient smartphone photos: wound-type
classification (surgical, diabetic foot ulcer, pressure injury, venous
leg ulcer, normal/no wound, related skin condition), segmentation
overlay, structured wound attributes, infection-risk and urgency
estimation for surgical wounds, a calibrated top-3 differential,
safety-gated food/lifestyle/daily-care guidance, longitudinal change
comparison, and doctor-ready PDF reports.

> **IMPORTANT MEDICAL DISCLAIMER:** WoundAI is an educational research
> prototype and clinical decision-support concept. It is **NOT** a medical
> diagnosis, prescription, or confirmation of wound healing, and it is not
> approved for public or clinical use. Always consult a qualified
> healthcare professional for medical decisions. Reported symptoms always
> override a reassuring image analysis.

## Live demo

- **Frontend (Vercel):** https://wound-ai-platform.vercel.app
- **Backend API (Render):** https://woundai-backend-3sb4.onrender.com
  (health: https://woundai-backend-3sb4.onrender.com/api/v1/health)
- **Source:** https://github.com/Bharathpriyan04/woundai
- **Model checkpoints:** [Release `models-v1`](https://github.com/Bharathpriyan04/woundai/releases/tag/models-v1)
  (downloaded into the backend Docker image at build time)

**Free-tier limits of the live demo (honest):** the Render backend
sleeps when idle, so the first request after a pause takes ~50 s
(cold start); a single analyze request then takes ~10–17 s. The
512 MB free instance runs in **low-memory mode**: the SurgWound
attribute model, calibration, differential, quality/OOD gates, and PDF
reports work, but the legacy segmentation/Grad-CAM overlays are skipped
(they run in local/full deployments). Data is stored in **ephemeral
SQLite** and resets on every redeploy/restart — do not store anything
real in the demo. This remains a decision-support prototype, not a
medical device.

## What it does

- **Photo quality gate with retake guidance** — blurry, very dark,
  overexposed, or non-wound photos are blocked or flagged with structured,
  patient-friendly instructions ("too dark — face a window or turn on a
  light") in English, Tamil, and Hindi, instead of producing a guess.
- **Real-data attribute model (`surgwound-v1`)** — EfficientNet-B0
  multi-task network with 8 heads (location, closure, erythema, exudate,
  edema, healing status, **infection risk**, **urgency**), trained with
  rough-photo augmentation (blur, glare/shadow, angle/perspective, JPEG
  compression, lighting and skin-tone shifts), 5-view test-time
  augmentation, per-head temperature calibration, and abstention:
  low-confidence heads report **"uncertain"** rather than a forced label.
- **Wound-type probe (`wound_type_probe_v1`)** — a linear probe on the
  frozen SurgWound backbone's pooled features (no extra model/pass;
  weights ship as JSON in `trained_models/wound_type/`), trained on a
  5,070-image multi-source manifest (AZH, FUSeg, Medetec, SCIN, PIID,
  SurgWound; train/val/test 3,550/760/760). Calibrated probabilities
  (temperature 0.835), top-3 shown, **abstains below 0.60**. A union OOD
  gate (per-type embedding centroids + confident-type rescue; rejected
  only on double rejection) replaces the single surgical centroid.
  Surgical infection/urgency/healing/signs/differential are
  **suppressed** for non-surgical or uncertain types (raw values kept
  for audit) — they are surgical-site semantics and must not reassure
  for an ulcer.
- **Care guidance (remedies)** — static, versioned, guideline-sourced
  educational content (`backend/app/services/remedies.json`, 7 types ×
  green/yellow/red/unknown), selected by (wound type, displayed
  urgency) at analyze time and snapshotted into the record: food
  habits, lifestyle, do's/don'ts, red flags, when to see a doctor.
  **Safety-gated:** red urgency, OOD, or abstained/uncertain type shows
  seek-care guidance only. Content status is
  `draft_for_clinician_review` and is displayed with that flag plus an
  educational disclaimer; Tamil/Hindi detail text is pending clinician
  review (headings/labels are machine-assisted).
- **Differential ("related possibilities")** — a transparent, rule-composed
  top-3 list (e.g. normal healing vs delayed healing vs signs consistent
  with infection) with calibrated probabilities and supporting signs.
  Displayed urgency is `max(model urgency, symptom-questionnaire urgency)`:
  the model can escalate, never de-escalate below reported symptoms.
- **Assistive overlays** — Attention U-Net segmentation, Grad-CAM heatmap,
  and a Siamese longitudinal comparator. These are still trained on a
  synthetic benchmark (see Limitations) and are visual aids only.
- **Reports** — 5-page clinician PDF (urgency banner, infection risk,
  differential, quality score, QR code, clinician notes) plus a 1-page
  patient summary with traffic-light urgency and next steps, in English,
  Tamil, or Hindi.
- **Roles & privacy** — FastAPI + SQLAlchemy + JWT RBAC
  (patient/doctor/admin), bcrypt hashing, EXIF stripping, auth-gated
  private artifacts, audit logs. SQLite locally, PostgreSQL in deployment.
- **Multilingual, accessible UI** — React 18 + TypeScript + Vite +
  Tailwind, Three.js/React Three Fiber, GSAP, Framer Motion;
  English/Tamil/Hindi; reduced-motion, high-contrast, and large-text modes.

## Honest results (real data)

The attribute model is trained and evaluated on **SurgWound** (686 real
postoperative wound images; official 480 train / 69 val / 137 test split;
zero cross-split duplicate leakage found in audit). Labels were parsed
from the dataset's report text and validated against the published
distribution.

| Metric | Result |
|---|---|
| 5-fold CV mean macro-F1 (8 heads, train+val) | **0.438 ± 0.024** |
| Official test mean macro-F1 (n=137) | **0.423** (0.432 with TTA) |
| Urgency (test) | accuracy 0.832, macro-F1 0.658, red recall 4/4 (tiny n — wide confidence interval) |
| Infection risk (test) | accuracy 0.832, macro-F1 0.624, high recall 3/5 |
| Healing status (test) | macro-F1 0.668 |
| Calibration (ECE, after temperature scaling) | infection 0.135 → 0.065, urgency 0.126 → 0.081 |
| Abstention | urgency answers ~90% of cases and never confidently misses a red (predicted-or-abstained = 100% on test); infection selective accuracy 0.926 at ~69% coverage |
| Rough-photo robustness | performance holds through moderate blur/glare/compression/rotation and degrades at extremes; very dark photos are blocked by the quality gate |

**Wound-type probe results (honest):** in-distribution test (n=760)
macro-F1 **0.800**, accuracy 0.855 (val macro-F1 0.775). Per-class test
F1: diabetic foot ulcer 0.920, pressure injury 0.902, venous leg ulcer
0.825, related skin condition 0.823, surgical 0.798,
**normal/no-wound 0.533 (low-reliability, labelled as such)**.
Abstention at 0.60 keeps ~83% test coverage at 0.913 accepted accuracy.
⚠️ **Source-held-out evaluation is much weaker** — retraining without a
source and testing on it gives macro-F1 0.33 (AZH), 0.62 (FUSeg), 0.53
(Medetec), 0.76 (PIID), 0.14 (SCIN; related/normal classes are
source-defined), 0.25 (SurgWound head-level). The 0.80 figure partly
reflects source/camera cues; expect substantially lower accuracy on new
patient photos. Abstention, the union OOD gate (in-distribution pass
~97%; true-OOD rejection not yet measured on real non-wound photos),
and low-reliability labelling are load-bearing. Burn/trauma types are
not covered yet.

**Weak heads, labelled as such in the UI and reports:** exudate
(macro-F1 0.159), edema (0.265), closure (0.241), and location (0.325)
mostly predict the majority class and are presented as
low-reliability/uncertain. Earlier synthetic-benchmark numbers
(e.g. Dice 0.906, erythema 95%) were non-clinical verification only and
are **not** performance claims; the synthetic-trained segmentation /
Grad-CAM / comparator modules remain assistive overlays.

## Local quick start

Project root on the development machine: `D:\DL project`
(adjust paths to wherever you cloned/copied it).

### Backend (FastAPI + PyTorch)

```powershell
cd "D:\DL project\backend"
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

Health check: `http://127.0.0.1:8000/api/v1/health` ·
OpenAPI docs: `http://127.0.0.1:8000/docs`

The SurgWound checkpoint is loaded from
`trained_models\surgwound_v1\final_best.pt` (override with the
`SURGWOUND_CHECKPOINT` environment variable). If it is missing, the
backend falls back gracefully and reports the model status in
`/api/v1/health`.

### Frontend (React + Vite)

```powershell
cd "D:\DL project\frontend"
npm install
npm run dev
```

Open `http://localhost:5173`.

### Local demo mode

Demo accounts are seeded only when `DEMO_MODE=true` (the local default).
Create your own accounts through the register flow, or enable demo mode
locally and check the seed code for the demo users — **demo credentials
are intentionally not published in this README, and demo mode must stay
off (`DEMO_MODE=false`) in any public deployment** (`render.yaml`
already defaults it off).

### Tests

```powershell
cd "D:\DL project"
pytest tests/test_surgwound_integration.py tests/test_pdf_reports.py -q
cd frontend; npm test; npm run build
```

### Docker Compose (local)

```powershell
cd "D:\DL project"
docker compose up --build
```

Frontend `http://localhost:5173`, backend `http://localhost:8000`.
Compose defaults are for local development only (demo mode on, localhost
CORS); override `DEMO_MODE` / `CORS_ORIGINS` for anything public.

## Training reproducibility

- **SurgWound attribute model:** self-downloading Colab notebook
  (T4 GPU → Run all: rough-photo augmentation ablation + 5-fold CV +
  final official-test evaluation, ~1.5–2.5 h). It downloads the three
  `*_report.json` files (~55 MB) from Hugging Face
  (`xuxuxuxuxu/SurgWound`), parses labels, and trains EfficientNet-B0 at
  224×224 with class-weighted loss (infection/urgency heads weighted ×2).
  Keep the resulting `final_best.pt` + results archive; place the
  checkpoint at `trained_models\surgwound_v1\final_best.pt` with its
  `config.json` (temperatures/thresholds).
- **Synthetic benchmark pipeline** (segmentation/comparator verification
  only, non-clinical):

```powershell
cd "D:\DL project"
python -m deep_learning.preprocessing.generate_synthetic_dataset
python -m deep_learning.preprocessing.pipeline
python -m deep_learning.training.train_all
pytest tests/test_end_to_end.py -v
```

## Deployment

See [docs/deployment.md](docs/deployment.md). In short: backend on
Render via `render.yaml` (Docker, free tier, ephemeral SQLite at
`/tmp/woundai.db` — data resets on redeploy; set `DATABASE_URL` to an
external PostgreSQL URL for persistence; health check
`/api/v1/health`; set `CORS_ORIGINS` to your real frontend origin in the
Render dashboard — it is `sync: false`, never committed; `DEMO_MODE`
defaults to `false`), frontend on Vercel (`frontend/vercel.json`,
`VITE_API_URL` pointing at the backend). Checkpoint binaries are not in
git; the Docker build downloads them from the
[`models-v1` GitHub Release](https://github.com/Bharathpriyan04/woundai/releases/tag/models-v1)
(`final_best.pt` ~17 MB plus the three legacy assistive checkpoints).
Live URLs and free-tier limits are listed under "Live demo" above;
pushing to `main` auto-deploys both the Vercel frontend and the Render
backend.

## Dataset attribution

SurgWound is used under **CC-BY-SA 4.0** (attribution + share-alike):
Xu et al., SurgWound-Bench, *npj Digital Medicine* 2026,
doi:10.1038/s41746-026-02791-3 (arXiv:2508.15189); dataset:
https://huggingface.co/datasets/xuxuxuxuxu/SurgWound. Images are
social-media-sourced and surgeon-annotated; no patient IDs or skin-tone
metadata are provided, which limits subgroup analysis. A registry of 10
candidate wound datasets with licenses/access status is maintained in
`datasets/dataset_registry/`.

## Limitations & pending work

- Decision-support prototype for demo/viva only — **not** for public or
  clinical use.
- OOD gate thresholds are provisional (per-type centroid thresholds from
  validation percentiles; true-OOD rejection unmeasured); recalibration
  with ~50 real rough/non-wound phone photos is pending.
- Wound-type probe is in-distribution-validated only (see source-held-out
  caveat above); several training sources state no licence (research
  use / cite-only) and Medetec/SCIN carry their own terms — check before
  any commercial use. Care-guidance content and Tamil/Hindi strings are
  draft pending clinician review.
- External validation pending: REDSCAR (394 real patient smartphone
  photos) access is email-request only and not yet granted; it would also
  enable real-mask segmentation fine-tuning.
- Tamil/Hindi strings added with the differential/report features are
  machine-assisted and pending clinician/native review (the patient PDF
  says so).
- Segmentation, Grad-CAM, and longitudinal comparator remain
  synthetic-trained assistive overlays; pixel area is uncalibrated
  (no scale marker), so area trends are relative only.
- Weak attribute heads (exudate/edema/closure/location) need more data
  before they can be presented as reliable.

## Documentation

- [Architecture](docs/architecture.md)
- [Dataset survey & citations](docs/dataset_survey.md)
- [API documentation](docs/API_documentation.md)
- [Deployment guide (Render + Vercel)](docs/deployment.md)
- [Academic report](docs/academic_report.md) — note: its metrics section
  describes the earlier synthetic benchmark; see "Honest results" above
  for current real-data numbers.
