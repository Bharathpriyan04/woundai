# REST API Documentation (`/api/v1`)

Interactive Swagger UI is served live at `http://127.0.0.1:8000/docs`.

| Method | Endpoint | Auth | Description |
|---|---|---|---|
| GET | `/api/v1/health` | Public | Server & PyTorch model load health check |
| GET | `/api/v1/datasets` | Public | Master dataset registry & preprocessing audit report |
| GET | `/api/v1/models/info` | Public | Active model version & actual evaluation metrics |
| GET | `/api/v1/education` | Public | Non-prescriptive recovery & warning-sign guidance |
| POST | `/api/v1/auth/register` | Public | Register patient or doctor account |
| POST | `/api/v1/auth/login` | Public | Obtain JWT access token |
| POST | `/api/v1/auth/password-reset` | Public | Prototype password reset (blocks demo accounts) |
| GET | `/api/v1/auth/me` | Bearer | Current user profile & assigned doctor |
| POST | `/api/v1/images/quality-check` | Bearer | Pre-upload resolution/blur/exposure validation |
| POST | `/api/v1/records/analyze` | Bearer | Consent-gated upload + real PyTorch inference |
| GET | `/api/v1/records` | Bearer | List records (patient-scoped or all for doctor/admin) |
| GET | `/api/v1/records/{id}` | Bearer | Get single monitoring record (ownership checked) |
| DELETE | `/api/v1/records/{id}` | Bearer | Delete record and private image files |
| POST | `/api/v1/records/compare` | Bearer | Siamese longitudinal image comparison & diff heatmap |
| PUT | `/api/v1/records/{id}/review` | Doctor/Admin | Clinician review status, notes & flag |
| POST | `/api/v1/questionnaires` | Bearer | Save symptom questionnaire + red-flag safety alert |
| POST | `/api/v1/reports/generate` | Bearer | Generate 5-page ReportLab PDF report |
| GET | `/api/v1/reports` | Bearer | List generated PDF reports |
| GET | `/api/v1/reports/{id}/download?token=` | Token | Download private PDF report |
| GET | `/api/v1/artifacts/{filename}?token=` | Token | Auth-gated private PNG artifact download |
| GET | `/api/v1/admin/audit-logs` | Doctor/Admin | Recent security & activity audit log |
