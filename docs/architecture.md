# System Architecture, Database ER Diagram & ML Pipeline

## 1. High-Level Architecture

```mermaid
flowchart LR
    U["Patient / Clinician Browser"] --> FE["React + TS + Vite + 3D Three.js"]
    FE -->|"REST + JWT Bearer"| API["FastAPI Backend"]
    API --> QG["Quality Gate & EXIF Strip"]
    QG --> ENG["PyTorch Inference Engine"]
    ENG --> UNET["Attention U-Net (Seg)"]
    ENG --> MT["Multi-Task CNN (Attrs)"]
    ENG --> OOD["Composite OOD Gate"]
    ENG --> CAM["Grad-CAM Explainer"]
    ENG --> SIAM["Siamese Comparator"]
    API --> DB[("SQLite / PostgreSQL")]
    API --> ST["Private Auth-Gated Storage"]
    API --> PDF["ReportLab 5-Page PDF Engine"]
```

## 2. Database Entity-Relationship Diagram

```mermaid
erDiagram
    USERS ||--o| PATIENT_PROFILES : "has"
    USERS ||--o| DOCTOR_PROFILES : "has"
    DOCTOR_PROFILES ||--o{ PATIENT_PROFILES : "assigned_to"
    PATIENT_PROFILES ||--o{ MONITORING_RECORDS : "owns"
    MONITORING_RECORDS ||--o| QUESTIONNAIRE_RESPONSES : "links"
    MONITORING_RECORDS ||--o{ GENERATED_REPORTS : "exports"
    USERS ||--o{ AUDIT_LOGS : "triggers"
```

## 3. Inference & Safety Pipeline

```mermaid
flowchart TD
    A["Uploaded Image"] --> B["Format, Size & Corruption Check"]
    B -->|Invalid| R1["quality_rejected"]
    B -->|Valid| C["EXIF Strip + Blur / Exposure / Resolution Check"]
    C -->|Poor Quality| R1
    C -->|Acceptable| D["Attention U-Net + Multi-Task CNN"]
    D --> E["Composite OOD Gate (Cosine Sim + Entropy + YCrCb Skin Subspace)"]
    E -->|Out-of-Domain| R2["ood_rejected (Safe Unknown Message)"]
    E -->|In-Domain| F["Overlay + Grad-CAM + Pixel Area + Attributes"]
    F --> G["Save Private Record + Clinician Review Queue"]
```
