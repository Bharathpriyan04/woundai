# Deployment Guide (Render + Vercel, free SQLite)

> **Status Note:** Deployment configurations are complete and verified locally. Live cloud deployment requires authenticated Render/Vercel credentials (not present inside this local environment).

## 1. Backend on Render (free, ephemeral SQLite)

1. Push the project root (`D:\DL project`) to a GitHub repository (ensure `.gitignore` excludes `storage/`, `.env`, and restricted datasets — but **not** `trained_models/surgwound_v1/final_best.pt`, which ships inside the Docker image; see checkpoint note below).
2. In Render Dashboard → **New** → **Blueprint** → select the repository. Render reads `render.yaml` automatically:
   - Builds `docker/Dockerfile.backend`
   - No database service: `DATABASE_URL=sqlite:////tmp/woundai.db` (ephemeral — data resets on redeploy/restart; Render's one free PostgreSQL is used by another project). For persistent data, override `DATABASE_URL` in the dashboard with an external PostgreSQL URL (e.g. Neon/Supabase); the backend supports both.
   - Auto-generates `JWT_SECRET_KEY`
   - Configures health check at `/api/v1/health`
3. Set `CORS_ORIGINS` in the Render dashboard to your deployed frontend origin(s), comma-separated (e.g. `https://woundai.vercel.app`). `render.yaml` declares it `sync: false`, so Render prompts for it and it is never committed. `DEMO_MODE` defaults to `false` in `render.yaml`; keep it off for any public deploy.
   - Checkpoint shipping: `docker/Dockerfile.backend` copies `trained_models/` into the image, including `surgwound_v1/final_best.pt` (~17 MB) + `config.json`; `SURGWOUND_CHECKPOINT` points at `/app/trained_models/surgwound_v1/final_best.pt`. The checkpoint is not downloaded at runtime — it must be present in the repository/build context (or switch to Git LFS / a release asset with a build-time download).
   - Optional: set `WOUNDAI_PUBLIC_BASE_URL` to the public frontend URL so report QR codes link to `<base>/records/<id>`.

## 2. Frontend on Vercel

1. In Vercel Dashboard → **Add New Project** → import repository.
2. Set **Root Directory** to `frontend`.
3. `frontend/vercel.json` automatically configures `npm run build`, output directory `dist`, and SPA rewrites.
4. Set environment variable:
   - `VITE_API_URL=https://<your-render-service>.onrender.com`
5. Deploy and verify `/`, `/analyze`, `/patient`, `/doctor`, and `/research`.

## 3. Local Docker Compose

```bash
docker compose up --build
```
- Frontend: `http://localhost:5173`
- Backend: `http://localhost:8000`

## 4. Clinical Safety Before Any Real Patient Use

Local development defaults to `DEMO_MODE=true`; `render.yaml` sets `DEMO_MODE=false` for deployment. The attribute model is now trained on SurgWound (686 real images, CC-BY-SA 4.0; test macro-F1 0.423 — see README "Honest results"), but this remains a decision-support prototype. Before any real patient pilot: keep `DEMO_MODE` off, add email-verified auth, enforce HTTPS, complete institutional ethics approval, recalibrate the OOD gate on real non-wound photos, obtain external validation (e.g. REDSCAR), and review Tamil/Hindi translations.

> Auto-deploy: Vercel project `wound-ai-platform` is Git-connected to
> `Bharathpriyan04/woundai` (production branch `main`, root directory
> `frontend`); pushes to `main` deploy automatically. Verified 2026-12-27.
