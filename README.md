---
title: PotholeVision YOLOv8
emoji: 🛣️
colorFrom: yellow
colorTo: slate
sdk: docker
app_port: 7860
---

# PotholeVision — YOLOv8 Pothole Detection Web App

A Flask + Ultralytics YOLOv8n web application for road pothole detection, trained on the `archive (1)` dataset (`1.000` Precision, `0.674` Recall, `0.776` mAP@50) and packaged for cloud deployment.

## Project Structure

- `app.py` — Production Flask server & REST API (`/`, `/api/health`, `/api/samples`, `/api/predict`)
- `weights/best.pt` — Trained YOLOv8n pothole detection model (`6.5 MB`)
- `templates/index.html` & `static/` — Responsive upload UI, confidence/resolution controls, bounding-box table, and sample images
- `Dockerfile`, `requirements.txt`, `Procfile`, `render.yaml`, `railway.toml` — Cloud deployment configurations
- `train_pothole_yolo.py` & `predict_pothole.py` — Training and CLI inference scripts

---

## Option 1: Deploy Free on Hugging Face Spaces (Recommended for ML Apps)

Hugging Face Spaces provides **16 GB RAM** on the free CPU tier, which runs PyTorch + YOLO comfortably.

1. Create a new Space at [huggingface.co/new-space](https://huggingface.co/new-space) and select **Docker** (Blank) as the SDK.
2. Push this folder to your Space repository (this `README.md` already includes the `sdk: docker` and `app_port: 7860` metadata):
   ```powershell
   git init
   git add .
   git commit -m "Deploy PotholeVision YOLOv8 web app"
   git remote add space https://huggingface.co/spaces/<your-username>/<your-space-name>
   git push space main
   ```
3. Wait for the Docker build to finish — your live public URL will appear automatically.

---

## Option 2: Deploy on Render (Docker Blueprint)

1. Push this repository to GitHub (`.gitignore` automatically excludes the large `archive (1)/` dataset and `.venv/`).
2. Go to [dashboard.render.com](https://dashboard.render.com) → **New** → **Blueprint** (or **Web Service** → **Docker**).
3. Connect your GitHub repo — Render detects `render.yaml` and `Dockerfile` automatically and configures `/api/health`.

---

## Option 3: Deploy on Railway

1. Push this repository to GitHub (or install the Railway CLI).
2. Create a new project on [railway.app](https://railway.app) from your GitHub repo — Railway reads `railway.toml` and builds `Dockerfile` automatically.

---

## Run Locally

```powershell
.\.venv\Scripts\python.exe app.py
```
Then open `http://127.0.0.1:5000` in your browser.
