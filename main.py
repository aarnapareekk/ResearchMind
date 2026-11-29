import os
from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from api.routes import router

app = FastAPI(title="ResearchMind API")

# ── CORS ──────────────────────────────────────────────────────────
# Allow the React frontend (localhost:3000) to call this API.
# Without this the browser blocks every request with a CORS error.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",   # React / Vite dev server
        "http://localhost:5173",   # Vite default port
    ],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Static image serving ──────────────────────────────────────────
# Mounts the extracted_images folder so the frontend can fetch
# images via:  http://localhost:8000/images/attention/fig1.png
# This completely replaces the terminal pixel-art rendering.
IMAGES_DIR = Path("extracted_images")
IMAGES_DIR.mkdir(exist_ok=True)

app.mount(
    "/images",
    StaticFiles(directory=str(IMAGES_DIR)),
    name="images",
)

app.include_router(router)


@app.get("/")
def home():
    return {"message": "ResearchMind API Running"}