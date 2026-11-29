import os
from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

app = FastAPI(title="ResearchMind API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:5173",
        "http://localhost:8501",   # Streamlit
    ],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Image serving ─────────────────────────────────────────────────
# Mount the ACTUAL folder where your images live on disk.
# Run the diagnostic above to confirm which path your retriever
# returns, then set IMAGES_DIR to the root of that path.
#
# If retriever returns:  data/images/attention/fig1.png
#   → IMAGES_DIR = Path("data/images")
#   → URL becomes: /images/attention/fig1.png
#
# If retriever returns:  extracted_images/attention/fig1.png
#   → IMAGES_DIR = Path("extracted_images")
#   → URL becomes: /images/attention/fig1.png

IMAGES_DIR = Path("data/images")          # ← change this to match your actual folder
IMAGES_DIR.mkdir(parents=True, exist_ok=True)

app.mount(
    "/images",
    StaticFiles(directory=str(IMAGES_DIR)),
    name="images",
)

from api.routes import router
app.include_router(router)


@app.get("/")
def home():
    return {"message": "ResearchMind API Running"}  