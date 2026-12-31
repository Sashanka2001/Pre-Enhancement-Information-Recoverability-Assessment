from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware

MODEL_PATH = Path("models/best_recoverability_pipeline_randomforest.joblib")

app = FastAPI(title="Facial Recoverability API (J26-COM-027)")

# Allow local frontend dev servers later in Phase 2
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

rf_pipe = joblib.load(MODEL_PATH)
FEATURE_COLS = list(rf_pipe.feature_names_in_)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": True,
        "expected_features": len(FEATURE_COLS),
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")

    # Next step: call features.py to extract the 34 IQ + 17 MediaPipe features
    return {
        "filename": file.filename,
        "bytes_received": len(image_bytes),
        "message": "Ready to wire features.py",
    }