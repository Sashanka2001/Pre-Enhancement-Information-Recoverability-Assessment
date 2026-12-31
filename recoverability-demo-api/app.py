from pathlib import Path
import joblib
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from features import extract_features

MODEL_PATH = Path(__file__).resolve().parent / "models" / "best_recoverability_pipeline_randomforest.joblib"

app = FastAPI(title="Facial Recoverability API (J26-COM-027)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

rf_pipe = joblib.load(MODEL_PATH)
FEATURE_COLS = list(getattr(rf_pipe, "feature_names_in_", []))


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
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        features_df, meta = extract_features(image_bytes, FEATURE_COLS or None)
        raw_score = float(rf_pipe.predict(features_df)[0])
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc

    bounded_score = float(np.clip(raw_score, 0.0, 100.0))

    return {
        "filename": file.filename,
        "recoverability_score": round(bounded_score, 4),
        "raw_prediction": round(raw_score, 4),
        "face_detected": meta["face_detected"],
        "landmark_count": meta["landmark_count"],
        "geometry_missing": meta["geometry_missing"],
        "disclaimer": "Baseline inference estimate; not a ground-truth restoration metric.",
    }