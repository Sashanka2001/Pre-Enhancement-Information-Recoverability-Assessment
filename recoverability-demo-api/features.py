from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew
from skimage.feature import graycomatrix, graycoprops

IQ_COLS = [
    "laplacian_variance",
    "gradient_mean",
    "gradient_std",
    "tenengrad",
    "high_frequency_energy",
    "estimated_noise_std",
    "estimated_noise_variance",
    "mean_intensity",
    "median_intensity",
    "min_intensity",
    "max_intensity",
    "underexposed_ratio",
    "overexposed_ratio",
    "intensity_skewness",
    "intensity_kurtosis",
    "rms_contrast",
    "intensity_std",
    "percentile_contrast",
    "image_entropy",
    "edge_density",
    "image_area",
    "texture_contrast",
    "texture_homogeneity",
    "texture_energy",
    "texture_correlation",
    "mean_blue",
    "mean_green",
    "mean_red",
    "mean_hue",
    "mean_saturation",
    "mean_value",
    "mean_lab_l",
    "mean_lab_a",
    "mean_lab_b",
]

MP_COLS = [
    "face_detected",
    "landmark_count",
    "inter_ocular_dist",
    "inner_eye_dist",
    "inner_to_outer_eye_ratio",
    "face_height_dist",
    "face_width_dist",
    "face_aspect_ratio",
    "face_height_to_eye_ratio",
    "face_width_to_eye_ratio",
    "nose_length_dist",
    "nose_width_dist",
    "nose_to_eye_ratio",
    "mouth_width_dist",
    "mouth_opening_dist",
    "mouth_width_to_eye_ratio",
    "bilateral_symmetry_score",
]

GEOM_COLS = [c for c in MP_COLS if c not in ("face_detected", "landmark_count")]

# MediaPipe FaceMesh indices
LEFT_OUTER_EYE = 33
RIGHT_OUTER_EYE = 263
LEFT_INNER_EYE = 133
RIGHT_INNER_EYE = 362
NOSE_TIP = 1
NOSE_LEFT = 48
NOSE_RIGHT = 278
MOUTH_LEFT = 61
MOUTH_RIGHT = 291
UPPER_LIP = 13
LOWER_LIP = 14
FOREHEAD = 10
CHIN = 152


def decode_image(image_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image bytes.")
    return img


def _shannon_entropy(gray_u8: np.ndarray) -> float:
    hist = cv2.calcHist([gray_u8], [0], None, [256], [0, 256]).ravel()
    probs = hist / max(hist.sum(), 1.0)
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log2(probs)))


def extract_iq_features(img_bgr: np.ndarray) -> dict[str, float]:
    h, w = img_bgr.shape[:2]
    gray_u8 = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray = gray_u8.astype(np.float64)

    lap = cv2.Laplacian(gray_u8, cv2.CV_64F)
    gx = cv2.Sobel(gray_u8, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_u8, cv2.CV_64F, 0, 1, ksize=3)
    grad_mag = np.hypot(gx, gy)
    tenengrad = float(np.mean(gx**2 + gy**2))

    fft_shift = np.fft.fftshift(np.fft.fft2(gray))
    mag_spec = np.abs(fft_shift)
    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    high_mask = ((yy - cy) ** 2 + (xx - cx) ** 2) > (min(h, w) * 0.15) ** 2
    hf_energy = float(np.sum(mag_spec[high_mask] ** 2) / max(np.sum(mag_spec**2), 1e-8))

    # MAD-based noise estimate on Laplacian
    mad = np.median(np.abs(lap - np.median(lap)))
    noise_std = float(mad / 0.6745)

    edges = cv2.Canny(gray_u8, 100, 200)
    flat_gray = gray.ravel()

    q_vals = np.quantile(gray_u8, [0.05, 0.95])
    glcm = graycomatrix(
        (gray_u8 // 4).astype(np.uint8),
        distances=[1],
        angles=[0],
        levels=64,
        symmetric=True,
        normed=True,
    )

    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV).astype(np.float64)
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float64)

    return {
        "laplacian_variance": float(np.var(lap)),
        "gradient_mean": float(np.mean(grad_mag)),
        "gradient_std": float(np.std(grad_mag)),
        "tenengrad": tenengrad,
        "high_frequency_energy": hf_energy,
        "estimated_noise_std": noise_std,
        "estimated_noise_variance": float(noise_std**2),
        "mean_intensity": float(np.mean(gray_u8)),
        "median_intensity": float(np.median(gray_u8)),
        "min_intensity": float(np.min(gray_u8)),
        "max_intensity": float(np.max(gray_u8)),
        "underexposed_ratio": float(np.mean(gray_u8 < 20)),
        "overexposed_ratio": float(np.mean(gray_u8 > 235)),
        "intensity_skewness": float(skew(flat_gray, bias=False)) if flat_gray.size > 2 else 0.0,
        "intensity_kurtosis": float(kurtosis(flat_gray, bias=False)) if flat_gray.size > 3 else 0.0,
        "rms_contrast": float(np.sqrt(np.mean((gray / 255.0 - np.mean(gray / 255.0)) ** 2))),
        "intensity_std": float(np.std(gray_u8)),
        "percentile_contrast": float(q_vals[1] - q_vals[0]),
        "image_entropy": _shannon_entropy(gray_u8),
        "edge_density": float(np.mean(edges > 0)),
        "image_area": float(h * w),
        "texture_contrast": float(graycoprops(glcm, "contrast")[0, 0]),
        "texture_homogeneity": float(graycoprops(glcm, "homogeneity")[0, 0]),
        "texture_energy": float(graycoprops(glcm, "energy")[0, 0]),
        "texture_correlation": float(graycoprops(glcm, "correlation")[0, 0]),
        "mean_blue": float(np.mean(img_bgr[:, :, 0])),
        "mean_green": float(np.mean(img_bgr[:, :, 1])),
        "mean_red": float(np.mean(img_bgr[:, :, 2])),
        "mean_hue": float(np.mean(hsv[:, :, 0])),
        "mean_saturation": float(np.mean(hsv[:, :, 1])),
        "mean_value": float(np.mean(hsv[:, :, 2])),
        "mean_lab_l": float(np.mean(lab[:, :, 0])),
        "mean_lab_a": float(np.mean(lab[:, :, 1])),
        "mean_lab_b": float(np.mean(lab[:, :, 2])),
    }


def _empty_mp_row() -> dict[str, float]:
    row = {"face_detected": 0.0, "landmark_count": 0.0}
    for col in GEOM_COLS:
        row[col] = np.nan
    return row


def extract_mediapipe_features(img_bgr: np.ndarray) -> dict[str, float]:
    try:
        import mediapipe as mp
    except Exception:
        return _empty_mp_row()

    mp_face_mesh = getattr(getattr(mp, "solutions", None), "face_mesh", None)
    if mp_face_mesh is None:
        return _empty_mp_row()

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w = img_bgr.shape[:2]

    with mp_face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=False,
        min_detection_confidence=0.5,
    ) as face_mesh:
        res = face_mesh.process(img_rgb)

    if not res.multi_face_landmarks:
        return _empty_mp_row()

    lms = res.multi_face_landmarks[0].landmark
    pts = np.array([[lm.x * w, lm.y * h] for lm in lms], dtype=np.float64)

    def dist(a: int, b: int) -> float:
        return float(np.linalg.norm(pts[a] - pts[b]))

    inter_ocular = dist(LEFT_OUTER_EYE, RIGHT_OUTER_EYE)
    inner_eye = dist(LEFT_INNER_EYE, RIGHT_INNER_EYE)
    face_h = dist(FOREHEAD, CHIN)
    face_w = max(float(np.max(pts[:, 0]) - np.min(pts[:, 0])), 1e-6)
    nose_len = dist(FOREHEAD, NOSE_TIP)
    nose_w = dist(NOSE_LEFT, NOSE_RIGHT)
    mouth_w = dist(MOUTH_LEFT, MOUTH_RIGHT)
    mouth_open = dist(UPPER_LIP, LOWER_LIP)

    eye_denom = max(inter_ocular, 1e-6)
    mid_x = (pts[LEFT_INNER_EYE, 0] + pts[RIGHT_INNER_EYE, 0]) / 2.0
    sym_err = float(np.mean(np.abs((pts[:, 0] - mid_x) + (pts[:, 0] - mid_x)[::-1])))
    symmetry_score = float(np.clip(1.0 - sym_err / max(face_w, 1e-6), 0.0, 1.0))

    return {
        "face_detected": 1.0,
        "landmark_count": float(len(pts)),
        "inter_ocular_dist": inter_ocular,
        "inner_eye_dist": inner_eye,
        "inner_to_outer_eye_ratio": float(inner_eye / eye_denom),
        "face_height_dist": face_h,
        "face_width_dist": face_w,
        "face_aspect_ratio": float(face_h / face_w),
        "face_height_to_eye_ratio": float(face_h / eye_denom),
        "face_width_to_eye_ratio": float(face_w / eye_denom),
        "nose_length_dist": nose_len,
        "nose_width_dist": nose_w,
        "nose_to_eye_ratio": float(nose_len / eye_denom),
        "mouth_width_dist": mouth_w,
        "mouth_opening_dist": mouth_open,
        "mouth_width_to_eye_ratio": float(mouth_w / eye_denom),
        "bilateral_symmetry_score": symmetry_score,
    }


def extract_features(
    image_bytes: bytes,
    feature_cols: list[str] | None = None,
) -> tuple[pd.DataFrame, dict]:
    cols = feature_cols if feature_cols is not None else (IQ_COLS + MP_COLS)
    img_bgr = decode_image(image_bytes)

    row: dict[str, float] = {}
    row.update(extract_iq_features(img_bgr))
    row.update(extract_mediapipe_features(img_bgr))

    df = pd.DataFrame([row]).reindex(columns=cols)
    meta = {
        "face_detected": bool(row.get("face_detected", 0.0) == 1.0),
        "landmark_count": int(row.get("landmark_count", 0.0) or 0),
        "geometry_missing": bool(df[GEOM_COLS].isna().any(axis=1).iloc[0]),
    }
    return df, meta