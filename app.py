"""
app.py
======
FastAPI server untuk integrasi model klasifikasi Smart Environment dengan
simulasi IoT (Wokwi) maupun dashboard monitoring real-time.

Menjalankan server:
    uvicorn app:app --host 0.0.0.0 --port 8000 --reload

Dashboard:
    http://localhost:8000/

Dokumentasi interaktif:
    http://localhost:8000/docs
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

# --------------------------------------------------------------------------- #
# Konfigurasi
# --------------------------------------------------------------------------- #
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model_environment.joblib"
DASHBOARD_PATH = BASE_DIR / "dashboard.html"

FEATURES = ["temperature", "humidity", "air_quality_ppm"]
HISTORY_LIMIT = 20

RECOMMENDATIONS = {
    "Nyaman": "Kondisi ruangan optimal. Pertahankan sirkulasi udara saat ini.",
    "Kurang Nyaman": (
        "Ruangan mulai pengap/hangat. Disarankan membuka jendela atau "
        "menyalakan kipas/ventilasi."
    ),
    "Buruk": (
        "PERINGATAN: Kualitas udara buruk! Segera nyalakan exhaust fan dan "
        "keluar ruangan sementara."
    ),
}

LED_STATUS = {
    "Nyaman": "GREEN",
    "Kurang Nyaman": "YELLOW",
    "Buruk": "RED",
}

BUZZER_STATUS = {
    "Nyaman": False,
    "Kurang Nyaman": False,
    "Buruk": True,
}

# State runtime server (disimpan di memori, hilang saat server restart)
model: Any = None
model_name: str = "unknown"
model_classes: list[str] = []
latest_reading: dict[str, Any] | None = None
prediction_history: list[dict[str, Any]] = []


# --------------------------------------------------------------------------- #
# Skema request / response
# --------------------------------------------------------------------------- #
class SensorPayload(BaseModel):
    """Payload data sensor yang dikirim oleh perangkat IoT atau dashboard."""

    temperature: float = Field(
        ...,
        ge=-50,
        le=100,
        description="Suhu ruangan dalam derajat Celsius",
        examples=[28.5],
    )
    humidity: float = Field(
        ...,
        ge=0,
        le=100,
        description="Kelembapan relatif dalam persen",
        examples=[68.0],
    )
    air_quality_ppm: int = Field(
        ...,
        ge=0,
        le=100000,
        description="Kadar polutan/kualitas udara dalam ppm (semakin tinggi semakin buruk)",
        examples=[450],
    )


class PredictionResponse(BaseModel):
    condition: str = Field(..., description="Hasil prediksi kondisi ruangan")
    confidence: float = Field(..., description="Probabilitas prediksi tertinggi (%)")
    led_status: str = Field(..., description="Status LED indikator: GREEN/YELLOW/RED")
    buzzer: bool = Field(..., description="Status buzzer: aktif jika kondisi Buruk")
    recommendation: str = Field(..., description="Rekomendasi tindakan bagi pengguna")


# --------------------------------------------------------------------------- #
# Lifespan: load model saat startup
# --------------------------------------------------------------------------- #
@asynccontextmanager
async def lifespan(_: FastAPI):
    global model, model_name, model_classes

    if not MODEL_PATH.exists():
        raise RuntimeError(
            f"File model tidak ditemukan: {MODEL_PATH}. "
            "Jalankan `python train_model.py` terlebih dahulu."
        )

    artifact = joblib.load(MODEL_PATH)

    # Mendukung artifact berbentuk dict (hasil train_model.py) maupun estimator murni.
    if isinstance(artifact, dict) and "model" in artifact:
        model = artifact["model"]
        model_name = str(artifact.get("model_name", "unknown"))
        model_classes = [str(label) for label in artifact.get("classes", [])]
    else:
        model = artifact
        model_name = type(artifact).__name__
        model_classes = [str(label) for label in getattr(artifact, "classes_", [])]

    if not model_classes:
        model_classes = [str(label) for label in model.classes_]

    print(f"[INFO] Model berhasil dimuat: {model_name}")
    print(f"[INFO] Kelas model          : {model_classes}")
    yield

    model = None
    model_classes = []
    print("[INFO] Server dimatikan, model dilepas dari memori.")


# --------------------------------------------------------------------------- #
# Inisialisasi aplikasi & CORS
# --------------------------------------------------------------------------- #
app = FastAPI(
    title="Smart Environment Prediction API",
    description=(
        "API prediksi kondisi ruangan (Nyaman / Kurang Nyaman / Buruk) "
        "berdasarkan suhu, kelembapan, dan kualitas udara. "
        "Dilengkapi dashboard monitoring real-time untuk simulasi IoT Wokwi."
    ),
    version="1.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # izinkan dashboard/browser maupun perangkat eksternal
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------------------------------- #
# Helper
# --------------------------------------------------------------------------- #
def _predict_condition(payload: SensorPayload) -> tuple[str, float]:
    """Menjalankan prediksi dan menghitung confidence (%)."""
    # Gunakan DataFrame dengan nama kolom yang sama seperti saat training
    # agar tidak memicu warning "X does not have valid feature names".
    features = pd.DataFrame(
        [[
            payload.temperature,
            payload.humidity,
            payload.air_quality_ppm,
        ]],
        columns=FEATURES,
    )

    prediction = str(model.predict(features)[0])
    probabilities = model.predict_proba(features)[0]
    classes = [str(label) for label in model.classes_]

    if prediction in classes:
        confidence = float(probabilities[classes.index(prediction)]) * 100
    else:  # pengaman jika label tidak dikenal
        confidence = float(max(probabilities)) * 100

    return prediction, round(confidence, 1)


# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #
@app.get("/health", tags=["Monitoring"])
def health_check() -> dict[str, Any]:
    """Mengecek status server dan kesiapan model."""
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "model_name": model_name,
        "features": FEATURES,
        "classes": model_classes,
        "history_size": len(prediction_history),
        "history_limit": HISTORY_LIMIT,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict(payload: SensorPayload) -> PredictionResponse:
    """
    Menerima data sensor dan mengembalikan hasil prediksi kondisi ruangan
    beserta kendali aktuator (LED & buzzer) dan rekomendasi.
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model belum dimuat.")

    condition, confidence = _predict_condition(payload)

    if condition not in RECOMMENDATIONS:
        raise HTTPException(
            status_code=500,
            detail=f"Model menghasilkan kelas tidak dikenal: {condition}",
        )

    response = PredictionResponse(
        condition=condition,
        confidence=confidence,
        led_status=LED_STATUS[condition],
        buzzer=BUZZER_STATUS[condition],
        recommendation=RECOMMENDATIONS[condition],
    )

    # Simpan pembacaan ke riwayat (maksimal 20 data) dengan waktu lokal.
    local_time = datetime.now()
    entry = {
        "timestamp": local_time.strftime("%H:%M:%S"),
        "timestamp_iso": local_time.isoformat(timespec="seconds"),
        "temperature": payload.temperature,
        "humidity": payload.humidity,
        "air_quality_ppm": payload.air_quality_ppm,
        **response.model_dump(),
    }

    global latest_reading
    latest_reading = entry
    prediction_history.append(entry)
    if len(prediction_history) > HISTORY_LIMIT:
        del prediction_history[:-HISTORY_LIMIT]

    return response


@app.get("/latest", tags=["Monitoring"])
def get_latest() -> dict[str, Any]:
    """
    Menampilkan data sensor dan hasil prediksi terakhir beserta riwayat
    20 pembacaan terakhir. Berguna untuk polling dashboard real-time.

    `history` diurutkan dari data paling lama ke paling baru agar siap
    dipakai langsung sebagai sumbu waktu pada grafik.
    """
    if latest_reading is None:
        return {
            "status": "waiting",
            "message": "Belum ada data prediksi yang masuk.",
            "data": None,
            "history": [],
            "history_limit": HISTORY_LIMIT,
        }

    return {
        "status": "ok",
        "message": "Data sensor dan prediksi terakhir.",
        "data": latest_reading,
        "history": list(prediction_history),
        "history_limit": HISTORY_LIMIT,
    }


def _dashboard_response() -> FileResponse:
    """Mengirim dashboard.html sebagai halaman HTML."""
    if not DASHBOARD_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="File dashboard.html tidak ditemukan.",
        )

    return FileResponse(
        DASHBOARD_PATH,
        media_type="text/html",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/", include_in_schema=False)
def root() -> FileResponse:
    """Menyajikan dashboard monitoring real-time."""
    return _dashboard_response()


@app.get("/dashboard", include_in_schema=False)
def dashboard() -> FileResponse:
    """Alias untuk mengakses dashboard monitoring real-time."""
    return _dashboard_response()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)
