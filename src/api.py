"""
FastAPI application untuk serving model prediksi harga rumah.
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional
import numpy as np

from src.predict import predict, load_model
from src.monitoring import (
    log_system_metrics,
    track_prediction_time,
    request_tracker,
    get_system_metrics,
)
from src.logger import api_logger as logger


# --- Pydantic Models ---
class HouseFeatures(BaseModel):
    """Schema input fitur rumah untuk prediksi."""
    MSSubClass: int = Field(default=60, description="Tipe bangunan")
    LotArea: int = Field(default=8450, description="Luas tanah (sqft)")
    OverallQual: int = Field(default=7, ge=1, le=10, description="Kualitas keseluruhan (1-10)")
    OverallCond: int = Field(default=5, ge=1, le=10, description="Kondisi keseluruhan (1-10)")
    YearBuilt: int = Field(default=2003, description="Tahun dibangun")
    YearRemodAdd: int = Field(default=2003, description="Tahun renovasi")
    TotalBsmtSF: float = Field(default=856, description="Luas basement total (sqft)")
    GrLivArea: int = Field(default=1710, description="Luas living area (sqft)")
    FullBath: int = Field(default=2, description="Jumlah full bathroom")
    HalfBath: int = Field(default=1, description="Jumlah half bathroom")
    BedroomAbvGr: int = Field(default=3, description="Jumlah kamar tidur")
    KitchenAbvGr: int = Field(default=1, description="Jumlah dapur")
    TotRmsAbvGrd: int = Field(default=8, description="Total ruangan")
    Fireplaces: int = Field(default=0, description="Jumlah fireplace")
    GarageCars: int = Field(default=2, description="Kapasitas garasi (mobil)")
    GarageArea: float = Field(default=548, description="Luas garasi (sqft)")
    WoodDeckSF: int = Field(default=0, description="Luas wood deck (sqft)")
    OpenPorchSF: int = Field(default=0, description="Luas open porch (sqft)")
    YrSold: int = Field(default=2008, description="Tahun dijual")
    MoSold: int = Field(default=6, ge=1, le=12, description="Bulan dijual")

    # Fitur turunan (akan dihitung otomatis jika tidak diisi)
    FirstFlrSF: int = Field(default=856, alias="1stFlrSF", description="Luas lantai 1")
    SecondFlrSF: int = Field(default=854, alias="2ndFlrSF", description="Luas lantai 2")
    BsmtFullBath: int = Field(default=1, description="Basement full bathroom")
    BsmtHalfBath: int = Field(default=0, description="Basement half bathroom")

    class Config:
        populate_by_name = True


class PredictionResponse(BaseModel):
    """Schema response prediksi."""
    predicted_price: float
    status: str = "success"


class HealthResponse(BaseModel):
    """Schema response health check."""
    status: str
    model_loaded: bool
    system_metrics: dict


class MonitoringResponse(BaseModel):
    """Schema response monitoring."""
    request_stats: dict
    system_metrics: dict


# --- FastAPI App ---
app = FastAPI(
    title="House Price Prediction API",
    description="API untuk memprediksi harga rumah menggunakan XGBoost model",
    version="1.0.0",
)


@app.on_event("startup")
async def startup_event():
    """Load model saat API mulai."""
    logger.info("API starting up...")
    try:
        load_model()
        logger.info("Model berhasil di-load saat startup")
    except FileNotFoundError:
        logger.warning("Model belum ada. Jalankan training dulu.")


@app.get("/", tags=["General"])
async def root():
    """Root endpoint."""
    return {"message": "House Price Prediction API", "docs": "/docs"}


@app.get("/health", response_model=HealthResponse, tags=["Monitoring"])
async def health_check():
    """Cek kesehatan API dan model."""
    try:
        load_model()
        model_loaded = True
    except Exception:
        model_loaded = False

    system_metrics = get_system_metrics()
    logger.info("Health check", extra={"model_loaded": model_loaded})

    return HealthResponse(
        status="healthy" if model_loaded else "degraded",
        model_loaded=model_loaded,
        system_metrics=system_metrics,
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
@track_prediction_time
async def predict_price(features: HouseFeatures):
    """Prediksi harga rumah berdasarkan fitur yang diberikan."""
    logger.info("Menerima request prediksi")

    try:
        # Convert ke dict
        input_data = features.model_dump(by_alias=True)

        # Tambah fitur engineering
        input_data["TotalSF"] = (
            input_data.get("TotalBsmtSF", 0)
            + input_data.get("1stFlrSF", 0)
            + input_data.get("2ndFlrSF", 0)
        )
        input_data["HouseAge"] = input_data.get("YrSold", 2008) - input_data.get("YearBuilt", 2000)
        input_data["IsRemodeled"] = int(
            input_data.get("YearRemodAdd", 2000) != input_data.get("YearBuilt", 2000)
        )
        input_data["TotalBath"] = (
            input_data.get("FullBath", 0)
            + 0.5 * input_data.get("HalfBath", 0)
            + input_data.get("BsmtFullBath", 0)
            + 0.5 * input_data.get("BsmtHalfBath", 0)
        )

        predicted_price = predict(input_data)

        request_tracker.record_success()
        logger.info("Prediksi berhasil", extra={"price": predicted_price})

        return PredictionResponse(predicted_price=round(predicted_price, 2))

    except Exception as e:
        request_tracker.record_failure(str(e))
        logger.error("Prediksi gagal", extra={"error": str(e)})
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@app.get("/monitoring", response_model=MonitoringResponse, tags=["Monitoring"])
async def monitoring():
    """Endpoint monitoring: statistik request dan metrik sistem."""
    stats = request_tracker.get_stats()
    system = get_system_metrics()

    logger.info("Monitoring endpoint diakses", extra={**stats, **system})

    return MonitoringResponse(request_stats=stats, system_metrics=system)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
