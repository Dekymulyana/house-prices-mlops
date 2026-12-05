"""
Modul prediksi: load model dan jalankan inference.
"""
import numpy as np
import pandas as pd
import joblib
import os

from src.config import MODEL_DIR
from src.logger import api_logger as logger


def load_model():
    """Load trained model dan feature names."""
    model_path = os.path.join(MODEL_DIR, "model.pkl")
    features_path = os.path.join(MODEL_DIR, "feature_names.pkl")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model tidak ditemukan di {model_path}. Jalankan training dulu.")

    model = joblib.load(model_path)
    feature_names = joblib.load(features_path)

    logger.info("Model berhasil di-load")
    return model, feature_names


def predict(input_data: dict) -> float:
    """Prediksi harga rumah dari input dictionary."""
    model, feature_names = load_model()

    # Buat DataFrame dari input
    df = pd.DataFrame([input_data])

    # Pastikan kolom sesuai
    for col in feature_names:
        if col not in df.columns:
            df[col] = 0

    df = df[feature_names]

    # Prediksi (model memprediksi log price, jadi expm1 untuk harga asli)
    log_pred = model.predict(df)[0]
    price = np.expm1(log_pred)

    logger.info("Prediksi berhasil", extra={"predicted_price": float(price)})
    return float(price)
