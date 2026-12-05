"""
Modul preprocessing data: load, cleaning, feature engineering, dan transformasi.
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import joblib
import os
from src.config import TRAIN_DATA, TEST_DATA, MODEL_DIR
from src.logger import preprocessing_logger as logger


def load_data(filepath: str = TRAIN_DATA) -> pd.DataFrame:
    """Load dataset dari CSV."""
    logger.info("Memuat data", extra={"filepath": filepath})
    df = pd.read_csv(filepath)
    logger.info("Data berhasil dimuat", extra={"shape": str(df.shape)})
    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Tangani missing values: isi numerik dengan median, kategorik dengan mode."""
    logger.info("Menangani missing values")

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    categorical_cols = df.select_dtypes(include=["object"]).columns

    for col in numeric_cols:
        if df[col].isnull().sum() > 0:
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            logger.debug(f"Kolom {col}: isi missing dengan median={median_val}")

    for col in categorical_cols:
        if df[col].isnull().sum() > 0:
            mode_val = df[col].mode()[0]
            df[col] = df[col].fillna(mode_val)
            logger.debug(f"Kolom {col}: isi missing dengan mode={mode_val}")

    logger.info("Missing values selesai ditangani")
    return df


def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """Buat fitur baru dari data yang ada."""
    logger.info("Memulai feature engineering")

    # Total luas rumah
    df["TotalSF"] = df["TotalBsmtSF"] + df["1stFlrSF"] + df["2ndFlrSF"]

    # Umur rumah saat dijual
    df["HouseAge"] = df["YrSold"] - df["YearBuilt"]

    # Sudah direnovasi atau belum
    df["IsRemodeled"] = (df["YearRemodAdd"] != df["YearBuilt"]).astype(int)

    # Total bathroom
    df["TotalBath"] = (
        df["FullBath"] + 0.5 * df["HalfBath"]
        + df["BsmtFullBath"] + 0.5 * df["BsmtHalfBath"]
    )

    logger.info("Feature engineering selesai", extra={"new_features": 4})
    return df


def encode_categorical(df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
    """Encode kolom kategorik dengan LabelEncoder."""
    logger.info("Encoding kolom kategorik")

    categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()
    encoders = {}

    if fit:
        for col in categorical_cols:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
        # Simpan encoder
        encoder_path = os.path.join(MODEL_DIR, "label_encoders.pkl")
        joblib.dump(encoders, encoder_path)
        logger.info("Encoder disimpan", extra={"path": encoder_path})
    else:
        encoder_path = os.path.join(MODEL_DIR, "label_encoders.pkl")
        encoders = joblib.load(encoder_path)
        for col in categorical_cols:
            if col in encoders:
                le = encoders[col]
                # Handle unseen labels
                df[col] = df[col].astype(str).apply(
                    lambda x: le.transform([x])[0] if x in le.classes_ else -1
                )

    logger.info("Encoding selesai", extra={"columns_encoded": len(categorical_cols)})
    return df


def run_preprocessing(test_size: float = 0.2):
    """Jalankan seluruh pipeline preprocessing dan return train/val split."""
    logger.info("=== Mulai pipeline preprocessing ===")

    # Load & proses
    df = load_data()
    df = handle_missing_values(df)
    df = feature_engineering(df)

    # Pisahkan target
    target = "SalePrice"
    X = df.drop(columns=["Id", target])
    y = np.log1p(df[target])  # Log transform target

    # Encode
    X = encode_categorical(X, fit=True)

    # Split
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=test_size, random_state=42
    )

    logger.info(
        "Preprocessing selesai",
        extra={"train_size": len(X_train), "val_size": len(X_val)},
    )

    # Simpan nama kolom untuk API
    feature_names_path = os.path.join(MODEL_DIR, "feature_names.pkl")
    joblib.dump(X.columns.tolist(), feature_names_path)

    return X_train, X_val, y_train, y_val


if __name__ == "__main__":
    X_train, X_val, y_train, y_val = run_preprocessing()
    print(f"Train: {X_train.shape}, Val: {X_val.shape}")
