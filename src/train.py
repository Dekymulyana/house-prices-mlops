"""
Modul training model: train GradientBoosting + logging ke MLflow.
"""
import numpy as np
import mlflow
import mlflow.sklearn
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.ensemble import GradientBoostingRegressor
import joblib
import os

from src.config import MODEL_PARAMS, MODEL_DIR, MLFLOW_EXPERIMENT_NAME, MLFLOW_TRACKING_URI
from src.preprocessing import run_preprocessing
from src.logger import training_logger as logger


def evaluate_model(model, X_val, y_val) -> dict:
    """Hitung metrik evaluasi model."""
    y_pred = model.predict(X_val)

    rmse = np.sqrt(mean_squared_error(y_val, y_pred))
    mae = mean_absolute_error(y_val, y_pred)
    r2 = r2_score(y_val, y_pred)

    metrics = {"rmse": rmse, "mae": mae, "r2": r2}
    logger.info("Metrik evaluasi", extra=metrics)
    return metrics


def train_model():
    """Train XGBoost model dengan MLflow tracking."""
    logger.info("=== Mulai training model ===")

    # 1. Preprocessing
    X_train, X_val, y_train, y_val = run_preprocessing()

    # 2. Setup MLflow
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    with mlflow.start_run(run_name="gradient_boosting_house_prices") as run:
        logger.info("MLflow run dimulai", extra={"run_id": run.info.run_id})

        # 3. Log parameters
        mlflow.log_params(MODEL_PARAMS)
        logger.info("Parameter model di-log ke MLflow")

        # 4. Train model
        model = GradientBoostingRegressor(**MODEL_PARAMS)
        model.fit(X_train, y_train)
        logger.info("Model selesai di-train")

        # 5. Evaluate
        metrics = evaluate_model(model, X_val, y_val)

        # 6. Log metrics ke MLflow
        mlflow.log_metrics(metrics)
        logger.info("Metrik di-log ke MLflow")

        # 7. Log model ke MLflow
        mlflow.sklearn.log_model(model, "gradient_boosting_model")
        logger.info("Model di-log ke MLflow sebagai artifact")

        # 8. Simpan model lokal juga
        model_path = os.path.join(MODEL_DIR, "model.pkl")
        joblib.dump(model, model_path)
        logger.info("Model disimpan lokal", extra={"path": model_path})

        print(f"\n{'='*50}")
        print(f"Training selesai!")
        print(f"Run ID : {run.info.run_id}")
        print(f"RMSE   : {metrics['rmse']:.4f}")
        print(f"MAE    : {metrics['mae']:.4f}")
        print(f"R²     : {metrics['r2']:.4f}")
        print(f"{'='*50}")

    return model, metrics


if __name__ == "__main__":
    model, metrics = train_model()
