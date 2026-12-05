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


def evaluate_model(model, X_val, y_val):
    y_pred = model.predict(X_val)

    rmse = np.sqrt(mean_squared_error(y_val, y_pred))
    mae = mean_absolute_error(y_val, y_pred)
    r2 = r2_score(y_val, y_pred)

    metrics = {"rmse": rmse, "mae": mae, "r2": r2}
    logger.info("Metrik evaluasi", extra=metrics)
    return metrics


def train_model():
    logger.info("=== Mulai training model ===")

    X_train, X_val, y_train, y_val = run_preprocessing()

    # setup mlflow
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    with mlflow.start_run(run_name="gradient_boosting_house_prices") as run:
        logger.info("MLflow run dimulai", extra={"run_id": run.info.run_id})

        mlflow.log_params(MODEL_PARAMS)
        logger.info("Parameter model di-log ke MLflow")

        # training
        model = GradientBoostingRegressor(**MODEL_PARAMS)
        model.fit(X_train, y_train)
        logger.info("Model selesai di-train")

        # evaluasi
        metrics = evaluate_model(model, X_val, y_val)

        mlflow.log_metrics(metrics)
        logger.info("Metrik di-log ke MLflow")

        mlflow.sklearn.log_model(model, "gradient_boosting_model")
        logger.info("Model di-log ke MLflow sebagai artifact")

        # simpan model ke lokal juga
        model_path = os.path.join(MODEL_DIR, "model.pkl")
        joblib.dump(model, model_path)
        logger.info("Model disimpan lokal", extra={"path": model_path})

        print(f"\nTraining selesai!")
        print(f"Run ID : {run.info.run_id}")
        print(f"RMSE   : {metrics['rmse']:.4f}")
        print(f"MAE    : {metrics['mae']:.4f}")
        print(f"R2     : {metrics['r2']:.4f}")

    return model, metrics


if __name__ == "__main__":
    model, metrics = train_model()
