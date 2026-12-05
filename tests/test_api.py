import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi.testclient import TestClient
from src.api import app

client = TestClient(app)


def test_root():
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "message" in data
    print("test_root PASSED")


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] in ["healthy", "degraded"]
    assert "model_loaded" in data
    assert "system_metrics" in data
    print("test_health PASSED")


def test_predict():
    payload = {
        "OverallQual": 7,
        "GrLivArea": 1710,
        "GarageCars": 2,
        "GarageArea": 548,
        "TotalBsmtSF": 856,
        "FullBath": 2,
        "YearBuilt": 2003,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "predicted_price" in data
    assert data["predicted_price"] > 0
    assert data["status"] == "success"
    print(f"test_predict PASSED (predicted: {data['predicted_price']})")


def test_predict_default():
    # test tanpa kirim data apapun, harusnya tetap jalan pake default values
    response = client.post("/predict", json={})
    assert response.status_code == 200
    data = response.json()
    assert data["predicted_price"] > 0
    print(f"test_predict_default PASSED (predicted: {data['predicted_price']})")


def test_monitoring():
    response = client.get("/monitoring")
    assert response.status_code == 200
    data = response.json()
    assert "request_stats" in data
    assert "system_metrics" in data
    assert "cpu_percent" in data["system_metrics"]
    print("test_monitoring PASSED")


if __name__ == "__main__":
    test_root()
    test_health()
    test_predict()
    test_predict_default()
    test_monitoring()
    print("\nSemua test PASSED!")
