# 🏠 House Price Prediction - MLOps Pipeline

Proyek MLOps end-to-end untuk prediksi harga rumah menggunakan dataset [House Prices - Advanced Regression Techniques](https://www.kaggle.com/c/house-prices-advanced-regression-techniques) dari Kaggle.

## 📁 Struktur Project

```
house-prices-mlops/
├── src/
│   ├── __init__.py          # Package init
│   ├── config.py            # Konfigurasi project
│   ├── logger.py            # Structured logging (JSON)
│   ├── preprocessing.py     # Data loading, cleaning, feature engineering
│   ├── train.py             # Training model + MLflow tracking
│   ├── predict.py           # Inference / prediksi
│   ├── monitoring.py        # System monitoring & request tracking
│   └── api.py               # FastAPI endpoints
├── data/
│   ├── train.csv            # Training data
│   └── test.csv             # Test data
├── models/                  # Trained model artifacts
├── logs/                    # Log files (JSON format)
├── main.py                  # Entry point
├── requirements.txt         # Dependencies
├── Dockerfile               # Docker image
├── docker-compose.yml       # Docker Compose (FastAPI + MLflow)
└── README.md
```

## 🚀 Cara Menjalankan

### Lokal (tanpa Docker)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Training model
python main.py --mode train

# 3. Jalankan API
python main.py --mode serve

# 4. Training + API sekaligus
python main.py --mode all
```

### Docker

```bash
# Build dan jalankan semua service
docker-compose up --build

# Atau build dulu
docker build -t house-price-api .
docker run -p 8000:8000 house-price-api
```

## 📡 API Endpoints

| Endpoint       | Method | Deskripsi                      |
|---------------|--------|--------------------------------|
| `/`           | GET    | Root / info API                |
| `/health`     | GET    | Health check + status model    |
| `/predict`    | POST   | Prediksi harga rumah           |
| `/monitoring` | GET    | Statistik request & sistem     |
| `/docs`       | GET    | Swagger UI documentation       |

### Contoh Request Prediksi

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "MSSubClass": 60,
    "LotArea": 8450,
    "OverallQual": 7,
    "OverallCond": 5,
    "YearBuilt": 2003,
    "YearRemodAdd": 2003,
    "TotalBsmtSF": 856,
    "GrLivArea": 1710,
    "FullBath": 2,
    "HalfBath": 1,
    "BedroomAbvGr": 3,
    "GarageCars": 2,
    "GarageArea": 548
  }'
```

## 📊 MLflow

MLflow UI tersedia di `http://localhost:5000` saat menjalankan via Docker Compose.

## 🔧 Komponen

1. **Modular Code** - Kode terstruktur dalam modul terpisah (config, preprocessing, training, predict, monitoring, api)
2. **MLflow Integration** - Tracking parameter, metrik (RMSE, MAE, R²), dan model artifacts
3. **Logging & Monitoring** - Structured JSON logging + system metrics tracking + request tracking
4. **FastAPI** - REST API dengan validasi request/response, error handling, dan dokumentasi otomatis
5. **Docker** - Dockerfile + docker-compose.yml dengan service FastAPI dan MLflow
