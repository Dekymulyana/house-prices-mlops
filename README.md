# House Price Prediction - MLOps Pipeline

Proyek MLOps untuk prediksi harga rumah menggunakan dataset [House Prices - Advanced Regression Techniques](https://www.kaggle.com/c/house-prices-advanced-regression-techniques) dari Kaggle.

## Struktur Project

```
house-prices-mlops/
├── src/
│   ├── config.py
│   ├── logger.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── predict.py
│   ├── monitoring.py
│   └── api.py
├── data/
├── models/
├── logs/
├── main.py
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── README.md
```

## Cara Menjalankan

### Lokal

```bash
pip install -r requirements.txt

# training + jalankan API
python main.py --mode all

# atau training aja
python main.py --mode train

# atau API aja (harus sudah train dulu)
python main.py --mode serve
```

### Docker

```bash
docker-compose up --build
```

## API Endpoints

- `GET /` - root
- `GET /health` - cek status API dan model
- `POST /predict` - prediksi harga rumah
- `GET /monitoring` - statistik request dan sistem
- `GET /docs` - dokumentasi Swagger

## Contoh Request

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"OverallQual": 7, "GrLivArea": 1710, "GarageCars": 2, "TotalBsmtSF": 856, "FullBath": 2, "YearBuilt": 2003}'
```

## MLflow

Kalau pake Docker, MLflow UI bisa diakses di http://localhost:5000
