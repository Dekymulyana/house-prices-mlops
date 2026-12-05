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

### 1. Clone repo

```bash
git clone https://github.com/Dekymulyana/house-prices-mlops.git
cd house-prices-mlops
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Download dataset

Download dataset dari Kaggle: https://www.kaggle.com/c/house-prices-advanced-regression-techniques/data

Taruh file `train.csv`, `test.csv`, dan `sample_submission.csv` ke folder `data/`.

### 4. Jalankan

```bash
# training + langsung jalankan API
python main.py --mode all

# kalau mau training doang
python main.py --mode train

# kalau mau jalankan API doang (harus sudah train dulu)
python main.py --mode serve
```

Setelah jalan, buka http://localhost:8000/docs untuk lihat dokumentasi API.

### 5. Jalankan pakai Docker

```bash
docker-compose up --build
```

Kalau pake Docker:
- API jalan di http://localhost:8000
- MLflow UI di http://localhost:5000

### 6. Expose API ke public pakai Ngrok

Kalau mau API-nya bisa diakses dari luar (IP public), bisa pake [ngrok](https://ngrok.com/).

```bash
# install ngrok dulu (kalau belum)
# download di https://ngrok.com/download atau:
# brew install ngrok    (mac)
# snap install ngrok    (linux)

# pastikan API sudah jalan di port 8000, lalu:
ngrok http 8000
```

Nanti ngrok kasih URL public, contoh:

```
Forwarding   https://abc123.ngrok-free.app -> http://localhost:8000
```

URL itu bisa diakses dari mana aja:

```bash
# contoh akses dari luar
curl -X POST https://abc123.ngrok-free.app/predict \
  -H "Content-Type: application/json" \
  -d '{"OverallQual": 7, "GrLivArea": 1710, "GarageCars": 2, "TotalBsmtSF": 856, "FullBath": 2, "YearBuilt": 2003}'
```

## API Endpoints

- `GET /` - root
- `GET /health` - cek status API dan model
- `POST /predict` - prediksi harga rumah
- `GET /monitoring` - statistik request dan sistem
- `GET /docs` - dokumentasi Swagger

## Contoh Request Prediksi

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"OverallQual": 7, "GrLivArea": 1710, "GarageCars": 2, "TotalBsmtSF": 856, "FullBath": 2, "YearBuilt": 2003}'
```

Contoh response:

```json
{
  "predicted_price": 183058.61,
  "status": "success"
}
```

## Monitoring

Ada 3 tempat monitoring di project ini:

### 1. Endpoint `/monitoring`

Buka http://localhost:8000/monitoring untuk lihat statistik request dan kondisi sistem (CPU, RAM, disk).

Contoh response:

```json
{
  "request_stats": {
    "total_requests": 5,
    "successful_requests": 5,
    "failed_requests": 0,
    "success_rate": 100.0
  },
  "system_metrics": {
    "cpu_percent": 7.9,
    "memory_percent": 73.1,
    "memory_used_mb": 6561.94,
    "disk_percent": 3.5
  }
}
```

### 2. Endpoint `/health`

Buka http://localhost:8000/health untuk cek apakah API dan model masih jalan normal.

### 3. MLflow UI

Kalau pake Docker (`docker-compose up`), MLflow UI jalan di http://localhost:5000. Disitu bisa lihat:
- parameter model yang dipake
- metrik training (RMSE, MAE, R2)
- artifact model yang tersimpan

### 4. Log files

Semua log tersimpan di folder `logs/` dalam format JSON. Bisa dibuka pake:

```bash
cat logs/api_20261205.log
cat logs/training_20261205.log
cat logs/preprocessing_20261205.log
```
