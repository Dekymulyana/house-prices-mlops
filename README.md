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
