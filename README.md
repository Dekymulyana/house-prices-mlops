# House Price Prediction - MLOps Pipeline

Proyek MLOps end-to-end untuk prediksi harga rumah menggunakan dataset [House Prices - Advanced Regression Techniques](https://www.kaggle.com/c/house-prices-advanced-regression-techniques) dari Kaggle.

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

### 1. Clone Repository

```bash
git clone https://github.com/Dekymulyana/house-prices-mlops.git
cd house-prices-mlops
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Download Dataset

Unduh dataset dari Kaggle: https://www.kaggle.com/c/house-prices-advanced-regression-techniques/data

Letakkan file `train.csv`, `test.csv`, dan `sample_submission.csv` ke dalam folder `data/`.

### 4. Menjalankan Secara Lokal

```bash
# melakukan training dan langsung menjalankan API
python main.py --mode all

# hanya melakukan training saja
python main.py --mode train

# hanya menjalankan API saja (model harus sudah di-training terlebih dahulu)
python main.py --mode serve
```

Setelah berjalan, buka http://localhost:8000/docs untuk melihat dokumentasi API.

### 5. Menjalankan dengan Docker

```bash
docker-compose up --build
```

Jika menggunakan Docker:
- API berjalan di http://localhost:8000
- MLflow UI berjalan di http://localhost:5000

### 6. Expose API ke Public menggunakan Ngrok

Jika ingin API dapat diakses secara publik (IP public), dapat menggunakan [ngrok](https://ngrok.com/).

```bash
# install ngrok terlebih dahulu (jika belum tersedia)
# unduh di https://ngrok.com/download atau:
# brew install ngrok    (mac)
# snap install ngrok    (linux)

# pastikan API sudah berjalan di port 8000, kemudian jalankan:
ngrok http 8000
```

Ngrok akan memberikan URL public, contoh:

```
Forwarding   https://abc123.ngrok-free.app -> http://localhost:8000
```

URL tersebut dapat diakses dari mana saja:

```bash
# contoh akses dari jaringan luar
curl -X POST https://abc123.ngrok-free.app/predict \
  -H "Content-Type: application/json" \
  -d '{"OverallQual": 7, "GrLivArea": 1710, "GarageCars": 2, "TotalBsmtSF": 856, "FullBath": 2, "YearBuilt": 2003}'
```

## API Endpoints

- `GET /` - halaman utama
- `GET /health` - mengecek status API dan model
- `POST /predict` - melakukan prediksi harga rumah
- `GET /monitoring` - menampilkan statistik request dan metrik sistem
- `GET /docs` - dokumentasi Swagger UI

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

Terdapat 4 komponen monitoring pada project ini:

### 1. Endpoint `/monitoring`

Akses http://localhost:8000/monitoring untuk melihat statistik request dan kondisi sistem (CPU, RAM, disk).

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

Akses http://localhost:8000/health untuk memeriksa apakah API dan model berjalan dengan normal.

### 3. MLflow UI

Jika menggunakan Docker (`docker-compose up`), MLflow UI berjalan di http://localhost:5000. Pada halaman tersebut dapat dilihat:
- parameter model yang digunakan
- metrik training (RMSE, MAE, R2)
- artifact model yang tersimpan

### 4. Log Files
Log tersimpan di dalam folder `logs/` dengan format JSON. Log dapat dilihat dengan perintah:

```bash
cat logs/api_20261205.log
cat logs/training_20261205.log
cat logs/preprocessing_20261205.log
```


## Video Cara Penggunaan 

Link Google Drive :  https://drive.google.com/file/d/1hdKTnCglphUZeAOa4wfBfJx820YIGxRb/view?usp=sharing 
