FROM python:3.11-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project
COPY . .

# Buat folder yang dibutuhkan
RUN mkdir -p models logs

# Expose port API
EXPOSE 8000

# Jalankan: training dulu, lalu serve API
CMD ["python", "main.py", "--mode", "all"]
