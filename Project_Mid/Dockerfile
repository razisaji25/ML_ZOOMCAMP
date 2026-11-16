FROM python:3.11-slim

WORKDIR /app

# dependensi dipasang lebih dulu supaya lapisan ini ter-cache selama requirements.txt tidak berubah
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# hanya kode dan model; data mentah tidak ikut (lihat .dockerignore)
COPY features.py predict.py explain.py app.py ./
COPY model/ model/

RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
