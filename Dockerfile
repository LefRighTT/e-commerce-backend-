FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN python -c "from app.ml.embeddings import get_model; get_model()"
RUN python precompute_embeddings.py
RUN python train.py
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
