FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV OMP_NUM_THREADS=2
ENV MKL_NUM_THREADS=2
ENV TOKENIZERS_PARALLELISM=false

RUN apt-get update && apt-get install -y \
    tesseract-ocr \
    tesseract-ocr-eng \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /tmp

COPY requirements.txt .

RUN pip install --no-cache-dir \
    torch==2.16.0+cpu \
    --index-url https://download.pytorch.org/whl/cpu

RUN pip install --no-cache-dir -r requirements.txt

RUN useradd -m -u 1000 appuser

ENV HOME=/home/appuser
ENV HF_HOME=/home/appuser/.cache/huggingface

USER appuser

WORKDIR /home/appuser/project

RUN python -c "from transformers import AutoTokenizer, AutoModel; name='distilbert/distilbert-base-uncased'; AutoTokenizer.from_pretrained(name, trust_remote_code=False); AutoModel.from_pretrained(name, use_safetensors=True, trust_remote_code=False)"

COPY --chown=appuser:appuser app ./app

COPY --chown=appuser:appuser models/multimodal_fraud_model.pt \
    models/metadata_encoder.pkl \
    models/final_test_results.csv \
    ./models/

EXPOSE 7860

CMD ["gunicorn", "--bind", "0.0.0.0:7860", "--workers", "1", "--threads", "2", "--timeout", "120", "--chdir", "app", "app:app"]