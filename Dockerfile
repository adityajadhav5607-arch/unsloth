FROM pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime

# Faster, quieter pip
ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    git build-essential \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps first for better layer caching
COPY requirements.txt /app/requirements.txt
RUN pip install --upgrade pip && pip install -r /app/requirements.txt

# Copy training script
COPY train_unsloth.py /app/train_unsloth.py

# Default envs are conservative; override via platform env vars
ENV MODEL_ID=TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
    OUTPUT_DIR=/app/outputs \
    MAX_STEPS=100 \
    BATCH_SIZE=1 \
    GRAD_ACCUM=4 \
    SEQ_LEN=512 \
    LR=2e-4 \
    FP16=true

CMD ["python", "-u", "train_unsloth.py"]

