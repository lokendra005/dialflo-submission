FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1
ENV HF_HOME=/app/.hf_cache
ENV HF_HUB_DISABLE_TELEMETRY=1
ENV TOKENIZERS_PARALLELISM=false
ENV OMP_NUM_THREADS=4
ENV MKL_NUM_THREADS=4
ENV OMP_WAIT_POLICY=PASSIVE

WORKDIR /app

COPY requirements.txt .
# Install CPU-only PyTorch wheel first so x86_64 builds avoid multi-GB CUDA packages.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.10.0 && pip install --no-cache-dir -r requirements.txt

# Bake the pinned public model weights into the image before copying app code.
RUN python -c "from transformers import AutoFeatureExtractor, AutoModelForAudioClassification, WhisperFeatureExtractor, WhisperForConditionalGeneration; gm = 'prithivMLmods/Common-Voice-Gender-Detection'; gr = 'ebbf41293c8dbea45c5bb0de6e3ef77bf89cc2ee'; lm = 'openai/whisper-tiny'; lr = '169d4a4341b33bc18d8881c4b69c2e104e1cc0af'; AutoFeatureExtractor.from_pretrained(gm, revision=gr); AutoModelForAudioClassification.from_pretrained(gm, revision=gr); WhisperFeatureExtractor.from_pretrained(lm, revision=lr); WhisperForConditionalGeneration.from_pretrained(lm, revision=lr)"

ENV HF_HUB_OFFLINE=1

COPY . .

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
