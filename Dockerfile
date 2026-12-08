# صورتان من ملف واحد:  docker build --target api .   |   docker build --target worker .
# api: خفيفة (FastAPI + ffprobe)، بلا torch ولا نماذج. worker: كاملة لتشغيل ASR.
FROM python:3.11-slim AS base
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    YTT_SETTINGS=/etc/ytt/service.yaml YTT_DATA_DIR=/data HF_HOME=/models/hf
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*
# مستخدم غير جذر: اختراق التطبيق لا يعني جذر الحاوية
RUN useradd --create-home --uid 10001 app && mkdir -p /data /models /etc/ytt \
    && chown -R app:app /data /models
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs

FROM base AS api
# تثبيت editable كي يجد configs/ (default.yaml، dialects.yaml) بجانب المصدر
RUN pip install -e ".[service]"
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=4).status == 200 else 1)"
CMD ["ytt", "service", "serve", "--host", "0.0.0.0", "--port", "8000"]

FROM base AS worker
# audio يجلب torch (Silero-VAD): الصورة كبيرة. على GPU استعمل Dockerfile.gpu
RUN pip install -e ".[service,ingest,audio,asr,export]"
USER app
CMD ["ytt", "service", "worker"]
