FROM python:3.11.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    JULIETTE_DATA_DIR=/data \
    JULIETTE_RUNTIME_ROOT=/data/runtime \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake git curl ca-certificates pkg-config \
    libopenblas-dev libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --requirement /app/requirements.txt

COPY juliette_rvc /app/juliette_rvc
COPY scripts/install_audio_cpp_runtime.sh /app/install_audio_cpp_runtime.sh
COPY deploy/hf-cpu/start.sh /app/start.sh
RUN chmod +x /app/start.sh /app/install_audio_cpp_runtime.sh \
    && useradd --create-home --uid 10001 juliette \
    && mkdir -p /data \
    && chown -R juliette:juliette /app /data

USER juliette
EXPOSE 8000
CMD ["/app/start.sh"]
