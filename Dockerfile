FROM python:3.11.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    JULIETTE_DATA_DIR=/data

WORKDIR /app
RUN useradd --create-home --uid 10001 juliette
COPY requirements.txt .
RUN pip install --no-cache-dir --requirement requirements.txt
COPY juliette_rvc ./juliette_rvc
RUN mkdir -p /data && chown -R juliette:juliette /app /data
USER juliette

EXPOSE 8000
VOLUME ["/data", "/opt/audio.cpp", "/models"]
CMD ["python", "-m", "juliette_rvc.run"]
