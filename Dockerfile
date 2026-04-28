# VisionAI Pro + Visionallity gateway (local build from context)
FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY config/requirements.txt /app/config/requirements.txt
RUN pip install --no-cache-dir -r /app/config/requirements.txt

COPY . /app

ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app:/app/src
ENV VISIONALLITY_SQLITE_PATH=/data/visionallity.db
ENV VISIONALLITY_LOG_DIR=/data/logs/visionallity
ENV VISIONALLITY_BACKUP_DIR=/data/backups/visionallity

EXPOSE 8090

VOLUME ["/data"]

CMD ["uvicorn", "src.visionallity.standalone:app", "--host", "0.0.0.0", "--port", "8090"]
