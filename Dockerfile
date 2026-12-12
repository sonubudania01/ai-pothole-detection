FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860 \
    APP_CACHE_DIR=/tmp/pothole_cache \
    YOLO_CONFIG_DIR=/tmp/pothole_cache/ultralytics \
    MPLCONFIGDIR=/tmp/pothole_cache/matplotlib

# System libraries needed by OpenCV and Ultralytics
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Non-root user (UID 1000 matches Hugging Face Spaces requirement)
RUN useradd -m -u 1000 appuser
WORKDIR /app

# Install CPU-only PyTorch first to keep the container image small and fast
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=appuser:appuser app.py .
COPY --chown=appuser:appuser weights/ ./weights/
COPY --chown=appuser:appuser templates/ ./templates/
COPY --chown=appuser:appuser static/ ./static/

RUN mkdir -p /tmp/pothole_cache/ultralytics /tmp/pothole_cache/matplotlib && \
    chown -R appuser:appuser /tmp/pothole_cache

USER appuser
EXPOSE 7860

CMD ["sh", "-c", "gunicorn --bind 0.0.0.0:${PORT:-7860} --workers 1 --threads 4 --timeout 120 app:app"]
