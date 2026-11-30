# ==============================================================================
# Hazard-Scan Web Platform Dockerfile
# Historical Environmental Hazard Scanner (Sanborn Maps 1880-1922)
# ==============================================================================
FROM python:3.12-slim-bookworm

LABEL maintainer="Raul Caminero <raulcaminero@gmail.com>"
LABEL description="Hazard-Scan: Computer Vision & GIS Engine for Historical Environmental Site Assessments (ASTM E1527-21)"
LABEL version="1.0.0"

# Python runtime flags
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HAZARD_SCAN_HOST=0.0.0.0 \
    HAZARD_SCAN_PORT=5000 \
    APP_HOME=/app

# Install system libraries needed by OpenCV, ONNX Runtime, and Tesseract
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    tesseract-ocr \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR ${APP_HOME}

# Cache Python dependencies in Docker layer
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy source code, templates, samples, and tests
COPY src/ ${APP_HOME}/src/
COPY data/ ${APP_HOME}/data/
COPY tests/ ${APP_HOME}/tests/
COPY README.md ${APP_HOME}/

# Ensure required runtime directories exist
RUN mkdir -p ${APP_HOME}/data/app_outputs/uploads ${APP_HOME}/models

EXPOSE 5000

# Container healthcheck probe
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:5000/api/health || exit 1

CMD ["python", "src/app.py"]
