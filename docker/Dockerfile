# Production-conscious Dockerfile for Voyage Analytics Flight Price Prediction API
# Build from repository root:
#   docker build -f docker/Dockerfile -t voyage-analytics-api:latest .

FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    API_PORT=5001 \
    MODEL_VERSION=local_pipeline \
    FLIGHT_PRICE_MODEL_PATH=/app/api/artifacts/flight_price_pipeline.pkl

WORKDIR /app

# Install Python dependencies first to leverage Docker layer caching
COPY requirements.txt ./requirements.txt
COPY api/requirements.txt ./api/requirements.txt

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt -r api/requirements.txt

# Copy only required application source and artifacts directory
COPY src/ ./src/
COPY api/ ./api/

# Create a non-root user for container execution
RUN useradd --create-home --shell /bin/bash appuser && \
    chown -R appuser:appuser /app

USER appuser

EXPOSE 5001

# Run Flask application via Gunicorn WSGI server
CMD ["gunicorn", "--bind", "0.0.0.0:5001", "--workers", "2", "--timeout", "60", "api.app:app"]
