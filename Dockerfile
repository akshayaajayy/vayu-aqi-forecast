FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=7860

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

# Run as a non-root user (Hugging Face Spaces expects uid 1000).
RUN useradd --create-home --uid 1000 appuser
COPY --chown=appuser . .
USER appuser

EXPOSE 7860

# One worker keeps a single copy of the model in memory; threads handle concurrency.
CMD gunicorn --bind 0.0.0.0:${PORT} --workers 1 --threads 4 --timeout 120 app:app
