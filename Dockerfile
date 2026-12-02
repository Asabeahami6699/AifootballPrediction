FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 \
    EDGE_DATA=/data \
    PORT=8000 \
    AUTO_REFRESH_MIN=30

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY alerts.py db.py edge.py xg_data.py match_intel.py tracker.py specials.py dashboard.py supabase_schema.sql ./
COPY static ./static
COPY seed_cache ./seed_cache

RUN mkdir -p /data

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", 8000)}/health', timeout=5)"

# Single worker ensures one shared in-memory model cache, one 30m scheduler, and safe JSON ledger writes
CMD ["sh", "-c", "uvicorn dashboard:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
