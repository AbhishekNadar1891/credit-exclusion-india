# Multi-target image:
#   docker build -f docker/Dockerfile --target api -t credit-exclusion-api .
#   docker build -f docker/Dockerfile --target dashboard -t credit-exclusion-dashboard .

# ---------- scoring API ----------
FROM python:3.11-slim AS api
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
# libgomp: OpenMP runtime needed by LightGBM
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 app
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[serve]"
COPY api ./api
# The trained model is baked in at build time (CI builds it from the DVC-tracked artifacts).
COPY models/model.joblib models/metadata.json ./models/
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]

# ---------- dashboard (aggregated reports only, no microdata) ----------
FROM python:3.11-slim AS dashboard
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN useradd --create-home --uid 1000 app && pip install "streamlit>=1.32" "pandas>=2.1"
WORKDIR /app
COPY dashboard ./dashboard
COPY reports ./reports
USER app
EXPOSE 8501
CMD ["streamlit", "run", "dashboard/app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
