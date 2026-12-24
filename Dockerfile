FROM python:3.12-slim

# Instalar libgomp1 (requerido por LightGBM y Numba) y utilidades de red/certificados
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    ca-certificates \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces ejecuta contenedores con uid 1000 por seguridad
RUN useradd -m -u 1000 user

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    NUMBA_CACHE_DIR=/tmp/numba_cache \
    MPLCONFIGDIR=/tmp/mpl_cache \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

COPY requirements.txt /app/requirements.txt
RUN pip install --upgrade pip && pip install -r /app/requirements.txt

COPY --chown=user:user . /app

# Asegurar permisos de escritura para descarga automatica de Parquet en /app/data
RUN mkdir -p /app/data/canonical /app/data/raw_cache /app/data/evaluations /tmp/numba_cache \
    && chown -R user:user /app /tmp/numba_cache

USER user

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=10s --start-period=45s --retries=3 \
    CMD curl --fail http://localhost:7860/_stcore/health || exit 1

CMD ["python", "-m", "streamlit", "run", "app_dashboard.py", "--server.port=7860", "--server.address=0.0.0.0"]
