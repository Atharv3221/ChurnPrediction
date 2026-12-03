# Churn decision dashboard: a self-contained image that runs the full pipeline at build time and serves the
# read-only Streamlit app.
#
#   docker build -t churn-dashboard .
#   docker run --rm -p 8501:8501 churn-dashboard          # then open http://localhost:8501
#
# Other pipeline costs at build time (same flags as run_pipeline.sh):
#   docker build -t churn-dashboard --build-arg PIPELINE_ARGS="--c-fn 800 --c-fp 50 --offer-frac 0.1" .
FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib

# libgomp1: OpenMP runtime needed by xgboost (and scikit-learn) on slim images.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --uid 1000 app
WORKDIR /home/app/churn
# WORKDIR creates the directory as root; the app user must be able to create artifacts/ and .pytest_cache here.
RUN chown app:app /home/app/churn

# The scripts call venv/bin/python, so the dependencies go into a venv at the same relative path.
COPY requirements.txt .
RUN python -m venv venv && venv/bin/pip install -r requirements.txt

COPY --chown=app:app . .
USER app

# Build every artifact the app reads (artifacts/ is not in git). Deterministic: random_state=42 everywhere.
ARG PIPELINE_ARGS=""
RUN ./run_pipeline.sh ${PIPELINE_ARGS} && venv/bin/python -m pytest -q

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD venv/bin/python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=4)"

CMD ["venv/bin/streamlit", "run", "app/streamlit_app.py", \
     "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
