# AdLift scoring API.
# Build (after `python -m adlift.train` has created models/champion.*):
#   docker build -t adlift .
#   docker run -p 8000:8000 adlift
# Then open http://localhost:8000/docs

# --- Stage 1: install Python libraries into a virtual environment ----------------------
FROM python:3.11-slim AS builder
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
# Only what serving needs: no causalml, jupyter, shap or mlflow. Keeps the image small.
RUN pip install --no-cache-dir \
    numpy==2.4.6 pandas==3.1.2 pyarrow==26.0.1 lightgbm==4.7.0 pyyaml==6.0.4 \
    fastapi==0.165.2 pydantic==2.14.4 "uvicorn[standard]==0.55.0"

# --- Stage 2: the small final image ----------------------------------------------------
FROM python:3.11-slim
# LightGBM needs the OpenMP runtime on Linux.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=builder /opt/venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONPATH=/app/src:/app \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app
COPY config.yaml .
COPY src/adlift/__init__.py src/adlift/data.py src/adlift/score.py src/adlift/
COPY api/ api/
COPY models/champion.json models/champion.txt models/

# Don't run as root.
RUN useradd --create-home app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
