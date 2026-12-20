# hexpace web app: CPU-only image built from the same lock file as setup.ps1 / setup.sh.
# The trained artifacts are baked in; docker-compose.yml can mount a newer artifacts/ over them.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MMI_HOST=0.0.0.0 \
    MMI_PORT=5055 \
    MMI_DEBUG=0 \
    MPLCONFIGDIR=/tmp/matplotlib \
    NUMBA_CACHE_DIR=/tmp/numba \
    PATH=/opt/venv/bin:$PATH

# LightGBM and XGBoost need the OpenMP runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /usr/local/bin/uv
COPY requirements.txt /tmp/requirements.txt
RUN uv venv /opt/venv --python /usr/local/bin/python \
    && uv pip sync /tmp/requirements.txt --python /opt/venv/bin/python --no-cache \
    && rm /tmp/requirements.txt

RUN useradd --create-home --uid 10001 app
WORKDIR /app
COPY run.py ./
COPY configs/ configs/
COPY src/ src/
COPY app/ app/
COPY artifacts/ artifacts/
USER app

EXPOSE 5055
HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=5 \
    CMD python -c "import json, os, urllib.request; u = 'http://127.0.0.1:%s/api/health' % os.environ['MMI_PORT']; exit(json.load(urllib.request.urlopen(u, timeout=4))['status'] != 'ok')"

CMD ["python", "run.py", "serve"]
