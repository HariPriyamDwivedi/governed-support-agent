FROM node:26-slim AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.15-slim AS build
WORKDIR /build
COPY requirements.lock .
RUN python -m venv /opt/venv \
 && /opt/venv/bin/pip install --no-cache-dir --require-hashes -r requirements.lock

FROM python:3.15-slim
RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin app \
 && install -d -o app -g app -m 700 /app/var
COPY --from=build /opt/venv /opt/venv
WORKDIR /app
COPY support_agent/ support_agent/
COPY config/ config/
COPY data/kb/ data/kb/
COPY data/ontology.yaml data/orders.json data/
COPY --from=web /web/dist frontend/dist/

# Everything the service writes goes under /app/var (a volume) or /tmp, so the
# rest of the file system can be read-only.
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HOME=/tmp \
    LITELLM_LOCAL_MODEL_COST_MAP=True \
    SUPPORT_AGENT_DB=/app/var/runtime.sqlite \
    SUPPORT_AGENT_CHECKPOINTS=/app/var/checkpoints.sqlite \
    SUPPORT_AGENT_AUDIT=/app/var/audit.jsonl \
    SUPPORT_AGENT_TRACE=/app/var/traces.jsonl \
    SUPPORT_AGENT_CHROMA=/app/var/chroma \
    SUPPORT_AGENT_FILES=/app/var/uploads \
    SUPPORT_AGENT_MODEL_CACHE=/app/var/models \
    SUPPORT_AGENT_SECRET_FILE=/app/var/token.key

USER 10001
VOLUME /app/var
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=60s --retries=3 \
  CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health', timeout=2)"]
# One worker: placeholders and rate limits live in the process's memory.
CMD ["uvicorn", "--factory", "support_agent.api:create_app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
