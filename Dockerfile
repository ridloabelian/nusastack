FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/cache/huggingface \
    NUSASTACK_HOST=0.0.0.0 \
    NUSASTACK_PORT=8765

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY space_live_api/static ./space_live_api/static

RUN pip install --no-cache-dir . && mkdir -p /cache/huggingface

EXPOSE 8765

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/health', timeout=3)" || exit 1

CMD ["nusastack", "serve", "--host", "0.0.0.0", "--port", "8765", "--ui-dir", "/app/space_live_api/static"]
