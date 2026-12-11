FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/tmp/hf_cache \
    NUSASTACK_ORT_THREADS=2 \
    NUSASTACK_HOST=0.0.0.0 \
    PORT=7860

RUN useradd -m -u 1000 user \
    && mkdir -p /tmp/hf_cache /home/user/app \
    && chown -R user:user /tmp/hf_cache /home/user/app

WORKDIR /home/user/app

RUN pip install --no-cache-dir "nusastack==2.3.0"

COPY --chown=user:user app.py ./app.py
COPY --chown=user:user static ./static

USER user

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import os,urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",\"7860\")}/health', timeout=3)" || exit 1

CMD ["python", "app.py"]
