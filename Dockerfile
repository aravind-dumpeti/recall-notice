# The public demo. Each visitor gets a private in-memory copy of a sample guide, and nothing is kept.
# For real documents, install the app instead (see README.md) and create accounts.
FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY recall_notice ./recall_notice
# bake the two pinned models into the image so the container starts without network access
ENV RECALL_NOTICE_MODELS=/app/models
RUN pip install --no-cache-dir . && recall-notice models
RUN useradd -m -u 1000 app && mkdir -p /app/var && chown app /app/var
USER app
ENV RECALL_NOTICE_OPEN=1 RECALL_NOTICE_DB=/app/var/recall.db \
    RECALL_NOTICE_BATCH=8 OMP_NUM_THREADS=1 MALLOC_ARENA_MAX=2
EXPOSE 7860
CMD ["sh", "-c", "exec uvicorn recall_notice.api:app --host 0.0.0.0 --port ${PORT:-7860} --no-server-header"]
