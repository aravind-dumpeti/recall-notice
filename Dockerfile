FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY recall_notice ./recall_notice
RUN pip install --no-cache-dir .
# bake the two pinned models into the image so the container starts without network access
ENV RECALL_NOTICE_MODELS=/app/models
RUN recall-notice models
COPY data ./data
RUN useradd -m app && mkdir -p /app/var && chown app /app/var
USER app
# This image is a public demo: anyone who opens it can change everything. Do not put private documents in it.
ENV RECALL_NOTICE_DEMO=1 RECALL_NOTICE_OPEN=1 RECALL_NOTICE_DB=/app/var/recall.db
EXPOSE 7860
CMD ["uvicorn", "recall_notice.api:app", "--host", "0.0.0.0", "--port", "7860"]
