FROM python:3.12-slim
WORKDIR /app
ENV GUNICORN_CMD_ARGS="--worker-tmp-dir=/tmp --timeout 150 --workers 1 --threads 2" \
    HF_HOME=/tmp/huggingface TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
COPY requirements.txt requirements-semantic.txt ./
RUN pip install --no-cache-dir -r requirements.txt
ARG INSTALL_SEMANTIC_EMBEDDINGS=1
RUN if [ "$INSTALL_SEMANTIC_EMBEDDINGS" = "1" ]; then \
    pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.6.0 && \
    pip install --no-cache-dir -r requirements-semantic.txt; fi
COPY app.py semantic_service.py vector_index.py ./
# Optional offline model preloading during an authorized network-enabled build.
ARG SEMANTIC_PRELOAD_MODEL=0
RUN if [ "$SEMANTIC_PRELOAD_MODEL" = "1" ]; then HF_HOME=/tmp/huggingface SEMANTIC_LOCAL_ONLY=false python -c "from semantic_service import get_encoder; get_encoder()" && chmod -R a+rX /tmp/huggingface; fi
EXPOSE 8080
CMD ["gunicorn", "-b", "0.0.0.0:8080", "--chdir", "/app", "app:app"]
