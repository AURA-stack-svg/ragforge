FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY data ./data
RUN uv pip install --system . && ragforge ingest data/docs --index /app/.index
ENV RAGFORGE_INDEX=/app/.index
# The slim image has no torch, so it starts in extractive mode. For real answers, point it at a free model server:
#   docker run -e RAGFORGE_BACKEND=served -e RAGFORGE_BASE_URL=http://host.docker.internal:11434/v1 \
#              -e RAGFORGE_SERVED_MODEL=qwen2.5:1.5b ...            (Ollama on the host)
ENV RAGFORGE_BACKEND=offline
EXPOSE 8000
CMD ["uvicorn", "ragforge.api:app", "--host", "0.0.0.0", "--port", "8000"]
