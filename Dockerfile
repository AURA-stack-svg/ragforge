FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY data ./data
RUN uv pip install --system . && ragforge ingest data/docs --index /app/.index
ENV RAGFORGE_INDEX=/app/.index
EXPOSE 8000
CMD ["uvicorn", "ragforge.api:app", "--host", "0.0.0.0", "--port", "8000"]
