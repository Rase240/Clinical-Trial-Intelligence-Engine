# Build stage: install the exact locked packages into /app/.venv.
FROM python:3.12-slim-bookworm AS build
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
# Packages change rarely and code changes often, so install packages first and reuse that layer.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
RUN uv sync --frozen --no-dev --no-editable

# Final stage: no build tools, and no root user.
FROM python:3.12-slim-bookworm
RUN useradd --create-home --uid 1000 app && mkdir -p /app/data && chown app:app /app/data
WORKDIR /app
COPY --from=build /app/.venv ./.venv
COPY ontology ./ontology
COPY evaluation/questions.jsonl ./evaluation/questions.jsonl
# The model itself goes to /app/data. HF_HOME only holds download scratch files, and the rest of the
# file system may be read-only.
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1 HF_HOME=/tmp/huggingface
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD \
    ["python", "-c", "import urllib.request as r; r.urlopen('http://127.0.0.1:8000/health/live', timeout=4)"]
ENTRYPOINT ["ctie"]
CMD ["serve", "--host", "0.0.0.0"]
