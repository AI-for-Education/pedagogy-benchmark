FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

RUN pip install --no-cache-dir uv

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY scripts/translate_cdpk_gemini.py ./scripts/translate_cdpk_gemini.py
RUN uv sync --frozen --only-group translation --no-install-project

ENTRYPOINT ["/app/.venv/bin/python", "scripts/translate_cdpk_gemini.py"]
