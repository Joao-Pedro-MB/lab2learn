FROM ghcr.io/astral-sh/uv:python3.15-bookworm-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

RUN useradd --create-home --shell /bin/bash labuser
WORKDIR /home/labuser/lab2learn

COPY pyproject.toml uv.lock* README.md LICENSE NOTICE.md ./
COPY src ./src
COPY data ./data
COPY notebooks ./notebooks
COPY docs ./docs

RUN chown -R labuser:labuser /home/labuser/lab2learn
USER labuser

RUN uv sync --dev --no-editable

EXPOSE 8888

CMD ["uv", "run", "jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--IdentityProvider.token="]
