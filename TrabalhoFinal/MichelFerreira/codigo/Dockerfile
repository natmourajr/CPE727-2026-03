FROM python:3.11-slim
COPY --from=ghcr.io/astral-sh/uv:0.12.13 /uv /uvx /bin/
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-install-project --extra experimentos --extra notebook
COPY . .
RUN uv sync --locked --extra experimentos --extra notebook

EXPOSE 8888
CMD ["uv", "run", "--locked", "--extra", "experimentos", "--extra", "notebook", "jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root"]
