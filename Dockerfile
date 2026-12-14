FROM python:3.12-slim AS build
ENV PIP_NO_CACHE_DIR=1
WORKDIR /src
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip wheel --wheel-dir /wheels ".[anthropic]"

FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 RAG_HOME=/app RAG_PROVIDER=anthropic
COPY --from=build /wheels /wheels
RUN pip install /wheels/*.whl && rm -rf /wheels && useradd --create-home svc
WORKDIR /app
# mount the organisation's guideline library over /app/corpus; the image ships the synthetic set
COPY corpus ./corpus
COPY evals ./evals
USER svc
EXPOSE 8710
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8710/healthz')"
CMD ["ragverify", "serve", "--port", "8710"]
