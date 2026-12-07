FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MI_ROUTER_HOME=/data \
    MI_ROUTER_HOST=0.0.0.0 \
    MI_ROUTER_PORT=8787

COPY pyproject.toml README.md ./
COPY mi_router ./mi_router
RUN pip install --no-cache-dir .

VOLUME ["/data"]
EXPOSE 8787

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8787/api/health').status==200 else 1)"

CMD ["mi-router", "serve", "--host", "0.0.0.0", "--port", "8787"]
