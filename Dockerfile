# syntax=docker/dockerfile:1
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Run as an unprivileged user.
RUN groupadd --system --gid 10001 gateway \
    && useradd --system --uid 10001 --gid gateway --home-dir /app --shell /usr/sbin/nologin gateway

# Install the application (package metadata + app code including app/lua/*.lua).
COPY pyproject.toml README.md ./
COPY app ./app
RUN pip install --no-cache-dir .

# Runtime assets needed by migrations and the provider catalog sync.
COPY alembic.ini ./
COPY alembic ./alembic
COPY config ./config
RUN chown -R gateway:gateway /app

USER gateway
EXPOSE 8080

HEALTHCHECK --interval=15s --timeout=4s --start-period=25s --retries=5 \
    CMD ["python", "-c", "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=3).status == 200 else 1)"]

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080", "--proxy-headers", "--forwarded-allow-ips", "*"]
