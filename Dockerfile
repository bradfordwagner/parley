# parleyd image. Runs on an internal Docker network; the forwarder sidecar is its
# only route in (the API) and out (Kokoro and the model servers on the host).
FROM python:3.12.13-slim

ENV PYTHONUNBUFFERED=1 UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/app/.venv
# Behind a TLS-inspecting proxy: the proxy's CA (PARLEY_CA_CERT, see host/parley-ca), added to
# the system store before anything downloads. pip, uv and httpx (the gateway) read that store
# through these variables; without a CA it is the image's own Debian bundle, unchanged.
ARG PARLEY_CA_PEM=""
ENV SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt PIP_CERT=/etc/ssl/certs/ca-certificates.crt \
    REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt
RUN if [ -n "$PARLEY_CA_PEM" ]; then \
      printf '%s\n' "$PARLEY_CA_PEM" >/usr/local/share/ca-certificates/parley-ca.crt && update-ca-certificates; \
    fi
RUN pip install --no-cache-dir uv==0.13.10
# Thread tools read repos with git and ripgrep (never write: the repos are mounted read-only).
RUN apt-get update && apt-get install -y --no-install-recommends git ripgrep \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
# Dependencies first, from the lock file, so code changes don't reinstall them.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
RUN uv sync --frozen --no-dev

# parleyd listens on 0.0.0.0 inside a container (it checks /.dockerenv).
EXPOSE 7777
CMD ["/app/.venv/bin/parleyd"]
