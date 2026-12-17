# Dependabot (docker ecosystem) updates the tag and digest together.
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

RUN apt-get update && apt-get install -y --no-install-recommends \
    git && \
    rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.13.13@sha256:b22461f453ec935bce4a4c3f81f6a0b108868936a28d19ba268187a561bb27af /uv /usr/local/bin/uv

# The server and the agent CLI run as this user, not root.
RUN groupadd --gid 1000 app && useradd --uid 1000 --gid app --create-home --shell /usr/sbin/nologin app

WORKDIR /app

# Install exactly what uv.lock pins (no dev packages); --frozen fails if the lock is stale.
COPY pyproject.toml uv.lock ./
RUN UV_PYTHON_DOWNLOADS=never UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy \
    uv sync --frozen --no-dev --no-install-project --no-cache
ENV PATH="/app/.venv/bin:$PATH"

COPY src/ src/

ENV OUTPUT_DIR=/output
ENV ASKBOX_PORT=8082
# The only folders the app writes besides its home (~/.claude for the agent CLI).
RUN mkdir -p /output /tmp/arch-hub && chown app:app /output /tmp/arch-hub

USER app

EXPOSE 8082

# Default: HTTP server mode. Arguments after the image name are added to this command and
# ignored, so one-shot mode needs the entrypoint replaced:
#   docker run --entrypoint python3 ... <image> -m src.agent --question "..."
ENTRYPOINT ["python3", "-m", "src.server"]
