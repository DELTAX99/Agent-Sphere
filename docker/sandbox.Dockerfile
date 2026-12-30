FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOME=/tmp

# Install pinned test runner available inside task sandboxes and graders,
# verify GNU timeout is available, and create the non-root uid/gid 1000 user
# plus mount points required when the root filesystem is mounted read-only.
RUN pip install --no-cache-dir pytest==9.2.0 \
    && timeout --version >/dev/null \
    && groupadd --gid 1000 sandbox \
    && useradd --uid 1000 --gid 1000 --no-create-home --home-dir /tmp --shell /bin/sh sandbox \
    && mkdir -p /workspace /grader /tmp \
    && chown 1000:1000 /workspace /grader \
    && chmod 0755 /workspace /grader \
    && chmod 1777 /tmp

USER 1000:1000
WORKDIR /workspace
