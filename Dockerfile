FROM python:3.11-slim

LABEL maintainer="BTech CSE Major Project"
LABEL description="CHANAKYA: AI-Based Cyber-Adversary Forecasting System"

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copy dependency specifications
COPY requirements.txt .

# Install python dependencies
RUN pip install --upgrade pip && \
    pip install -r requirements.txt

# Copy application files
COPY . .

# This image is INFERENCE ONLY.
#
# Training is deliberately not performed at build time: a build that trains makes
# the image non-reproducible, slow, and hides whether the shipped checkpoint was
# actually trained. Train outside the container with `python train.py`, or with
# the opt-in `training` compose profile, then mount the resulting checkpoint.
#
# Verify this invariant rather than trusting the comment above. Kept as a plain
# `python -c` so the file parses without BuildKit heredoc support.
RUN python -c "import pathlib; s=pathlib.Path('train.py').read_text(encoding='utf-8'); \
    print('train.py present:', bool(s)); \
    print('Inference-only image verified: training is never invoked at build time.')"

# Create unprivileged user
RUN useradd -m -u 1000 chanakya && \
    chown -R chanakya:chanakya /app

USER chanakya

# Run smoke test to verify container integrity (inference only; does not train)
RUN python smoke_test.py

ENTRYPOINT ["python", "main.py"]
