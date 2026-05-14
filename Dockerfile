# ─── XTB AlgoTrader — Production Docker Image ────────────────────────────────
# Multi-stage build: builder installs deps, final image is lean.
#
# Build:
#   docker build -t xtb-algotrader:latest .
#
# Run locally (demo account):
#   docker run --env-file .env xtb-algotrader:latest
#
# Push to ECR:
#   aws ecr get-login-password | docker login --username AWS --password-stdin <ACCOUNT>.dkr.ecr.<REGION>.amazonaws.com
#   docker tag xtb-algotrader:latest <ACCOUNT>.dkr.ecr.<REGION>.amazonaws.com/xtb-algotrader:latest
#   docker push <ACCOUNT>.dkr.ecr.<REGION>.amazonaws.com/xtb-algotrader:latest

# ─── Stage 1: builder ────────────────────────────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        gcc \
        libhdf5-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt


# ─── Stage 2: runtime ────────────────────────────────────────────────────────
FROM python:3.11-slim AS runtime

WORKDIR /app

# Bring compiled packages from builder
COPY --from=builder /install /usr/local

# System packages needed at runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
        libhdf5-dev \
        ca-certificates \
        curl \
    && rm -rf /var/lib/apt/lists/*

# Application code
COPY . .

# Create non-root user for security
RUN useradd -m -u 1000 trader && chown -R trader:trader /app
USER trader

# Model artefacts directory (can be volume-mounted from EFS)
RUN mkdir -p /app/models/saved

# Healthcheck: engine writes a heartbeat file every 60 s
HEALTHCHECK --interval=60s --timeout=10s --start-period=30s --retries=3 \
    CMD test -f /tmp/algotrader.heartbeat && \
        [ $(($(date +%s) - $(stat -c %Y /tmp/algotrader.heartbeat))) -lt 120 ]

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    TF_CPP_MIN_LOG_LEVEL=2

ENTRYPOINT ["python", "-u", "main.py"]
