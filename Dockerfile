# =============================================================================
#  Multimodal Stress Monitor – Production Dockerfile (Multi-Stage)
#  Optimised for CI/CD pipelines (GitHub Actions / GitLab CI / Jenkins)
#
#  Build:  docker build -t stress-monitor:latest .
#  Run:    docker run -p 8501:8501 stress-monitor:latest
#  Health: http://localhost:8501/_stcore/health
# =============================================================================

# ──────────────────────────────────────────────────────────────
# STAGE 1 – builder
#   Compiles dlib from source (requires cmake + g++ only, no boost)
#   and installs all Python wheels into an isolated venv.
# ──────────────────────────────────────────────────────────────
FROM python:3.10-slim AS builder

# dlib needs: cmake, g++, python3-dev.  No boost needed since dlib 19.22+.
RUN apt-get update && apt-get install -y --no-install-recommends \
        cmake \
        g++ \
        build-essential \
        curl \
    && rm -rf /var/lib/apt/lists/*

# Isolated virtual-env – cleanly copyable to the final stage
ENV VIRTUAL_ENV=/opt/venv
RUN python -m venv $VIRTUAL_ENV
ENV PATH="$VIRTUAL_ENV/bin:$PATH"

# Upgrade pip/wheel tooling
RUN pip install --upgrade pip wheel setuptools

# ── Dependency install in cache-friendly order ────────────────
COPY requirements.txt /tmp/requirements.txt

# Install numpy first (many packages link against it at build time)
RUN pip install --no-cache-dir numpy==1.26.4

# Install dlib separately so its long compilation is a discrete cached layer
RUN pip install --no-cache-dir dlib==19.24.6

# Install the rest of the dependencies
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# ──────────────────────────────────────────────────────────────
# STAGE 2 – production runtime
#   Minimal image: venv + app code + model artifacts.
#   No compilers, no cmake, no headers.
# ──────────────────────────────────────────────────────────────
FROM python:3.10-slim AS production

# ── Runtime system libraries only ─────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
        # Audio I/O (sounddevice / wavio)
        portaudio19-dev \
        libsndfile1 \
        # FFmpeg codec support for librosa
        ffmpeg \
        # dlib / OpenBLAS runtime shared libs
        libopenblas0 \
        libgomp1 \
        # Health check
        curl \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# ── Copy the pre-built virtual environment from builder ───────
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
ENV VIRTUAL_ENV=/opt/venv

# ── Security: run as non-root ─────────────────────────────────
RUN groupadd --gid 1001 appgroup \
 && useradd --uid 1001 --gid appgroup --shell /bin/bash --create-home appuser

WORKDIR /app

# ── Copy application code and model artifacts ─────────────────
COPY --chown=appuser:appgroup app.py                                ./
COPY --chown=appuser:appgroup Audio_Model/                          ./Audio_Model/
COPY --chown=appuser:appgroup Text_Model/                           ./Text_Model/
COPY --chown=appuser:appgroup Video_Model/                          ./Video_Model/
COPY --chown=appuser:appgroup shape_predictor_68_face_landmarks.dat ./

# ── Streamlit production config ───────────────────────────────
RUN mkdir -p /app/.streamlit && cat > /app/.streamlit/config.toml << 'EOF'
[server]
address = "0.0.0.0"
port = 8501
headless = true
enableCORS = false
enableXsrfProtection = true

[browser]
gatherUsageStats = false

[logger]
level = "warning"
EOF

# ── Environment flags ─────────────────────────────────────────
# HEADLESS=1 → disables cv2.imshow() so no display server is needed
ENV HEADLESS=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app \
    PORT=8501

USER appuser

EXPOSE 8501

# ── Health check (Streamlit liveness endpoint) ────────────────
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:${PORT}/_stcore/health || exit 1

# ── Entrypoint ────────────────────────────────────────────────
ENTRYPOINT ["sh", "-c", "streamlit run app.py --server.address=0.0.0.0 --server.port=${PORT} --server.headless=true"]
