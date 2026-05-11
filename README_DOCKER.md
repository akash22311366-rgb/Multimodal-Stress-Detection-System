# Docker Deployment Guide – Multimodal Stress Monitor

## Quick Start

```bash
# Build locally
docker build -t stress-monitor:latest .

# Run
docker run -p 8501:8501 stress-monitor:latest

# Open in browser
# http://localhost:8501
```

---

## Files Created

| File | Purpose |
|---|---|
| `Dockerfile` | Multi-stage production build |
| `requirements.txt` | Pinned Python dependencies |
| `.dockerignore` | Excludes training data / caches from build context |
| `docker-compose.yml` | Local dev / staging convenience wrapper |
| `.github/workflows/docker-cicd.yml` | GitHub Actions CI/CD pipeline |

---

## Docker Architecture (Multi-Stage Build)

```
┌─────────────────────────────────────┐
│  STAGE 1 – builder                  │
│  python:3.10-slim                   │
│  + cmake, boost, build-essential    │
│  + compiles dlib from source        │
│  + installs all Python wheels       │
│  → /opt/venv  (copied to stage 2)   │
└────────────────┬────────────────────┘
                 │ COPY --from=builder /opt/venv
┌────────────────▼────────────────────┐
│  STAGE 2 – production               │
│  python:3.10-slim                   │
│  + runtime libs only (ffmpeg,       │
│    portaudio, libsndfile, openblas) │
│  + /opt/venv (pre-built wheels)     │
│  + /app  (source + model files)     │
│  + non-root user (appuser:1001)     │
│  EXPOSE 8501                        │
└─────────────────────────────────────┘
```

**Result:** No compilers or headers in the final image → smaller attack surface.

---

## CI/CD Pipeline (GitHub Actions)

```
git push main  ──►  lint  ──►  build + push  ──►  smoke test
git tag v1.2.3 ──►  lint  ──►  build + push  ──►  smoke test  ──►  GitHub Release
pull_request   ──►  lint  ──►  build (no push)
```

### Pipeline Jobs

| Job | Trigger | What it does |
|---|---|---|
| **lint** | all | `flake8` for syntax errors |
| **build-and-push** | all | Multi-arch build (amd64 + arm64), push to Docker Hub, Trivy scan |
| **smoke-test** | non-PR | Pulls image, starts container, checks `/_stcore/health` |
| **release** | `v*.*.*` tags | Creates a GitHub Release with auto-generated notes |

### Image Tags Produced

| Event | Tags |
|---|---|
| Push to `main` | `:latest`, `:sha-<short>` |
| Push tag `v1.2.3` | `:1.2.3`, `:1.2`, `:sha-<short>` |
| Pull Request | (built, not pushed) |

---

## Secrets Required

Go to **GitHub → Settings → Secrets and variables → Actions** and add:

| Secret | Value |
|---|---|
| `DOCKERHUB_USERNAME` | Your Docker Hub username |
| `DOCKERHUB_TOKEN` | Docker Hub access token (Create at hub.docker.com → Account Settings → Security) |

---

## Docker Compose (Local)

```bash
# Build + run
docker compose up --build

# Run pre-built image
IMAGE_TAG=latest docker compose up

# Stop
docker compose down
```

---

## Hardware Limitations in Docker

| Feature | Linux Host | Windows Host |
|---|---|---|
| **Text analysis** | ✅ Full support | ✅ Full support |
| **Audio recording** | ✅ Passthrough via `/dev/snd` | ⚠️ Not supported natively |
| **Webcam** | ✅ Passthrough via `/dev/video0` | ⚠️ Not supported natively |
| **GUI display** | ✅ Via X11/DISPLAY | ❌ Requires VcXsrv or WSLg |

### Linux: Enable webcam & mic passthrough

Uncomment in `docker-compose.yml`:
```yaml
devices:
  - /dev/video0:/dev/video0
  - /dev/snd:/dev/snd
group_add:
  - audio
```

Or via `docker run`:
```bash
docker run -p 8501:8501 \
  --device /dev/video0:/dev/video0 \
  --device /dev/snd:/dev/snd \
  --group-add audio \
  stress-monitor:latest
```

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `HEADLESS` | `1` | Set to `1` to disable `cv2.imshow()` (required in containers) |
| `PYTHONUNBUFFERED` | `1` | Stream logs in real-time |
| `PYTHONDONTWRITEBYTECODE` | `1` | Skip `.pyc` generation |
| `PORT` | `8501` | Streamlit port; Render injects its assigned HTTP port here |

---

## Render Deployment

This repository already includes a production-grade `Dockerfile` and a `render.yaml` service definition for Render.

1. Push this repo to GitHub.
2. In Render, create a new **Web Service**.
3. Select **Docker** as the environment and connect your GitHub repo.
4. Render will use `render.yaml` and build the Docker image from `Dockerfile`.
5. The service will start with `PORT` injected automatically, and the app will bind to that port.

If you want auto-deploy on every push to `main`, enable **Auto Deploy** in the Render service settings.

### Render details

- `render.yaml` defines the Docker service and auto-deploy settings.
- Our `Dockerfile` uses `PORT` so Render can assign the runtime HTTP port.
- The health check path is `/_stcore/health` to keep the service healthy.

---

## Release a New Version

```bash
git tag v1.2.0
git push origin v1.2.0
```

This triggers the full pipeline → builds `:1.2.0` and `:1.2` images → creates a GitHub Release.
