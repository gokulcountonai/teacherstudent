# Fabric Defect Detection

Real-time fabric defect detection system: a Redis-fed inference service running a Teacher-Student anomaly detector and a lightweight patch classifier, plus a FastAPI control plane and a modern React UI for testing, validation, training, and model management.

![status](https://img.shields.io/badge/status-production--ready-green) ![python](https://img.shields.io/badge/python-3.11-blue) ![react](https://img.shields.io/badge/react-18-61dafb) ![license](https://img.shields.io/badge/license-MIT-lightgrey)

## Architecture

```
┌──────────────┐     channel1     ┌─────────────────────┐     channel2     ┌──────────────┐
│  Camera/PLC  │ ───────────────▶ │  Inference Service  │ ───────────────▶ │  Downstream  │
│  publishers  │     (pickle)     │  (Teacher-Student   │      (JSON)      │  consumers   │
└──────────────┘                  │   + classifier)     │                  └──────────────┘
                                  └──────────┬──────────┘
                                             │ shared registry / events
                                             ▼
                            ┌─────────────────────────────────┐
                            │       FastAPI control plane     │
                            │  - single/batch validation      │
                            │  - training job manager         │
                            │  - model registry               │
                            │  - WebSocket live events        │
                            └────────────────┬────────────────┘
                                             │ REST + WS
                                             ▼
                            ┌─────────────────────────────────┐
                            │    React + Vite + Tailwind UI   │
                            │  Dashboard · Validate · Train · │
                            │  Models · Settings              │
                            └─────────────────────────────────┘
```

## Components

| Component       | Tech                                                 | Path        |
| --------------- | ---------------------------------------------------- | ----------- |
| Inference svc   | Python · PyTorch · Redis pub/sub                     | `backend/`  |
| Control plane   | FastAPI · Uvicorn · WebSockets                       | `backend/`  |
| Training jobs   | Threaded job manager · streaming logs                | `backend/`  |
| Web UI          | React 18 · Vite · TypeScript · Tailwind · TanStack   | `frontend/` |
| Orchestration   | Docker Compose · GitHub Actions                      | repo root   |

## Quick start

```bash
# 1. Bring up Redis, the inference service, the API, and the UI
docker compose up --build

# 2. Open the UI
open http://localhost:5173

# 3. Push a synthetic test frame to channel1
docker compose exec api python scripts/seed_demo.py
```

## Repo layout

```
fabric-defect-detection/
├── backend/                    Python service + FastAPI + training
│   ├── src/fabric_defect/      Library code (importable package)
│   │   ├── config.py
│   │   ├── decoder.py
│   │   ├── models/             Teacher-Student & classifier nets
│   │   ├── inference/          Engine + post-processing
│   │   ├── redis_bridge/       Pub/sub handler + service loop
│   │   ├── training/           Datasets + train loops + job manager
│   │   ├── registry/           Model registry (versioned weights)
│   │   └── api/                FastAPI app, routers, WebSockets
│   ├── scripts/                run_service.py · run_api.py · seed_demo.py
│   ├── tests/                  pytest suites
│   └── data/                   (gitignored) datasets · models · uploads
│
├── frontend/                   React UI
│   ├── src/
│   │   ├── pages/              Dashboard · Validate · Batch · Training · Models · Settings
│   │   ├── components/         Layout · DetectionCanvas · UI primitives
│   │   ├── lib/                api · ws · utils
│   │   └── hooks/              React hooks
│   └── public/
│
├── docker-compose.yml
├── Makefile
├── .github/workflows/ci.yml
└── docs/                       Architecture notes
```

## Development

See the per-component READMEs:
- [`backend/README.md`](backend/README.md)
- [`frontend/README.md`](frontend/README.md)

Common tasks via the `Makefile`:

```bash
make install        # install backend + frontend deps
make dev            # run everything locally (no Docker)
make test           # run backend unit tests
make lint           # ruff + eslint
make docker-up      # docker compose up --build
make docker-down    # tear down
```

## Configuration

All configuration is via environment variables. Copy `.env.example` to `.env` and edit. Both the inference service and the API read the same set.

## License

MIT — see [`LICENSE`](LICENSE).
