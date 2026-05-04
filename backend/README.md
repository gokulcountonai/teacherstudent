# Backend — fabric-defect

Two long-running processes share the same `fabric_defect` library:

1. **Inference service** (`scripts/run_service.py`) — subscribes to Redis `channel1`, runs the Teacher-Student anomaly detector + classifier, publishes detections to `channel2`.
2. **API server** (`scripts/run_api.py`) — FastAPI control plane for the React UI: single/batch validation, training jobs, model registry, live event stream over WebSocket.

## Local development

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# In separate terminals:
python scripts/run_service.py      # the inference worker
python scripts/run_api.py          # FastAPI on :8000
python scripts/seed_demo.py        # publishes a few synthetic frames
```

## Layout

```
src/fabric_defect/
├── config.py               Settings (env-driven via pydantic-settings)
├── decoder.py              pickle bytes -> numpy image
├── models/
│   ├── teacher_student.py  Multi-scale TS anomaly model (ResNet-18 backbone)
│   └── classifier.py       Lightweight 5-class patch classifier
├── inference/
│   ├── engine.py           Pre/post-process, FP16, warmup
│   └── postprocess.py      Threshold -> contours -> bboxes
├── redis_bridge/
│   ├── handler.py          redis-py pub/sub wrapper, auto-reconnect
│   └── service.py          Worker loop, queue, stats
├── training/
│   ├── datasets.py         Folder-based image datasets
│   ├── train_student.py    TS student training loop
│   ├── train_classifier.py Patch classifier training loop
│   └── jobs.py             In-process job manager + log streaming
├── registry/
│   └── model_registry.py   Versioned weights + active-model selection
└── api/
    ├── app.py              FastAPI factory
    ├── deps.py             DI singletons (engine, registry, jobs)
    ├── schemas.py          Pydantic request/response models
    ├── ws.py               WebSocket endpoints
    └── routers/
        ├── health.py
        ├── inference.py
        ├── training.py
        ├── models.py
        └── stats.py
```

## Tests

```bash
pytest -q
```
