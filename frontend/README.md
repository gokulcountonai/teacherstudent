# Frontend — fabric-defect-detection

React 18 + Vite + TypeScript + Tailwind. Talks to the FastAPI backend at `VITE_API_URL` and a WebSocket at `VITE_WS_URL`.

## Develop

```bash
npm install
cp .env.example .env
npm run dev         # http://localhost:5173
```

## Build

```bash
npm run build       # outputs to dist/
npm run preview
```

## Pages

| Route          | Purpose                                                         |
| -------------- | --------------------------------------------------------------- |
| `/`            | Dashboard — live FPS, recent detections, totals                 |
| `/validate`    | Single-image inference with bbox + heatmap overlay              |
| `/batch`       | Batch validation with results table + summary                   |
| `/training`    | Datasets · Jobs · live logs + loss chart                        |
| `/models`      | Model registry — list, activate, upload, delete                 |
| `/settings`    | Thresholds, channels, runtime config                            |
