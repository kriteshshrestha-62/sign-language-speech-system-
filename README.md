# Sign Language Recognition and Speech Conversion System

Recognizes Nepali alphabet signs from a webcam (MediaPipe hand landmarks),
classifies them in the browser with a scikit-learn RandomForest exported to
JSON, lets the user build words and sentences in a React UI, and speaks the
result via text-to-speech (gTTS served by FastAPI).

```
[Webcam + React UI] --landmarks--> [MediaPipe HandLandmarker]
        |                                    |
        +--> [RandomForest forest.json] <----+
        |         (in-browser predict)
        +------- words / sentence --------> [FastAPI /api/speak] --> [gTTS] --> audio
```

The browser does recognition locally; the backend is only needed for speech.

## Project structure

```
backend/                 FastAPI service
  app/
    api/                 routers: /api/predict, /api/model/status, /api/speak
    schemas/             pydantic request/response models
    services/            model loading + TTS synthesis
    config.py            settings (env-prefixed SLR_*)
  requirements.txt
frontend/                Vite + React + TypeScript client
  src/App.tsx            webcam, overlay, prediction, word/sentence builder
  src/hooks/             MediaPipe HandLandmarker loader
  src/recognition/       local model loading + prediction
  src/ml/forest.ts       RandomForest JSON evaluator
  src/api.ts             backend client (speech only)
  public/model/          forest.json (generated, gitignored)
  public/vendor/         local MediaPipe WASM + hand_landmarker.task
ml/
  config/nepali_pilot.json  active labels + dataset/model/export paths
  scripts/
    hand_detection.py    debug: webcam hand tracking
    extract_landmarks.py debug: landmark extraction
    collect_dataset.py   dataset collector (keys 1-9, SPACE auto, C capture)
    features.py          shared 63-dim landmark helpers
    hand_tracker.py      shared MediaPipe Tasks HandLandmarker
    project_config.py    config/path helpers
    train_model.py       trains + saves RandomForest + label encoder
    export_browser_model.py  exports forest.json for the browser
    make_parity_fixtures.py  Python reference outputs for parity tests
    predict.py           realtime webcam prediction (CLI)
  datasets/              collected CSVs (nepali_pilot.csv + metadata)
  models/                sign_model.pkl, label_encoder.pkl (gitignored)
```

## Setup

### Backend (Python 3.12)

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload          # http://127.0.0.1:8000, docs at /docs
```

The server starts even without a trained model; `/api/predict` returns 503
until one exists.

### Frontend

```bash
cd frontend
npm install
npm run dev                            # http://localhost:5173 (proxies /api)
```

The browser tracker (MediaPipe tasks-vision) loads its WASM + model files from
`public/vendor/`, so no internet is needed for tracking.

### ML pipeline

All steps read their paths and label set from `ml/config/nepali_pilot.json`
(edit it to change labels, dataset location or export path).

```bash
# 1. Collect data (press 1-9 to pick a sign, SPACE toggles auto-capture, C captures)
ml/.venv/bin/python ml/scripts/collect_dataset.py
#    -> ml/datasets/nepali_pilot.csv (+ *_meta.csv). Aim for 30+ samples/label.

# 2. Train (reads the dataset from the config, writes ml/models/*.pkl)
ml/.venv/bin/python ml/scripts/train_model.py

# 3. Export for the browser (writes frontend/public/model/forest.json)
ml/.venv/bin/python ml/scripts/export_browser_model.py

# 4. CLI realtime prediction (same model/features as the browser)
ml/.venv/bin/python ml/scripts/predict.py
```

Use the ML virtualenv (`ml/.venv`) for these scripts. After retraining, re-run
the export step; the frontend loads `forest.json` at startup.

### Tests

```bash
cd frontend
npm test              # browser recognition logic
npm run build         # type-check + production build

# Python/JS forest parity (optional, after export; run from the repo root)
cd ..
ml/.venv/bin/python ml/scripts/make_parity_fixtures.py
cd frontend && npm run test:parity
```

## API

| Method | Path               | Description                                  |
|--------|--------------------|----------------------------------------------|
| GET    | `/`                | Service info + model load state               |
| GET    | `/health`          | Health check                                  |
| POST   | `/api/speak`       | `{ "text": "क ख" }` → `audio/mpeg` stream     |
| POST   | `/api/predict`     | Optional server-side prediction: `{ "landmarks": [63 floats] }` |
| GET    | `/api/model/status`| Optional: trained labels + model path         |

The web app does recognition in the browser; `/api/predict` and
`/api/model/status` are kept for scripted/server use. Speech requires internet
access because gTTS calls Google Translate.

Configuration via environment (prefix `SLR_`): `MODEL_PATH`, `ENCODER_PATH`,
`CONFIDENCE_THRESHOLD`, `TTS_LANG` (default `ne`), `CORS_ORIGINS`.

## Status / next steps

- [x] End-to-end wiring: config drives collect → train → export → browser
- [x] Shared MediaPipe Tasks tracker for collector and CLI prediction
- [ ] Collect a real dataset (currently no `nepali_pilot.csv`; 30+ samples/label)
- [ ] Train the real model and measure accuracy
- [ ] Add gestures for space / delete / two-handed signs
- [ ] Word-level recognition (LSTM over landmark sequences)
- [ ] Dockerfile + deployment
