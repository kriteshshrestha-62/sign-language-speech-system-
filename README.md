# Sign Language Recognition and Speech Conversion System

Recognizes alphabet signs from a webcam (MediaPipe hand landmarks), classifies
them with a scikit-learn model served by FastAPI, lets the user build words and
sentences in a React UI, and speaks the result via text-to-speech (gTTS).

```
[Webcam + React UI] --landmarks--> [FastAPI backend] --> [RandomForest model]
        |                                  |
        +------- words / sentence -------->|--> [gTTS] --> audio playback
```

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
  src/api.ts             backend client
ml/
  scripts/
    hand_detection.py    debug: webcam hand tracking
    extract_landmarks.py debug: landmark extraction
    collect_dataset.py   dataset collector (A-Z keys, C to capture)
    features.py          shared 63-dim landmark helpers
    train_model.py       trains + saves RandomForest + label encoder
    predict.py           realtime webcam prediction (CLI)
  datasets/              nsl_alphabets.csv (63 features + label)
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
CDN, so the first launch needs internet access.

### ML pipeline

```bash
# 1. Collect data (press a letter key, then C to capture ~30+ samples per letter)
python ml/scripts/collect_dataset.py

# 2. Train (writes ml/models/sign_model.pkl + label_encoder.pkl)
python ml/scripts/train_model.py
# optional: --dataset PATH --model-dir PATH

# 3. CLI realtime prediction
python ml/scripts/predict.py
```

Use the same Python environment for these scripts as for the backend
(they share `ml/requirements.txt` dependencies).

## API

| Method | Path               | Description                                  |
|--------|--------------------|----------------------------------------------|
| GET    | `/`                | Service info + model load state               |
| GET    | `/health`          | Health check                                  |
| POST   | `/api/predict`     | `{ "landmarks": [63 floats] }` → `{ label, confidence, confident }` |
| GET    | `/api/model/status`| Trained labels + model path                   |
| POST   | `/api/speak`       | `{ "text": "HELLO" }` → `audio/mpeg` stream   |

Configuration via environment (prefix `SLR_`): `MODEL_PATH`, `ENCODER_PATH`,
`CONFIDENCE_THRESHOLD`, `TTS_LANG`, `CORS_ORIGINS`.

## Status / next steps

- [ ] Collect a real dataset (currently 1 sample; aim for 26 letters x 30+)
- [ ] Train the real model and measure accuracy
- [ ] Add gestures for space / delete / two-handed signs
- [ ] Word-level recognition (LSTM over landmark sequences)
- [ ] Dockerfile + deployment
