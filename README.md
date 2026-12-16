# Sign Language Recognition and Speech Conversion System

Recognizes Nepali alphabet signs from a webcam (MediaPipe hand landmarks),
classifies them in the browser with a scikit-learn RandomForest exported to
JSON, lets the user build words and sentences in a React UI, and speaks the
result by playing bundled local audio clips.

The entire application is 100% local and offline-capable: there is no backend
server and no external API, CDN, or internet TTS service at runtime.

```
[Webcam + React UI] --> [MediaPipe HandLandmarker (local WASM + .task)]
        |                              |
        |                     [wrist-relative 63-d normalization]
        |                              |
        +--> [RandomForest forest.json] <--+
        |         (in-browser predict)
        |
        +------- words / sentence --------> [localSpeaker.ts] --> public/audio/*.mp3
```

Recognition, model loading, hand tracking, and speech playback all happen
locally in the browser. The Python ML scripts are only used offline to collect
data, train a model, and export it.

## Project structure

```
frontend/                Vite + React + TypeScript client (no backend)
  src/App.tsx            webcam, overlay, prediction, word/sentence builder
  src/audio/localSpeaker.ts  sequential local MP3 clip playback
  src/hooks/             MediaPipe HandLandmarker loader
  src/recognition/       local model loading, normalization, prediction
  src/ml/forest.ts       RandomForest JSON evaluator
  public/model/          forest.json (generated, gitignored)
  public/audio/          a.mp3, aa.mp3, i.mp3, ka.mp3, kha.mp3 (required clips)
  public/vendor/         local MediaPipe WASM + hand_landmarker.task
ml/
  config/nepali_pilot.json  active labels + dataset/model/export paths
  scripts/
    hand_detection.py    debug: webcam hand tracking
    extract_landmarks.py debug: landmark extraction
    collect_dataset.py   dataset collector (stores raw coordinates)
    features.py          shared 63-dim landmark helpers + normalize_landmarks
    hand_tracker.py      shared MediaPipe Tasks HandLandmarker
    project_config.py    config/path helpers
    train_model.py       normalizes features, trains + saves RF + label encoder
    export_browser_model.py  exports forest.json for the browser
    make_parity_fixtures.py  Python reference outputs for parity tests
    predict.py           realtime webcam prediction (CLI, normalized features)
  datasets/              collected CSVs (nepali_pilot.csv + metadata)
  models/                sign_model.pkl, label_encoder.pkl (gitignored)
```

## Setup

### Frontend (only runtime component)

```bash
cd frontend
npm install
npm run dev                            # http://localhost:5173
```

The browser tracker (MediaPipe tasks-vision) loads its WASM + model files from
`public/vendor/`, and the classifier loads `/model/forest.json`, so no internet
is needed for tracking or recognition.

### Local audio clips

Place the five required MP3 files in `frontend/public/audio/`:

| Label | Clip |
|-------|------|
| अ     | `/audio/a.mp3` |
| आ     | `/audio/aa.mp3` |
| इ     | `/audio/i.mp3` |
| क     | `/audio/ka.mp3` |
| ख     | `/audio/kha.mp3` |

`localSpeaker.ts` plays matching clips sequentially (150 ms between letters,
350 ms between words) and reports a clear `Missing audio clip: ...` error if a
file is absent. No text-to-speech service is contacted.

### ML pipeline (offline, Python 3.12)

All steps read their paths and label set from `ml/config/nepali_pilot.json`
(edit it to change labels, dataset location or export path).

```bash
# 1. Collect raw landmark data (press 1-9 to pick a sign, SPACE toggles
#    auto-capture, C captures). Raw coordinates are stored in the CSV.
ml/.venv/bin/python ml/scripts/collect_dataset.py
#    -> ml/datasets/nepali_pilot.csv (+ *_meta.csv). Aim for 30+ samples/label.

# 2. Train (normalizes each 63-d vector at load time, writes ml/models/*.pkl)
ml/.venv/bin/python ml/scripts/train_model.py

# 3. Export for the browser (writes frontend/public/model/forest.json)
ml/.venv/bin/python ml/scripts/export_browser_model.py

# 4. CLI realtime prediction (same normalization/model/features as the browser)
ml/.venv/bin/python ml/scripts/predict.py
```

Normalization (subtract wrist landmark 0, scale by largest wrist-relative
xy radius with a 1.0 fallback) is applied at training and inference time in
both Python (`features.normalize_landmarks`) and TypeScript
(`recognition/landmarks.normalizeHand`). Collected CSV data remains raw.

Use the ML virtualenv (`ml/.venv`) for these scripts. After retraining, re-run
the export step; the frontend loads `forest.json` at startup.

### Tests

```bash
cd frontend
npm test              # browser recognition + normalization tests
npm run build         # type-check + production build

# Python/JS forest parity (optional, after export; run from the repo root)
ml/.venv/bin/python ml/scripts/make_parity_fixtures.py
cd frontend && npm run test:parity
```

## Runtime API / network calls

None. There is no backend folder, no API proxy, and no external network
request in the application code. Runtime inputs are local camera frames, local
MediaPipe assets, local `forest.json`, and local MP3 audio clips.

## Status / next steps

- [x] End-to-end wiring: config drives collect -> train -> export -> browser
- [x] Shared MediaPipe Tasks tracker for collector and CLI prediction
- [x] 100% local/offline recognition and local audio clip playback
- [x] Wrist-relative normalization parity between Python and TypeScript
- [ ] Collect a real dataset (30+ samples/label for the 5 Nepali labels)
- [ ] Train the real Nepali model and measure accuracy
- [ ] Add gestures for space / delete / two-handed signs
- [ ] Word-level recognition (LSTM over landmark sequences)
- [ ] Dockerfile + deployment
