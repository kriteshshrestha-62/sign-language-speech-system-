import { useCallback, useEffect, useRef, useState } from "react";
import {
  DrawingUtils,
  HandLandmarker,
} from "@mediapipe/tasks-vision";

import { speak } from "./api";
import { useHandLandmarker } from "./hooks/useHandLandmarker";
import { PREDICT_INTERVAL_MS, STABLE_WINDOW } from "./recognition/config";
import { flattenHand, type Landmark } from "./recognition/landmarks";
import type { PredictResponse } from "./recognition/recognizer";
import { useLocalModel } from "./recognition/useLocalModel";

export default function App() {
  const { landmarker, error: landmarkerError } = useHandLandmarker();
  const { state: modelState, recognizer } = useLocalModel();

  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const rafRef = useRef<number>(0);
  const historyRef = useRef<string[]>([]);
  const stableRef = useRef<string>("-");
  const lastAppendedRef = useRef<string>("");
  const lastSentRef = useRef<number>(0);

  const [prediction, setPrediction] = useState<PredictResponse | null>(null);
  const [stable, setStable] = useState<string>("-");
  const [word, setWord] = useState<string>("");
  const [words, setWords] = useState<string[]>([]);
  const [backendError, setBackendError] = useState<string | null>(null);
  const [speaking, setSpeaking] = useState(false);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [trackingError, setTrackingError] = useState<string | null>(null);
  const [predictionError, setPredictionError] = useState<string | null>(null);

  const recordStable = useCallback((label: string) => {
    const history = historyRef.current;
    history.push(label);
    if (history.length > STABLE_WINDOW) history.shift();

    const majority = history
      .map((c) => [c, history.filter((x) => x === c).length] as const)
      .sort((a, b) => b[1] - a[1])[0][0];

    if (majority !== stableRef.current) {
      stableRef.current = majority;
      setStable(majority);
      if (majority !== "-" && majority !== lastAppendedRef.current) {
        setWord((w) => w + majority);
        lastAppendedRef.current = majority;
      }
    }
  }, []);

  const handleLandmarks = useCallback(
    (hand: ArrayLike<Landmark>) => {
      // No model loaded (missing or invalid): nothing to predict.
      if (!recognizer) return;
      const now = performance.now();
      if (now - lastSentRef.current < PREDICT_INTERVAL_MS) return;
      lastSentRef.current = now;

      try {
        const p = recognizer.predict(flattenHand(hand));
        setPrediction(p);
        setPredictionError(null);
        if (p.confident) recordStable(p.label);
      } catch (err) {
        setPrediction(null);
        setPredictionError(`Prediction error: ${String(err)}`);
      }
    },
    [recognizer, recordStable],
  );

  useEffect(() => {
    // Same StrictMode pattern as the tracker: a stream that resolves after cleanup
    // is stopped right away, so only one camera stream stays open.
    let cancelled = false;
    let stream: MediaStream | null = null;

    (async () => {
      try {
        const acquired = await navigator.mediaDevices.getUserMedia({
          video: { width: 1280, height: 720 },
        });
        if (cancelled) {
          acquired.getTracks().forEach((track) => track.stop());
          return;
        }
        stream = acquired;
        if (videoRef.current) {
          videoRef.current.srcObject = acquired;
          await videoRef.current.play();
        }
      } catch (err) {
        if (!cancelled) setCameraError(`Camera access failed: ${String(err)}`);
      }
    })();

    return () => {
      cancelled = true;
      stream?.getTracks().forEach((track) => track.stop());
      stream = null;
      if (videoRef.current) videoRef.current.srcObject = null;
    };
  }, []);

  useEffect(() => {
    if (!landmarker) return;

    const loop = () => {
      const video = videoRef.current;
      const canvas = canvasRef.current;
      if (video && canvas && video.readyState >= 2) {
        if (canvas.width !== video.videoWidth) {
          canvas.width = video.videoWidth;
          canvas.height = video.videoHeight;
        }

        let result: ReturnType<HandLandmarker["detectForVideo"]> | null = null;
        try {
          result = landmarker.detectForVideo(video, performance.now());
          // Clear a previous frame error once a frame succeeds again.
          setTrackingError(null);
        } catch (err) {
          // A failed frame must not stop the loop; report it and try the next frame.
          setTrackingError(`Hand tracking error: ${String(err)}`);
        }
        const ctx = canvas.getContext("2d");
        if (result && ctx) {
          ctx.clearRect(0, 0, canvas.width, canvas.height);
          const hand = result.landmarks?.[0];
          if (hand) {
            const drawing = new DrawingUtils(ctx);
            drawing.drawConnectors(hand, HandLandmarker.HAND_CONNECTIONS, {
              color: "#00e5a0",
              lineWidth: 4,
            });
            drawing.drawLandmarks(hand, { color: "#ff4d6d", lineWidth: 1 });

            handleLandmarks(hand);
          } else {
            setPrediction(null);
          }
        }
      }
      rafRef.current = requestAnimationFrame(loop);
    };

    rafRef.current = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(rafRef.current);
  }, [landmarker, handleLandmarks]);

  const saveWord = () => {
    if (!word) return;
    setWords((w) => [...w, word]);
    setWord("");
    lastAppendedRef.current = "";
  };

  const deleteLetter = () => setWord((w) => w.slice(0, -1));

  const clearWord = () => {
    setWord("");
    lastAppendedRef.current = "";
  };

  const clearAll = () => {
    setWords([]);
    setWord("");
    setStable("-");
    stableRef.current = "-";
    historyRef.current = [];
    lastAppendedRef.current = "";
  };

  const speakSentence = () => {
    const text = [...words, word].filter(Boolean).join(" ");
    if (!text) return;
    setSpeaking(true);
    speak(text)
      .then(() => setBackendError(null))
      .catch((err) => setBackendError(String(err.message ?? err)))
      .finally(() => setSpeaking(false));
  };

  const sentence = [...words, word].filter(Boolean).join(" ");

  const modelChip =
    modelState.status === "ready"
      ? { className: "chip ok", text: `loaded (${modelState.labels.length} labels)` }
      : modelState.status === "missing"
        ? { className: "chip bad", text: "not trained" }
        : modelState.status === "error"
          ? { className: "chip bad", text: "error" }
          : { className: "chip", text: "loading..." };

  return (
    <div className="app">
      <header>
        <h1>Sign Language to Speech</h1>
        <div className="chips">
          <span className={modelChip.className}>Model: {modelChip.text}</span>
          <span className={landmarker ? "chip ok" : "chip"}>
            Camera tracker: {landmarker ? "ready" : "loading..."}
          </span>
        </div>
      </header>

      {landmarkerError && (
        <div className="banner error">Tracker failed to load: {landmarkerError}</div>
      )}
      {cameraError && <div className="banner error">{cameraError}</div>}
      {trackingError && <div className="banner error">{trackingError}</div>}
      {modelState.status === "error" && (
        <div className="banner error">Model error: {modelState.message}</div>
      )}
      {predictionError && <div className="banner error">{predictionError}</div>}
      {backendError && <div className="banner error">{backendError}</div>}

      <main>
        <div className="stage">
          <video ref={videoRef} playsInline muted />
          <canvas ref={canvasRef} />
        </div>

        <aside className="panel">
          <div className="letter-box">
            <span className="letter">{prediction?.label ?? "-"}</span>
            <div className="confidence">
              <div
                className="bar"
                style={{ width: `${Math.round((prediction?.confidence ?? 0) * 100)}%` }}
              />
            </div>
            <span className="muted">
              confidence: {(prediction?.confidence ?? 0).toFixed(2)} · stable: {stable}
            </span>
          </div>

          <div className="word-box">
            <label>Current word</label>
            <div className="word">{word || "\u00a0"}</div>
            <label>Sentence</label>
            <div className="sentence">{sentence || "\u00a0"}</div>
          </div>

          <div className="actions">
            <button onClick={saveWord} disabled={!word}>Save word</button>
            <button onClick={deleteLetter} disabled={!word}>Delete letter</button>
            <button onClick={clearWord} disabled={!word}>Clear word</button>
            <button onClick={speakSentence} disabled={!sentence || speaking}>
              {speaking ? "Speaking..." : "Speak"}
            </button>
            <button className="danger" onClick={clearAll} disabled={!sentence && !word}>
              Clear all
            </button>
          </div>
        </aside>
      </main>
    </div>
  );
}
