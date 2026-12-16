import { useCallback, useEffect, useRef, useState } from "react";
import {
  DrawingUtils,
  HandLandmarker,
} from "@mediapipe/tasks-vision";

import { speakLocalText } from "./audio/localSpeaker";
import HowItWorks from "./HowItWorks";
import { useHandLandmarker } from "./hooks/useHandLandmarker";
import {
  PREDICT_INTERVAL_MS,
  STABLE_WINDOW,
} from "./recognition/config";
import {
  flattenHand,
  normalizeHand,
  type Landmark,
} from "./recognition/landmarks";
import type { PredictResponse } from "./recognition/recognizer";
import { useLocalModel } from "./recognition/useLocalModel";

const SIGNS = ["अ", "आ", "इ", "क", "ख"] as const;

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
  const autoAbortRef = useRef<AbortController | null>(null);

  const [prediction, setPrediction] = useState<PredictResponse | null>(null);
  const [stable, setStable] = useState<string>("-");
  const [word, setWord] = useState<string>("");
  const [words, setWords] = useState<string[]>([]);
  const [autoSpeak, setAutoSpeak] = useState(true);
  const [speakMode, setSpeakMode] = useState<"word" | "sentence">("sentence");
  const [showHowItWorks, setShowHowItWorks] = useState(false);
  const [audioError, setAudioError] = useState<string | null>(null);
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
        if (autoSpeak) {
          autoAbortRef.current?.abort();
          const controller = new AbortController();
          autoAbortRef.current = controller;
          speakLocalText(majority, controller.signal)
            .catch(() => {})
            .finally(() => {
              if (autoAbortRef.current === controller) {
                autoAbortRef.current = null;
              }
            });
        }
      }
    }
  }, [autoSpeak]);

  const handleLandmarks = useCallback(
    (hand: ArrayLike<Landmark>) => {
      // No model loaded (missing or invalid): nothing to predict.
      if (!recognizer) return;
      const now = performance.now();
      if (now - lastSentRef.current < PREDICT_INTERVAL_MS) return;
      lastSentRef.current = now;

      try {
        const p = recognizer.predict(normalizeHand(flattenHand(hand)));
        setPrediction(p);
        setPredictionError(null);
        if (p) recordStable(p.label);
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
              color: "#ffffff",
              lineWidth: 2,
            });
            drawing.drawLandmarks(hand, { color: "#fbbf24", lineWidth: 1 });

            handleLandmarks(hand);
          } else {
            setPrediction(null);
            historyRef.current = [];
            stableRef.current = "-";
            lastAppendedRef.current = "";
            setStable("-");
          }
        }
      }
      rafRef.current = requestAnimationFrame(loop);
    };

    rafRef.current = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(rafRef.current);
  }, [landmarker, handleLandmarks]);

  const saveWord = useCallback(() => {
    if (!word) return;
    setWords((w) => [...w, word]);
    setWord("");
    lastAppendedRef.current = "";
  }, [word]);

  const deleteLetter = useCallback(() => {
    setWord((w) => w.slice(0, -1));
  }, []);

  const clearWord = useCallback(() => {
    setWord("");
    lastAppendedRef.current = "";
  }, []);

  const clearAll = useCallback(() => {
    setWords([]);
    setWord("");
    setStable("-");
    stableRef.current = "-";
    historyRef.current = [];
    lastAppendedRef.current = "";
  }, []);

  const handleClear = useCallback(() => {
    if (word) {
      clearWord();
    } else {
      clearAll();
    }
  }, [word, clearWord, clearAll]);

  const appendCurrent = useCallback(() => {
    const label = prediction?.label;
    if (!label) return;
    setWord((w) => w + label);
    lastAppendedRef.current = label;
  }, [prediction]);

  const sentence = [...words, word].filter(Boolean).join(" ");

  const playText = useCallback(
    (text: string) => {
      if (!text || speaking) return;
      autoAbortRef.current?.abort();
      autoAbortRef.current = null;
      setSpeaking(true);
      setAudioError(null);
      speakLocalText(text)
        .then(() => setAudioError(null))
        .catch((err) => setAudioError(String(err.message ?? err)))
        .finally(() => setSpeaking(false));
    },
    [speaking],
  );

  const spokenText = speakMode === "word" ? word : sentence;

  const speakSelected = useCallback(() => {
    playText(spokenText);
  }, [playText, spokenText]);

  useEffect(() => {
    const handleKeyDown = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      const tag = target?.tagName;
      if (
        tag === "BUTTON" ||
        tag === "INPUT" ||
        tag === "TEXTAREA" ||
        tag === "SELECT" ||
        target?.isContentEditable
      ) {
        return;
      }

      if (event.code === "Space") {
        event.preventDefault();
        speakSelected();
      } else if (event.key === "Enter") {
        event.preventDefault();
        saveWord();
      } else if (event.key === "Backspace") {
        event.preventDefault();
        deleteLetter();
      }
    };

    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [speakSelected, saveWord, deleteLetter]);

  const modelWarning =
    modelState.status === "error"
      ? `Model error: ${modelState.message}`
      : modelState.status === "missing"
        ? "Model not loaded"
        : null;

  const warningMessage =
    cameraError ||
    landmarkerError ||
    modelWarning ||
    trackingError ||
    predictionError ||
    audioError;

  const confidencePct = Math.round((prediction?.confidence ?? 0) * 100);
  const stableDisplay = stable === "-" ? "—" : stable;
  const activeLabel = prediction?.label ?? (stable !== "-" ? stable : null);
  const hintText = prediction
    ? `Detected: ${prediction.label} (${confidencePct}%)`
    : "Show hand clearly in frame";
  const heading = word || prediction?.label || "—";
  const subtitle = prediction
    ? `Detected: ${prediction.label} · Confidence ${prediction.confidence.toFixed(2)} · Locked: ${stableDisplay}`
    : "Sign a letter to start. Best: 2 to 4 signs.";

  return (
    <>
      <div className="app">
      <header className="topbar">
        <span className="brand">Swar</span>
        {warningMessage && (
          <span className="warning-badge" title={warningMessage}>
            {warningMessage}
          </span>
        )}
      </header>

      <main className="workspace">
        <section className="left-col">
          <div className="video-shell">
            <video
              ref={videoRef}
              className="camera-video"
              playsInline
              muted
            />
            <canvas ref={canvasRef} className="camera-canvas" />
            <div className="video-shade" aria-hidden="true" />

            <div className="overlay-pill live-pill">
              <span className="live-dot" aria-hidden="true" />
              LIVE
            </div>

            <div className="overlay-pill hint-pill">{hintText}</div>

            <div className="video-caption">
              Hold each sign steady, then lower your hands.
            </div>
          </div>

          <div className="controls-row">
            <button
              type="button"
              className={`talk-pill ${speaking ? "speaking" : ""}`}
              onClick={speakSelected}
              disabled={!spokenText || speaking}
            >
              <span className="talk-icon" aria-hidden="true" />
              {speaking ? "Speaking..." : "Speak"}
            </button>

            <button
              type="button"
              className="clear-link"
              onClick={handleClear}
              disabled={!sentence && !word}
              title="Clear current word; clears transcript when word is empty"
            >
              Clear
            </button>

            <div className="mode-toggle" role="group" aria-label="Speech mode">
              <button
                type="button"
                className={`mode-btn ${speakMode === "word" ? "active" : ""}`}
                onClick={() => setSpeakMode("word")}
              >
                Word
              </button>
              <button
                type="button"
                className={`mode-btn ${speakMode === "sentence" ? "active" : ""}`}
                onClick={() => setSpeakMode("sentence")}
              >
                Sentence
              </button>
            </div>

            <button
              type="button"
              className={`auto-toggle ${autoSpeak ? "active" : ""}`}
              onClick={() => {
                if (autoSpeak) {
                  autoAbortRef.current?.abort();
                  autoAbortRef.current = null;
                }
                setAutoSpeak((v) => !v);
              }}
              aria-pressed={autoSpeak}
            >
              Auto-Speak: {autoSpeak ? "ON" : "OFF"}
            </button>
          </div>

          <div className="learning-note">
            <span className="learning-icon" aria-hidden="true">
              ✳
            </span>
            <span>
              The model is still learning. Keep your hand steady and sign clearly.
              100% local.{" "}
              <button
                type="button"
                className="note-link"
                onClick={() => setShowHowItWorks(true)}
              >
                How it works
              </button>
            </span>
          </div>
        </section>

        <aside className="right-col">
          <section className="right-card">
            <div className="card-topline">
              <span className="card-label">Current Sign</span>
              <button
                type="button"
                className="idea-pill"
                onClick={appendCurrent}
                disabled={!prediction?.label}
              >
                + Add Current
              </button>
            </div>

            <div className="sign-heading devanagari" aria-live="polite">
              {heading}
            </div>
            <div className="sign-subline">{subtitle}</div>

            <hr className="card-divider" />

            <div className="suggest-label">Or try one of these</div>
            <div className="suggestion-pills">
              {SIGNS.map((letter) => (
                <button
                  key={letter}
                  type="button"
                  className={`suggestion-pill devanagari ${activeLabel === letter ? "active" : ""}`}
                  onClick={() => playText(letter)}
                  aria-label={`Play ${letter}`}
                  title={`Play ${letter}`}
                >
                  {letter}
                </button>
              ))}
            </div>
            <div className="suggestion-pills">
              <button
                type="button"
                className="suggestion-pill"
                onClick={saveWord}
                disabled={!word}
              >
                Save Word
              </button>
              <button
                type="button"
                className="suggestion-pill"
                onClick={deleteLetter}
                disabled={!word}
              >
                ⌫ Backspace
              </button>
            </div>
          </section>

          <section className="right-card transcript-card">
            <span className="card-label">What You Signed</span>
            <div className="transcript-box devanagari" aria-live="polite">
              {sentence || (
                <span className="placeholder">
                  Recognized signs will appear here...
                </span>
              )}
            </div>
          </section>
        </aside>
      </main>
      </div>

      {showHowItWorks && (
        <HowItWorks onClose={() => setShowHowItWorks(false)} />
      )}
    </>
  );
}
