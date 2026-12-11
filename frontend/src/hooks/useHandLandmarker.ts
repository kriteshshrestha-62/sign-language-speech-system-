import { useEffect, useState } from "react";
import {
  FilesetResolver,
  HandLandmarker,
} from "@mediapipe/tasks-vision";

// Served from frontend/public/vendor/mediapipe (no CDN at runtime).
const WASM_BASE = "/vendor/mediapipe/wasm";
const MODEL_URL = "/vendor/mediapipe/models/hand_landmarker.task";

interface UseHandLandmarkerResult {
  landmarker: HandLandmarker | null;
  error: string | null;
}

export function useHandLandmarker(): UseHandLandmarkerResult {
  const [landmarker, setLandmarker] = useState<HandLandmarker | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    // StrictMode runs effects twice. `cancelled` is set by cleanup, which can run
    // before createFromOptions resolves; an instance created after cleanup is
    // closed immediately so it is never leaked.
    let cancelled = false;
    let instance: HandLandmarker | null = null;

    (async () => {
      try {
        const fileset = await FilesetResolver.forVisionTasks(WASM_BASE);
        const created = await HandLandmarker.createFromOptions(fileset, {
          baseOptions: { modelAssetPath: MODEL_URL, delegate: "GPU" },
          runningMode: "VIDEO",
          numHands: 1,
        });
        if (cancelled) {
          created.close();
          return;
        }
        instance = created;
        setLandmarker(created);
      } catch (err) {
        if (!cancelled) setError(String(err));
      }
    })();

    return () => {
      cancelled = true;
      instance?.close();
      instance = null;
      setLandmarker(null);
    };
  }, []);

  return { landmarker, error };
}
