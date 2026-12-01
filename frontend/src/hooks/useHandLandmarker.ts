import { useEffect, useState } from "react";
import {
  FilesetResolver,
  HandLandmarker,
} from "@mediapipe/tasks-vision";

const WASM_BASE =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/wasm";
const MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";

interface UseHandLandmarkerResult {
  landmarker: HandLandmarker | null;
  error: string | null;
}

export function useHandLandmarker(): UseHandLandmarkerResult {
  const [landmarker, setLandmarker] = useState<HandLandmarker | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    let instance: HandLandmarker | null = null;

    (async () => {
      try {
        const fileset = await FilesetResolver.forVisionTasks(WASM_BASE);
        instance = await HandLandmarker.createFromOptions(fileset, {
          baseOptions: { modelAssetPath: MODEL_URL, delegate: "GPU" },
          runningMode: "VIDEO",
          numHands: 1,
        });
        if (active) setLandmarker(instance);
      } catch (err) {
        if (active) setError(String(err));
      }
    })();

    return () => {
      active = false;
      instance?.close();
    };
  }, []);

  return { landmarker, error };
}
