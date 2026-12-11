import { useEffect, useMemo, useState } from "react";

import { MODEL_URL } from "./config";
import { loadModel, type ModelState } from "./modelLoader";
import { createRecognizer, type Recognizer } from "./recognizer";

export interface LocalModel {
  state: ModelState;
  recognizer: Recognizer | null;
}

export function useLocalModel(url: string = MODEL_URL): LocalModel {
  const [state, setState] = useState<ModelState>({ status: "loading" });

  useEffect(() => {
    // StrictMode runs effects twice. Fetches hold no resources, so ignoring a
    // stale response is enough.
    let cancelled = false;
    loadModel(url).then((next) => {
      if (!cancelled) setState(next);
    });
    return () => {
      cancelled = true;
    };
  }, [url]);

  const recognizer = useMemo(
    () => (state.status === "ready" ? createRecognizer(state.forest) : null),
    [state],
  );

  return { state, recognizer };
}
