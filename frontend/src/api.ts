export interface PredictResponse {
  label: string;
  confidence: number;
  confident: boolean;
}

export interface ModelStatus {
  loaded: boolean;
  model_path: string;
  labels: string[];
}

export async function predictLandmarks(
  landmarks: number[],
): Promise<PredictResponse> {
  const res = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ landmarks }),
  });
  if (!res.ok) {
    const body = await res.json().catch(() => null);
    throw new Error(body?.detail ?? `Prediction failed (${res.status})`);
  }
  return res.json();
}

export async function fetchModelStatus(): Promise<ModelStatus> {
  const res = await fetch("/api/model/status");
  if (!res.ok) {
    throw new Error(`Model status failed (${res.status})`);
  }
  return res.json();
}

export async function speak(text: string): Promise<void> {
  const res = await fetch("/api/speak", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  });
  if (!res.ok) {
    const body = await res.json().catch(() => null);
    throw new Error(body?.detail ?? `Speech synthesis failed (${res.status})`);
  }
  const blob = await res.blob();
  await new Audio(URL.createObjectURL(blob)).play();
}
