import { loadForest, type Forest, type ForestJson } from "../ml/forest";
import { FEATURE_COUNT } from "./config";

export type ModelState =
  | { status: "loading" }
  | { status: "missing" }
  | { status: "error"; message: string }
  | { status: "ready"; forest: Forest; labels: string[] };

type FetchFn = (input: string, init?: RequestInit) => Promise<Response>;

/**
 * Load the exported forest JSON as a static file.
 *
 * - 404 -> "missing" (model not trained yet; not an error).
 * - Network failure, other HTTP errors, invalid JSON, or an invalid model -> "error".
 *
 * Accept: application/json stops the Vite dev server from answering with
 * index.html (SPA fallback), which would otherwise look like a valid 200 response.
 */
export async function loadModel(url: string, fetchFn: FetchFn = fetch): Promise<ModelState> {
  let res: Response;
  try {
    res = await fetchFn(url, { headers: { Accept: "application/json" }, cache: "no-store" });
  } catch (err) {
    return { status: "error", message: `Could not request the model: ${String(err)}` };
  }

  if (res.status === 404) return { status: "missing" };
  if (!res.ok) return { status: "error", message: `Model request failed (HTTP ${res.status})` };

  let json: unknown;
  try {
    json = JSON.parse(await res.text());
  } catch {
    return { status: "error", message: "Model file is not valid JSON" };
  }

  try {
    const forest = loadForest(json as ForestJson);
    if (forest.nFeatures !== FEATURE_COUNT) {
      return {
        status: "error",
        message: `Model expects ${forest.nFeatures} features, app uses ${FEATURE_COUNT}`,
      };
    }
    if (forest.classes.length < 2) {
      return { status: "error", message: "Model must have at least two classes" };
    }
    return { status: "ready", forest, labels: forest.classes };
  } catch (err) {
    return { status: "error", message: `Invalid model: ${(err as Error).message}` };
  }
}
