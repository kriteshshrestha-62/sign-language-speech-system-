/**
 * Isolated tests for browser-only recognition.
 *
 * Uses a synthetic forest built in memory. It never reads the English model
 * (ml/models, ml/archive, ml/exports) and never fetches a real model file.
 *
 * Run:
 *   cd frontend
 *   node_modules/.bin/esbuild scripts/recognition-test.ts --bundle --platform=node --outfile=/tmp/recognition-test.cjs
 *   node /tmp/recognition-test.cjs
 */
import { readdirSync, readFileSync, statSync } from "node:fs";
import { join, resolve } from "node:path";

import { FEATURE_COUNT, CONFIDENCE_THRESHOLD, CONFIDENCE_MARGIN, MODEL_URL, PREDICT_INTERVAL_MS, STABLE_WINDOW } from "../src/recognition/config";
import { flattenHand, normalizeHand } from "../src/recognition/landmarks";
import { loadModel } from "../src/recognition/modelLoader";
import { createRecognizer } from "../src/recognition/recognizer";
import { loadForest, type ForestJson } from "../src/ml/forest";

let passed = 0;
let failed = 0;
function check(name: string, cond: boolean, detail = "") {
  if (cond) {
    passed++;
    console.log(`PASS  ${name}${detail ? "  -- " + detail : ""}`);
  } else {
    failed++;
    console.log(`FAIL  ${name}${detail ? "  -- " + detail : ""}`);
  }
}
function throws(fn: () => unknown): string | null {
  try {
    fn();
    return null;
  } catch (err) {
    return String((err as Error).message);
  }
}

// One tree split on feature 0 at 0.5. Left leaf and right leaf carry given probabilities.
function syntheticForest(left: [number, number], right: [number, number], nFeatures = FEATURE_COUNT): ForestJson {
  return {
    format: "rf-json-v1",
    n_features: nFeatures,
    classes: ["T0", "T1"],
    n_estimators: 1,
    trees: [
      {
        left: [1, -1, -1],
        right: [2, -1, -1],
        feature: [0, -1, -1],
        threshold: [0.5, -2, -2],
        proba: [0, 0, left[0], left[1], right[0], right[1]],
      },
    ],
  };
}

function syntheticThreeClassForest(
  left: [number, number, number],
  right: [number, number, number],
  nFeatures = FEATURE_COUNT,
): ForestJson {
  return {
    format: "rf-json-v1",
    n_features: nFeatures,
    classes: ["T0", "T1", "T2"],
    n_estimators: 1,
    trees: [
      {
        left: [1, -1, -1],
        right: [2, -1, -1],
        feature: [0, -1, -1],
        threshold: [0.5, -2, -2],
        proba: [0, 0, 0, ...left, ...right],
      },
    ],
  };
}

function vector(first: number): number[] {
  const v = new Array(FEATURE_COUNT).fill(0);
  v[0] = first;
  return v;
}

function fakeFetch(response: () => Response | Promise<Response>) {
  const calls: Array<{ url: string; init?: RequestInit }> = [];
  const fn = async (url: string, init?: RequestInit) => {
    calls.push({ url, init });
    return response();
  };
  return { fn, calls };
}

async function main() {
  console.log("== Constants");
  check("threshold is 0.62", CONFIDENCE_THRESHOLD === 0.62);
  check("confidence margin is 0.22", CONFIDENCE_MARGIN === 0.22);
  check("prediction interval is 150 ms", PREDICT_INTERVAL_MS === 150);
  check("smoothing window is 5 frames", STABLE_WINDOW === 5);
  check("model URL is the static file", MODEL_URL === "/model/forest.json");

  console.log("\n== Confidence threshold and top-2 margin");
  const forest = loadForest(syntheticForest([0.65, 0.35], [0.35, 0.65]));
  const rec = createRecognizer(forest);

  const below = createRecognizer(
    loadForest(syntheticThreeClassForest([0.61, 0.39, 0], [0.4, 0.3, 0.3])),
  ).predict(vector(0));
  check("0.61 confidence is uncertain (null)", below === null);

  const narrowMargin = createRecognizer(
    loadForest(syntheticThreeClassForest([0.6, 0.39, 0.01], [0.4, 0.3, 0.3])),
    0.5,
  ).predict(vector(0));
  check("0.60 confidence with 0.21 margin is uncertain (null)", narrowMargin === null);

  const valid = rec.predict(vector(0));
  check(
    "0.65 confidence with 0.30 margin is valid",
    valid !== null &&
      valid.label === "T0" &&
      Math.abs(valid.confidence - 0.65) < 1e-9 &&
      Math.abs(valid.margin - 0.3) < 1e-9,
    valid ? `confidence=${valid.confidence} margin=${valid.margin}` : "null",
  );

  const atBoundary = createRecognizer(
    loadForest(syntheticThreeClassForest([0.62, 0.38, 0], [0.4, 0.3, 0.3])),
  ).predict(vector(0));
  check(
    "0.62 confidence with 0.24 margin boundary is valid",
    atBoundary !== null && atBoundary.label === "T0",
    atBoundary ? `confidence=${atBoundary.confidence} margin=${atBoundary.margin}` : "null",
  );

  const customThreshold = createRecognizer(
    loadForest(syntheticForest([0.41, 0.59], [0.4, 0.6])),
    0.7,
  );
  check("custom threshold is honoured", customThreshold.predict(vector(0)) === null);

  const customMargin = createRecognizer(
    loadForest(syntheticThreeClassForest([0.6, 0.39, 0.01], [0.4, 0.3, 0.3])),
    0.5,
    0.25,
  );
  check("custom margin is honoured", customMargin.predict(vector(0)) === null);

  console.log("\n== Feature validation");
  check("62 features rejected", throws(() => rec.predict(new Array(62).fill(0))) !== null);
  check("64 features rejected", throws(() => rec.predict(new Array(64).fill(0))) !== null);
  check("NaN rejected", throws(() => rec.predict(vector(Number.NaN))) !== null);
  check("Infinity rejected", throws(() => rec.predict(vector(Number.POSITIVE_INFINITY))) !== null);
  check("float32 overflow (3.5e38) rejected", throws(() => rec.predict(vector(3.5e38))) !== null);
  check("float32 max (3.4e38) accepted", throws(() => rec.predict(vector(3.4e38))) === null);
  check("negative zero accepted", throws(() => rec.predict(vector(-0))) === null);

  const hand = Array.from({ length: 21 }, (_, i) => ({ x: i, y: i + 0.5, z: -i }));
  const flat = flattenHand(hand);
  check("flattenHand returns 63 values in x,y,z order", flat.length === 63 && flat[0] === 0 && flat[1] === 0.5 && flat[2] === 0 && flat[60] === 20);
  check("flattenHand rejects 20 landmarks", throws(() => flattenHand(hand.slice(0, 20))) !== null);

  console.log("\n== Wrist-relative normalization");
  const normalizeHandPoints = (points: Array<[number, number, number]>) =>
    normalizeHand(points.flatMap(([x, y, z]) => [x, y, z]));
  const approxEqual = (a: number[], b: number[], eps = 1e-9) =>
    a.length === b.length && a.every((v, i) => Math.abs(v - b[i]) <= eps);

  const basePoints: Array<[number, number, number]> = Array.from(
    { length: 21 },
    (_, i) => [0.1 + i * 0.03, 0.2 - i * 0.01, -0.05 + i * 0.002],
  );
  const baseFlat = basePoints.flatMap(([x, y, z]) => [x, y, z]);
  const normalizedBase = normalizeHand(baseFlat);
  check("normalizeHand rejects wrong length", throws(() => normalizeHand(new Array(62).fill(0))) !== null);
  check(
    "wrist is translated to origin",
    normalizedBase[0] === 0 && normalizedBase[1] === 0 && normalizedBase[2] === 0,
  );
  check(
    "largest xy radius is scaled to 1",
    Math.abs(Math.max(...Array.from({ length: 21 }, (_, i) =>
      Math.hypot(normalizedBase[i * 3], normalizedBase[i * 3 + 1]),
    )) - 1) < 1e-12,
  );

  const shiftedPoints = basePoints.map(
    ([x, y, z]) => [x + 10.5, y - 3.25, z + 0.75] as [number, number, number],
  );
  const shifted = normalizeHandPoints(shiftedPoints);
  check("normalizeHand is translation invariant", approxEqual(normalizedBase, shifted));

  const scaledPoints = basePoints.map(
    ([x, y, z]) => [x * 7.5, y * 7.5, z * 7.5] as [number, number, number],
  );
  const scaled = normalizeHandPoints(scaledPoints);
  check("normalizeHand is scale invariant", approxEqual(normalizedBase, scaled));

  const zeroHand = Array(63).fill(0);
  const normalizedZero = normalizeHand(zeroHand);
  check(
    "zero hand is safe and stays all zeros",
    normalizedZero.length === 63 &&
      normalizedZero.every((v) => Number.isFinite(v) && v === 0),
  );

  console.log("\n== Missing model (404 from static file)");
  const f404 = fakeFetch(() => new Response("", { status: 404 }));
  const missing = await loadModel(MODEL_URL, f404.fn);
  check("404 -> status missing (not an error)", missing.status === "missing");
  check("request uses the static URL with Accept: application/json",
    f404.calls[0]?.url === "/model/forest.json" && (f404.calls[0]?.init?.headers as Record<string, string>)?.Accept === "application/json");

  console.log("\n== Invalid model");
  const cases: Array<[string, () => Response]> = [
    ["not JSON", () => new Response("<html>not json", { status: 200 })],
    ["empty object", () => new Response("{}", { status: 200 })],
    ["wrong format", () => new Response(JSON.stringify({ ...syntheticForest([0.4, 0.6], [0.4, 0.6]), format: "other" }), { status: 200 })],
    ["wrong feature count", () => new Response(JSON.stringify(syntheticForest([0.4, 0.6], [0.4, 0.6], 10)), { status: 200 })],
    ["one class only", () => {
      const one = syntheticForest([0.4, 0.6], [0.4, 0.6]);
      one.classes = ["T0"];
      one.trees[0].proba = [0, 0.4, 0.6];
      return new Response(JSON.stringify(one), { status: 200 });
    }],
    ["array size mismatch", () => {
      const bad = syntheticForest([0.4, 0.6], [0.4, 0.6]);
      bad.trees[0].proba = [0, 0];
      return new Response(JSON.stringify(bad), { status: 200 });
    }],
    ["HTTP 500", () => new Response("boom", { status: 500 })],
  ];
  for (const [name, make] of cases) {
    const state = await loadModel(MODEL_URL, fakeFetch(make).fn);
    check(`invalid: ${name} -> error`, state.status === "error", state.status === "error" ? state.message : state.status);
  }
  const networkDown = await loadModel(MODEL_URL, async () => {
    throw new TypeError("Failed to fetch");
  });
  check("network failure -> error", networkDown.status === "error");

  console.log("\n== Valid synthetic model");
  const ok = await loadModel(MODEL_URL, fakeFetch(() => new Response(JSON.stringify(syntheticForest([0.4, 0.6], [0.1, 0.9])), { status: 200 })).fn);
  check("valid synthetic model -> ready with its labels", ok.status === "ready" && ok.labels.join(",") === "T0,T1");

  console.log("\n== English model is never loaded by the application");
  // Run from frontend/ (npm project root).
  const srcRoot = resolve(process.cwd(), "src");
  const forbidden = ["ml/exports", "english_v0", "sign_model.pkl", "label_encoder.pkl", "nsl_alphabets"];
  const hits: string[] = [];
  const walk = (dir: string) => {
    for (const name of readdirSync(dir)) {
      const full = join(dir, name);
      if (statSync(full).isDirectory()) walk(full);
      else if (/\.(ts|tsx)$/.test(name)) {
        const text = readFileSync(full, "utf-8");
        for (const token of forbidden) if (text.includes(token)) hits.push(`${full}: ${token}`);
      }
    }
  };
  walk(srcRoot);
  check("no source file references English model artifacts", hits.length === 0, hits.join("; ") || "clean");

  const publicModel = resolve(process.cwd(), "public/model");
  let publicFiles: string[] = [];
  try {
    publicFiles = readdirSync(publicModel);
  } catch {
    publicFiles = [];
  }
  check("public/model holds no English artifact", !publicFiles.some((f) => /english|sign_model|label_encoder/.test(f)), publicFiles.join(", ") || "(empty)");

  console.log(`\n${passed} passed, ${failed} failed`);
  return failed === 0 ? 0 : 1;
}

main().then((code) => {
  process.exitCode = code;
});
