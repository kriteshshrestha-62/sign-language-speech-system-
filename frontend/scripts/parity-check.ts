/**
 * Parity test: JavaScript forest evaluation vs scikit-learn reference outputs.
 *
 * Run (see ml/README or the parity step notes):
 *   frontend/node_modules/.bin/esbuild frontend/scripts/parity-check.ts \
 *     --bundle --platform=node --outfile=/tmp/parity-check.cjs
 *   node /tmp/parity-check.cjs <forest.json> <parity_fixtures.json>
 *
 * Exits with code 1 if any case fails.
 */
import { readFileSync } from "node:fs";
import { loadForest, predict, type ForestJson } from "../src/ml/forest";

const PROBA_TOLERANCE = 1e-9;

interface Case {
  name: string;
  x: Array<number | string>;
  error: boolean;
  proba: number[] | null;
  label_index: number | null;
  top2_margin?: number;
}

interface Fixtures {
  n_features: number;
  classes: string[];
  cases: Case[];
}

function decode(v: number | string): number {
  if (typeof v === "number") return v;
  if (v === "NaN") return Number.NaN;
  if (v === "Infinity") return Number.POSITIVE_INFINITY;
  if (v === "-Infinity") return Number.NEGATIVE_INFINITY;
  throw new Error(`Unknown encoded value: ${v}`);
}

function main(): number {
  const [forestPath, fixturesPath] = process.argv.slice(2);
  if (!forestPath || !fixturesPath) {
    console.error("usage: parity-check <forest.json> <parity_fixtures.json>");
    return 2;
  }

  const forest = loadForest(JSON.parse(readFileSync(forestPath, "utf-8")) as ForestJson);
  const fixtures = JSON.parse(readFileSync(fixturesPath, "utf-8")) as Fixtures;

  const failures: string[] = [];
  let maxProbaDiff = 0;
  let maxDiffCase = "";
  let labelMatches = 0;
  let tieSkips = 0;
  let expectedErrorsMatched = 0;
  let unexpectedErrors = 0;
  const groups = new Map<string, { cases: number; maxDiff: number }>();

  if (forest.nFeatures !== fixtures.n_features) failures.push("feature count differs");
  if (JSON.stringify(forest.classes) !== JSON.stringify(fixtures.classes)) {
    failures.push(`class list differs: ${forest.classes} vs ${fixtures.classes}`);
  }

  for (const c of fixtures.cases) {
    const group = c.name.replace(/_\d+$/, "");
    const stat = groups.get(group) ?? { cases: 0, maxDiff: 0 };
    stat.cases++;
    groups.set(group, stat);

    const x = c.x.map(decode);
    let js: ReturnType<typeof predict> | null = null;
    let jsError: string | null = null;
    try {
      js = predict(forest, x);
    } catch (err) {
      jsError = String((err as Error).message);
    }

    if (c.error) {
      if (jsError !== null) {
        expectedErrorsMatched++;
      } else {
        failures.push(`${c.name}: expected an error, JS returned ${js?.label}`);
      }
      continue;
    }
    if (jsError !== null || js === null) {
      unexpectedErrors++;
      failures.push(`${c.name}: JS threw "${jsError}" but Python returned a result`);
      continue;
    }

    const refProba = c.proba!;
    if (refProba.length !== js.proba.length) {
      failures.push(`${c.name}: probability length differs`);
      continue;
    }
    let caseDiff = 0;
    for (let i = 0; i < refProba.length; i++) {
      caseDiff = Math.max(caseDiff, Math.abs(refProba[i] - js.proba[i]));
    }
    stat.maxDiff = Math.max(stat.maxDiff, caseDiff);
    if (caseDiff > maxProbaDiff) {
      maxProbaDiff = caseDiff;
      maxDiffCase = c.name;
    }
    if (caseDiff > PROBA_TOLERANCE) {
      failures.push(`${c.name}: probability difference ${caseDiff.toExponential(2)} exceeds tolerance`);
    }

    if (js.index === c.label_index) {
      labelMatches++;
    } else if ((c.top2_margin ?? 1) <= PROBA_TOLERANCE) {
      // A near-exact tie: either side is a valid argmax at this precision.
      tieSkips++;
    } else {
      failures.push(`${c.name}: label ${js.index} (JS) vs ${c.label_index} (Python)`);
    }
  }

  const totalValid = fixtures.cases.filter((c) => !c.error).length;
  console.log(`cases: ${fixtures.cases.length} (${totalValid} valid, ${fixtures.cases.length - totalValid} expected errors)`);
  console.log(`tolerance: probabilities within ${PROBA_TOLERANCE}`);
  console.log(`max probability difference: ${maxProbaDiff.toExponential(3)} (case: ${maxDiffCase || "n/a"})`);
  console.log(`labels matching Python: ${labelMatches}/${totalValid}, exact-tie skips: ${tieSkips}`);
  console.log(`invalid inputs rejected by JS: ${expectedErrorsMatched}/${fixtures.cases.length - totalValid}`);
  console.log(`unexpected JS errors on valid inputs: ${unexpectedErrors}`);
  console.log("per group (max probability difference):");
  for (const [name, stat] of groups) {
    console.log(`  ${name.padEnd(20)} cases=${String(stat.cases).padStart(5)}  maxDiff=${stat.maxDiff.toExponential(2)}`);
  }

  if (failures.length > 0) {
    console.log(`\nFAILURES (${failures.length}):`);
    for (const f of failures.slice(0, 20)) console.log(`  - ${f}`);
    return 1;
  }
  console.log("\nPARITY OK");
  return 0;
}

process.exitCode = main();
