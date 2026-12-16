/**
 * Browser-side RandomForest inference for the JSON produced by
 * ml/scripts/export_browser_model.py (format "rf-json-v1").
 *
 * Matches scikit-learn's behaviour:
 * - inputs are rounded to float32 before the tree comparisons;
 * - a split sends a sample left when `x <= threshold`;
 * - probabilities are the mean of each tree's normalized leaf distribution;
 * - ties pick the lowest class index (same as numpy argmax);
 * - NaN and infinity (including float32 overflow) are rejected.
 */

export interface ForestJson {
  format: string;
  n_features: number;
  classes: string[];
  n_estimators: number;
  trees: TreeJson[];
  source?: Record<string, string>;
}

interface TreeJson {
  left: number[];
  right: number[];
  feature: number[];
  threshold: number[];
  proba: number[];
}

interface Tree {
  left: Int32Array;
  right: Int32Array;
  feature: Int32Array;
  threshold: Float64Array;
  proba: Float64Array;
}

export interface Forest {
  nFeatures: number;
  classes: string[];
  trees: Tree[];
}

export interface Prediction {
  label: string;
  index: number;
  confidence: number;
  secondConfidence: number;
  margin: number;
  proba: Float64Array;
}

const SUPPORTED_FORMAT = "rf-json-v1";

export function loadForest(json: ForestJson): Forest {
  if (json.format !== SUPPORTED_FORMAT) {
    throw new Error(`Unsupported forest format: ${json.format}`);
  }
  if (json.trees.length !== json.n_estimators) {
    throw new Error("Forest tree count does not match n_estimators");
  }
  const nClasses = json.classes.length;
  const trees = json.trees.map((t, i): Tree => {
    const nodes = t.left.length;
    if (
      t.right.length !== nodes ||
      t.feature.length !== nodes ||
      t.threshold.length !== nodes ||
      t.proba.length !== nodes * nClasses
    ) {
      throw new Error(`Tree ${i} has inconsistent array sizes`);
    }
    for (const f of t.feature) {
      if (f !== -1 && (f < 0 || f >= json.n_features)) {
        throw new Error(`Tree ${i} references feature ${f} outside 0..${json.n_features - 1}`);
      }
    }
    return {
      left: Int32Array.from(t.left),
      right: Int32Array.from(t.right),
      feature: Int32Array.from(t.feature),
      threshold: Float64Array.from(t.threshold),
      proba: Float64Array.from(t.proba),
    };
  });
  return { nFeatures: json.n_features, classes: json.classes, trees };
}

export function predictProba(forest: Forest, features: ArrayLike<number>): Float64Array {
  if (features.length !== forest.nFeatures) {
    throw new Error(`Expected ${forest.nFeatures} features, got ${features.length}`);
  }
  const nClasses = forest.classes.length;

  // scikit-learn evaluates trees on float32 inputs; Float32Array does the same rounding.
  const x = new Float32Array(features.length);
  for (let i = 0; i < x.length; i++) {
    if (!Number.isFinite(features[i])) {
      throw new Error("Input contains NaN or infinity");
    }
    x[i] = features[i];
    if (!Number.isFinite(x[i])) {
      throw new Error("Input is too large for float32");
    }
  }

  const total = new Float64Array(nClasses);
  for (const tree of forest.trees) {
    let node = 0;
    while (tree.left[node] !== -1) {
      node = x[tree.feature[node]] <= tree.threshold[node] ? tree.left[node] : tree.right[node];
    }
    const base = node * nClasses;
    for (let c = 0; c < nClasses; c++) {
      total[c] += tree.proba[base + c];
    }
  }
  for (let c = 0; c < nClasses; c++) {
    total[c] /= forest.trees.length;
  }
  return total;
}

export function predict(forest: Forest, features: ArrayLike<number>): Prediction {
  const proba = predictProba(forest, features);
  let best = 0;
  for (let c = 1; c < proba.length; c++) {
    if (proba[c] > proba[best]) best = c;
  }
  let second = 0;
  for (let c = 0; c < proba.length; c++) {
    if (c !== best && proba[c] > second) second = proba[c];
  }
  const confidence = proba[best];
  return {
    label: forest.classes[best],
    index: best,
    confidence,
    secondConfidence: second,
    margin: confidence - second,
    proba,
  };
}
