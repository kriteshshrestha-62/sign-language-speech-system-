/** Landmark extraction, separate from prediction. */
export const LANDMARK_COUNT = 21;
export const FEATURE_COUNT = LANDMARK_COUNT * 3;

export interface Landmark {
  x: number;
  y: number;
  z: number;
}

/**
 * Flatten one hand into [x0, y0, z0, x1, y1, z1, ...].
 * Same order and values as the Python collector (extract_landmarks_from_tasks).
 */
export function flattenHand(hand: ArrayLike<Landmark>): number[] {
  if (hand.length !== LANDMARK_COUNT) {
    throw new Error(`Expected ${LANDMARK_COUNT} landmarks, got ${hand.length}`);
  }
  const flat: number[] = [];
  for (let i = 0; i < hand.length; i++) {
    const lm = hand[i];
    flat.push(lm.x, lm.y, lm.z);
  }
  return flat;
}

/**
 * Wrist-relative translation/scale normalization.
 * Matches ml/scripts/features.py normalize_landmarks() exactly:
 * subtract the wrist (landmark 0), scale by the largest wrist-relative
 * xy distance (or 1.0 for a zero hand), then divide x, y and z by that scale.
 */
export function normalizeHand(flat: number[]): number[] {
  if (flat.length !== FEATURE_COUNT) {
    throw new Error(`Expected ${FEATURE_COUNT} features, got ${flat.length}`);
  }

  const wristX = flat[0];
  const wristY = flat[1];
  const wristZ = flat[2];
  const points: Array<[number, number, number]> = [];

  for (let i = 0; i < FEATURE_COUNT; i += 3) {
    points.push([
      flat[i] - wristX,
      flat[i + 1] - wristY,
      flat[i + 2] - wristZ,
    ]);
  }

  const scale =
    Math.max(...points.map(([x, y]) => Math.hypot(x, y))) || 1.0;

  const normalized: number[] = [];
  for (const [x, y, z] of points) {
    normalized.push(x / scale, y / scale, z / scale);
  }
  return normalized;
}
