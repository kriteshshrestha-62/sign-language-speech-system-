/** Landmark extraction, separate from prediction. */
export const LANDMARK_COUNT = 21;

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
