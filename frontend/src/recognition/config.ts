/**
 * Browser-only recognition settings.
 *
 * Local-only recognition settings shared by the browser app.
 */
export const FEATURE_COUNT = 63; // 21 landmarks x (x, y, z)
export const CONFIDENCE_THRESHOLD = 0.62;
// Top class must beat the runner-up by at least this margin before locking.
export const CONFIDENCE_MARGIN = 0.22;
export const PREDICT_INTERVAL_MS = 150;
// 5 frames x 150 ms = 750 ms lock-in time.
export const STABLE_WINDOW = 5;
export const MODEL_URL = "/model/forest.json";
