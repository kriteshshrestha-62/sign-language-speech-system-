/**
 * Browser-only recognition settings.
 *
 * CONFIDENCE_THRESHOLD matches the previous backend setting
 * (backend/app/config.py: confidence_threshold). PREDICT_INTERVAL_MS and
 * STABLE_WINDOW match the constants previously used in App.tsx.
 */
export const FEATURE_COUNT = 63; // 21 landmarks x (x, y, z)
export const CONFIDENCE_THRESHOLD = 0.6;
export const PREDICT_INTERVAL_MS = 150;
export const STABLE_WINDOW = 8;
export const MODEL_URL = "/model/forest.json";
