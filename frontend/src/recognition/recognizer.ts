import { predict as forestPredict, type Forest } from "../ml/forest";
import { CONFIDENCE_THRESHOLD, FEATURE_COUNT } from "./config";

export interface PredictResponse {
  label: string;
  confidence: number;
  confident: boolean;
}

export interface Recognizer {
  predict(features: ArrayLike<number>): PredictResponse;
}

/**
 * Local prediction: forest probabilities plus the confidence threshold.
 * Throws on wrong feature count, NaN, infinity, or float32 overflow.
 */
export function createRecognizer(
  forest: Forest,
  threshold: number = CONFIDENCE_THRESHOLD,
): Recognizer {
  return {
    predict(features) {
      if (features.length !== FEATURE_COUNT) {
        throw new Error(`Expected ${FEATURE_COUNT} features, got ${features.length}`);
      }
      const result = forestPredict(forest, features);
      return {
        label: result.label,
        confidence: result.confidence,
        confident: result.confidence >= threshold,
      };
    },
  };
}
