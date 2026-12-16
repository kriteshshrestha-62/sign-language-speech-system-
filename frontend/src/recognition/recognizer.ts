import { predict as forestPredict, type Forest } from "../ml/forest";
import {
  CONFIDENCE_MARGIN,
  CONFIDENCE_THRESHOLD,
  FEATURE_COUNT,
} from "./config";

export interface PredictResponse {
  label: string;
  confidence: number;
  secondConfidence: number;
  margin: number;
}

export interface Recognizer {
  predict(features: ArrayLike<number>): PredictResponse | null;
}

/**
 * Local prediction: forest probabilities plus confidence and top-2 margin
 * gates. Frames below either gate are treated as uncertain (null).
 * Throws on wrong feature count, NaN, infinity, or float32 overflow.
 */
export function createRecognizer(
  forest: Forest,
  threshold: number = CONFIDENCE_THRESHOLD,
  marginThreshold: number = CONFIDENCE_MARGIN,
): Recognizer {
  return {
    predict(features) {
      if (features.length !== FEATURE_COUNT) {
        throw new Error(`Expected ${FEATURE_COUNT} features, got ${features.length}`);
      }
      const result = forestPredict(forest, features);
      if (result.confidence < threshold || result.margin < marginThreshold) {
        return null;
      }
      return {
        label: result.label,
        confidence: result.confidence,
        secondConfidence: result.secondConfidence,
        margin: result.margin,
      };
    },
  };
}
