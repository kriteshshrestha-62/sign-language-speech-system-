
import cv2
import csv
import mediapipe as mp
from pathlib import Path

from features import FEATURE_COUNT, extract_landmarks

# Dataset location
ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = ROOT / "ml" / "datasets" / "nsl_alphabets.csv"

# MediaPipe setup
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Create CSV with column names if it doesn't exist
DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)

if not DATASET_PATH.exists():
    with open(DATASET_PATH, "w", newline="") as file:
        writer = csv.writer(file)
        columns = [
            f"feature_{i}" for i in range(FEATURE_COUNT)
        ] + ["label"]
        writer.writerow(columns)

# Open webcam
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError("Unable to open webcam")

selected_label = None
samples_saved = 0

print("Dataset Collector Started")
print("Press A-Z to select an alphabet")
print("Press C to capture a sample")
print("Press Q to quit")

try:
    with mp_hands.Hands(
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7
    ) as hands:

        while camera.isOpened():

            success, frame = camera.read()

            if not success:
                print("Unable to read camera")
                break

            frame = cv2.flip(frame, 1)

            rgb_frame = cv2.cvtColor(
                frame, cv2.COLOR_BGR2RGB
            )

            results = hands.process(rgb_frame)

            landmarks = None

            if results.multi_hand_landmarks:
                hand = results.multi_hand_landmarks[0]

                mp_drawing.draw_landmarks(
                    frame,
                    hand,
                    mp_hands.HAND_CONNECTIONS
                )

                landmarks = extract_landmarks(hand)

            # Display selected alphabet
            cv2.putText(
                frame,
                f"Selected: {selected_label or 'None'}",
                (10, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Saved: {samples_saved}",
                (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.imshow("NSL Dataset Collector", frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            elif key == ord("c"):
                if selected_label and landmarks:
                    with open(
                        DATASET_PATH,
                        "a",
                        newline=""
                    ) as file:
                        writer = csv.writer(file)
                        writer.writerow(
                            landmarks + [selected_label]
                        )

                    samples_saved += 1
                    print(
                        f"Saved {selected_label} | "
                        f"Total: {samples_saved}"
                    )
                else:
                    print(
                        "Select an alphabet and show your hand first"
                    )

            elif ord("a") <= key <= ord("z"):
                selected_label = chr(key).upper()
                print(f"Selected alphabet: {selected_label}")

finally:
    camera.release()
    cv2.destroyAllWindows()
    print("Dataset collection stopped")
