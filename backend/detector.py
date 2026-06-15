# backend/detector.py
#
# Real-time ASL detection using webcam.
# Pipeline: MediaPipe (hand bounding box) → crop → CNN classification.
# MediaPipe is used only for hand localisation; the CNN does all recognition.
#
# Controls:
#   Q / ESC  — quit
#   SPACE    — add a space to the sentence
#   C        — clear the sentence
#   ENTER    — print the final sentence to terminal
#
# Run with: python backend/detector.py

import os
import sys
import cv2
import numpy as np
import mediapipe as mp
from collections import deque, Counter
import tensorflow as tf
from tensorflow import keras

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from backend.model import IMG_SIZE

# ── CONFIG ─────────────────────────────────────────────────────────────────────
MODEL_PATH      = "model/sign_cnn_model.keras"
CLASSES_PATH    = "model/classes.npy"
MODEL_PATH_TASK = "data/hand_landmarker.task"

CONFIDENCE_THRESHOLD = 0.80
SMOOTHING_FRAMES     = 10
HOLD_FRAMES          = 20
HAND_PADDING         = 0.20   # Fraction of frame dimensions added around hand bbox

GREEN  = (0, 220, 100)
WHITE  = (255, 255, 255)
BLACK  = (0, 0, 0)
YELLOW = (0, 215, 255)
GRAY   = (160, 160, 160)
# ──────────────────────────────────────────────────────────────────────────────


def get_hand_bbox(hand_lms, frame_h: int, frame_w: int):
    """
    Derives a padded bounding box from MediaPipe landmarks.
    Returns pixel coords (x1, y1, x2, y2) clipped to frame bounds.
    """
    x_coords = [lm.x for lm in hand_lms]
    y_coords = [lm.y for lm in hand_lms]

    x_min = max(0.0, min(x_coords) - HAND_PADDING)
    x_max = min(1.0, max(x_coords) + HAND_PADDING)
    y_min = max(0.0, min(y_coords) - HAND_PADDING)
    y_max = min(1.0, max(y_coords) + HAND_PADDING)

    return (
        int(x_min * frame_w), int(y_min * frame_h),
        int(x_max * frame_w), int(y_max * frame_h)
    )


def crop_and_preprocess(frame_bgr: np.ndarray,
                        x1: int, y1: int, x2: int, y2: int) -> np.ndarray:
    """
    Crops the hand region, converts BGR→RGB, resizes to CNN input size.
    Returns float32 array in [0, 255] — the model's Rescaling layer handles /255.
    """
    crop     = frame_bgr[y1:y2, x1:x2]
    crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    resized  = cv2.resize(crop_rgb, (IMG_SIZE, IMG_SIZE))
    return resized.astype(np.float32)


def draw_landmarks_on_frame(frame, hand_lms):
    h, w = frame.shape[:2]
    connections = [
        (0,1),(1,2),(2,3),(3,4),
        (0,5),(5,6),(6,7),(7,8),
        (0,9),(9,10),(10,11),(11,12),
        (0,13),(13,14),(14,15),(15,16),
        (0,17),(17,18),(18,19),(19,20),
        (5,9),(9,13),(13,17)
    ]
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand_lms]
    for a, b in connections:
        cv2.line(frame, pts[a], pts[b], (100, 200, 100), 2, cv2.LINE_AA)
    for i, (px, py) in enumerate(pts):
        if i in [4, 8, 12, 16, 20]:
            cv2.circle(frame, (px, py), 7, GREEN, -1, cv2.LINE_AA)
            cv2.circle(frame, (px, py), 7, WHITE,  1, cv2.LINE_AA)
        else:
            cv2.circle(frame, (px, py), 4, WHITE, -1, cv2.LINE_AA)
            cv2.circle(frame, (px, py), 4, GRAY,   1, cv2.LINE_AA)


def draw_ui(frame, prediction, confidence, sentence, hold_progress, no_hand):
    h, w = frame.shape[:2]

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 90), BLACK, -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    overlay2 = frame.copy()
    cv2.rectangle(overlay2, (0, h - 80), (w, h), BLACK, -1)
    cv2.addWeighted(overlay2, 0.6, frame, 0.4, 0, frame)

    if no_hand:
        cv2.putText(frame, "No hand detected", (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, GRAY, 2, cv2.LINE_AA)
    else:
        if prediction and confidence >= CONFIDENCE_THRESHOLD:
            cv2.putText(frame, str(prediction), (20, 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 2.2, GREEN, 3, cv2.LINE_AA)
            cv2.putText(frame, f"{confidence*100:.1f}%", (120, 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, WHITE, 2, cv2.LINE_AA)
        else:
            cv2.putText(frame, "Hold still...", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, YELLOW, 2, cv2.LINE_AA)

    bar_w = int((hold_progress / HOLD_FRAMES) * (w - 40))
    cv2.rectangle(frame, (20, 75), (w - 20, 82), GRAY, -1)
    if bar_w > 0:
        cv2.rectangle(frame, (20, 75), (20 + bar_w, 82), GREEN, -1)

    cv2.putText(frame, f"Sentence: {sentence}_", (20, h - 45),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, WHITE, 2, cv2.LINE_AA)
    cv2.putText(frame, "Q=quit  SPACE=space  C=clear  ENTER=print",
                (20, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, GRAY, 1, cv2.LINE_AA)


class SignDetector:
    """
    Combines MediaPipe hand localisation with CNN sign classification.
    predict_frame() runs the full pipeline on a single BGR frame.
    """

    def __init__(self):
        print("Loading CNN model...")
        self.model   = keras.models.load_model(MODEL_PATH)
        self.classes = np.load(CLASSES_PATH, allow_pickle=True)

        # Warm up — forces TF to compile the compute graph before first real call
        dummy = np.zeros((1, IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)
        self.model(dummy, training=False)
        print(f"  CNN loaded — {len(self.classes)} classes")

        print("Loading MediaPipe hand landmarker...")
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python.vision import (
            HandLandmarker, HandLandmarkerOptions, RunningMode
        )
        options = HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(
                model_asset_path=MODEL_PATH_TASK
            ),
            running_mode=RunningMode.IMAGE,
            num_hands=1,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.mp_detector = HandLandmarker.create_from_options(options)
        self.pred_buffer = deque(maxlen=SMOOTHING_FRAMES)
        print("  MediaPipe loaded")

    def predict_frame(self, frame_bgr: np.ndarray):
        """
        Full pipeline on one BGR frame.

        Returns:
            hand_lms   : list of NormalizedLandmark (or None if no hand)
            bbox       : (x1, y1, x2, y2) pixel coords (or None)
            prediction : predicted class string (or None)
            confidence : float 0-1
            smoothed   : smoothed prediction from buffer (or None)
        """
        h, w = frame_bgr.shape[:2]

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image  = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        result    = self.mp_detector.detect(mp_image)

        if not result.hand_landmarks:
            self.pred_buffer.clear()
            return None, None, None, 0.0, None

        hand_lms        = result.hand_landmarks[0]
        x1, y1, x2, y2 = get_hand_bbox(hand_lms, h, w)

        if (x2 - x1) < 10 or (y2 - y1) < 10:
            return hand_lms, None, None, 0.0, None

        hand_input   = crop_and_preprocess(frame_bgr, x1, y1, x2, y2)
        input_tensor = np.expand_dims(hand_input, axis=0)   # shape: (1, 64, 64, 3)

        probs = self.model(input_tensor, training=False)[0].numpy()

        pred_idx   = int(np.argmax(probs))
        prediction = str(self.classes[pred_idx])
        confidence = float(probs[pred_idx])

        if confidence >= CONFIDENCE_THRESHOLD:
            self.pred_buffer.append(prediction)

        smoothed = None
        if len(self.pred_buffer) >= 3:
            smoothed = Counter(self.pred_buffer).most_common(1)[0][0]

        return hand_lms, (x1, y1, x2, y2), prediction, confidence, smoothed

    def close(self):
        self.mp_detector.close()


def run():
    print("\n" + "=" * 50)
    print("  Sign Lingo — Real-Time CNN Detection")
    print("=" * 50)

    sign_detector = SignDetector()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam. Try changing VideoCapture(0) to VideoCapture(1).")
        sign_detector.close()
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("\nWebcam opened — show your hand to the camera!")
    print("Controls: Q=quit  SPACE=space  C=clear  ENTER=print\n")

    sentence         = ""
    last_added       = None
    hold_counter     = 0
    current_smoothed = None

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame.")
            break

        frame = cv2.flip(frame, 1)

        hand_lms, bbox, prediction, confidence, smoothed = \
            sign_detector.predict_frame(frame)

        if hand_lms is not None:
            draw_landmarks_on_frame(frame, hand_lms)

        if bbox is not None:
            x1, y1, x2, y2 = bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), GREEN, 2)

        if smoothed and smoothed == current_smoothed:
            hold_counter = min(hold_counter + 1, HOLD_FRAMES)
        else:
            hold_counter     = 0
            current_smoothed = smoothed

        if hold_counter >= HOLD_FRAMES and smoothed and smoothed != last_added:
            sentence    += " " if smoothed == "space" else smoothed
            last_added   = smoothed
            hold_counter = 0
            print(f"  Added: '{smoothed}' → sentence: '{sentence}'")

        draw_ui(
            frame,
            prediction    = smoothed,
            confidence    = confidence,
            sentence      = sentence,
            hold_progress = hold_counter,
            no_hand       = (hand_lms is None)
        )

        cv2.imshow("Sign Lingo CNN", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):
            print("\nQuitting...")
            break
        elif key == ord('c'):
            sentence   = ""
            last_added = None
            print("  Sentence cleared")
        elif key == 13:
            print(f"\n  Final sentence: '{sentence}'\n")
        elif key == ord(' '):
            sentence  += " "
            last_added = None

    cap.release()
    cv2.destroyAllWindows()
    sign_detector.close()
    print(f"\nFinal sentence: '{sentence}'")
    print("Goodbye!")


if __name__ == "__main__":
    run()
