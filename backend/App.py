# backend/App.py
#
# Flask API server for Sign Lingo CNN.
# Accepts webcam frames from the browser and returns sign predictions.
#
# Pipeline: base64 image → MediaPipe hand bbox → crop → CNN → JSON
#
# Run with: python backend/App.py
# API available at: http://localhost:5000

import os
import sys
import base64
import numpy as np
import cv2
import mediapipe as mp
import tensorflow as tf
from tensorflow import keras
from flask import Flask, request, jsonify
from flask_cors import CORS
from collections import deque, Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from backend.model import IMG_SIZE

# ── CONFIG ─────────────────────────────────────────────────────────────────────
MODEL_PATH      = "model/sign_cnn_model.keras"
CLASSES_PATH    = "model/classes.npy"
MODEL_PATH_TASK = "data/hand_landmarker.task"

CONFIDENCE_THRESHOLD = 0.80
SMOOTHING_FRAMES     = 10
HAND_PADDING         = 0.20
# ──────────────────────────────────────────────────────────────────────────────

app         = Flask(__name__)
CORS(app)

mp_detector = None
classes     = None
pred_buffer = deque(maxlen=SMOOTHING_FRAMES)


# ── Hand helpers (duplicated from detector.py to avoid import side-effects) ────

def _get_hand_bbox(hand_lms, frame_h: int, frame_w: int):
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


def _crop_and_preprocess(frame_bgr: np.ndarray,
                         x1: int, y1: int, x2: int, y2: int) -> np.ndarray:
    crop     = frame_bgr[y1:y2, x1:x2]
    crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    resized  = cv2.resize(crop_rgb, (IMG_SIZE, IMG_SIZE))
    return resized.astype(np.float32)   # [0, 255] — model rescales internally

# ──────────────────────────────────────────────────────────────────────────────


def load_models():
    """Loads the CNN and MediaPipe hand landmarker once at startup."""
    global mp_detector, classes

    print("Loading CNN model...")
    model = keras.models.load_model(MODEL_PATH)

    # Warm up — compile the TF graph before the first real request
    dummy = np.zeros((1, IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)
    model(tf.constant(dummy), training=False)
    print("  CNN model loaded")

    print("Loading class labels...")
    classes = np.load(CLASSES_PATH, allow_pickle=True)
    print(f"  Classes ({len(classes)}): {list(classes)}")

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
    mp_detector = HandLandmarker.create_from_options(options)
    print("  MediaPipe loaded")

    return model


# ── ROUTES ─────────────────────────────────────────────────────────────────────

@app.route("/", methods=["GET"])
def health_check():
    return jsonify({
        "status":  "ok",
        "message": "Sign Lingo CNN API is running",
        "model":   "sign_cnn_model.keras",
        "classes": len(classes) if classes is not None else 0
    })


@app.route("/classes", methods=["GET"])
def get_classes():
    if classes is None:
        return jsonify({"error": "Model not loaded"}), 503
    return jsonify({"classes": classes.tolist(), "count": len(classes)})


@app.route("/predict", methods=["POST"])
def predict():
    """
    Main prediction endpoint.

    Expects JSON body:
    {
        "image": "<base64-encoded image string>"
    }

    Returns JSON:
    {
        "letter":     "A",
        "confidence": 0.97,
        "smoothed":   "A",
        "hand_found": true,
        "all_probs":  {"A": 0.97, "B": 0.01, ...}
    }

    Pipeline:
        decode base64 → MediaPipe hand bbox → crop 64×64 → CNN → softmax
    """
    if mp_detector is None or classes is None:
        return jsonify({"error": "Model not loaded yet"}), 503

    data = request.get_json()
    if not data or "image" not in data:
        return jsonify({"error": "Missing 'image' field in request body"}), 400

    image_b64 = data["image"]
    if "," in image_b64:
        image_b64 = image_b64.split(",")[1]

    try:
        image_bytes = base64.b64decode(image_b64)
        nparr       = np.frombuffer(image_bytes, np.uint8)
        frame_bgr   = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if frame_bgr is None:
            return jsonify({"error": "Could not decode image"}), 400
    except Exception as e:
        return jsonify({"error": f"Image decode failed: {str(e)}"}), 400

    try:
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image  = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        result    = mp_detector.detect(mp_image)
    except Exception as e:
        return jsonify({"error": f"MediaPipe failed: {str(e)}"}), 500

    if not result.hand_landmarks:
        pred_buffer.clear()
        return jsonify({
            "hand_found": False,
            "letter":     None,
            "confidence": 0.0,
            "smoothed":   None,
            "all_probs":  {}
        })

    try:
        h, w            = frame_bgr.shape[:2]
        hand_lms        = result.hand_landmarks[0]
        x1, y1, x2, y2 = _get_hand_bbox(hand_lms, h, w)
        hand_input      = _crop_and_preprocess(frame_bgr, x1, y1, x2, y2)
        input_tensor    = np.expand_dims(hand_input, axis=0)   # (1, 64, 64, 3)

        probs = app.model(input_tensor, training=False)[0].numpy()
    except Exception as e:
        return jsonify({"error": f"Inference failed: {str(e)}"}), 500

    pred_idx   = int(np.argmax(probs))
    letter     = str(classes[pred_idx])
    confidence = float(probs[pred_idx])

    if confidence >= CONFIDENCE_THRESHOLD:
        pred_buffer.append(letter)

    smoothed = None
    if len(pred_buffer) >= 3:
        smoothed = Counter(pred_buffer).most_common(1)[0][0]

    top5_idx  = np.argsort(probs)[::-1][:5]
    all_probs = {str(classes[i]): round(float(probs[i]), 4) for i in top5_idx}

    return jsonify({
        "hand_found": True,
        "letter":     letter,
        "confidence": round(confidence, 4),
        "smoothed":   smoothed,
        "all_probs":  all_probs
    })


# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 50)
    print("  Sign Lingo CNN — Flask API Server")
    print("=" * 50)

    keras_model = load_models()
    app.model   = keras_model

    print("\nAll models loaded. Starting server...")
    print("   API:     http://localhost:5000")
    print("   Health:  GET  http://localhost:5000/")
    print("   Predict: POST http://localhost:5000/predict")
    print("   Classes: GET  http://localhost:5000/classes\n")

    app.run(host="0.0.0.0", port=5000, debug=False, use_reloader=False)
