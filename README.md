# sign-lingo
Real-time ASL sign language detection web app


To understand the dataset run  -  python backend/explore_data.py # Sign Lingo — Real-Time ASL Recognition

A real-time American Sign Language (ASL) alphabet recognition system powered by a custom Convolutional Neural Network. Detects 27 hand signs (A–Z + space) live from a webcam with 99.22% accuracy.

---

## Demo Pipeline

```
Webcam Frame → MediaPipe (hand bbox) → CNN (64×64) → Predicted Letter
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| Deep Learning | TensorFlow / Keras |
| Hand Detection | MediaPipe HandLandmarker |
| Image Processing | OpenCV, Pillow |
| API Server | Flask, Flask-CORS |
| Evaluation | Scikit-learn, Matplotlib, Seaborn |
| Language | Python 3.x |

---

## Model

**Architecture:** Custom 4-block CNN (`sign_lingo_cnn`)

```
Input (64×64×3)
→ Conv Block 1: Conv(32)×2 + BN + ReLU + MaxPool + Dropout(0.25)
→ Conv Block 2: Conv(64)×2 + BN + ReLU + MaxPool + Dropout(0.25)
→ Conv Block 3: Conv(128)×2 + BN + ReLU + MaxPool + Dropout(0.25)
→ Conv Block 4: Conv(256) + BN + ReLU + MaxPool + Dropout(0.25)
→ GlobalAveragePooling
→ Dense(512) + BN + ReLU + Dropout(0.50)
→ Dense(27, softmax)
```

| Property | Value |
|---|---|
| Total Parameters | ~731,000 |
| Input Size | 64 × 64 RGB |
| Classes | 27 (A–Z + space) |
| Loss | Categorical Cross-Entropy |
| Optimizer | Adam (lr=0.001) |

---

## Results

| Metric | Value |
|---|---|
| Best Validation Accuracy | **100.00%** (Epoch 10) |
| Overall Accuracy | **99.22%** |
| Macro Avg F1-Score | **99.12%** |
| Validation Samples | 9,271 |

**Best class:** Y — 100% F1  
**Hardest class:** N — 95.14% F1 (visually similar to M)

---

## Dataset

- **Source:** ASL Alphabet Dataset (Kaggle)
- **Size:** ~81,000 images (27 classes × ~3,000 each)
- **Split:** 70% train / 15% val / 15% test

**Augmentation (training only):**
- Random rotation ±8%
- Random translation ±10%
- Random zoom ±12%
- Random brightness ±15%
- No horizontal flip (ASL signs are directional)

---

## Project Structure

```
sign-lingo/
├── backend/
│   ├── model.py              # CNN architecture
│   ├── train.py              # Training pipeline
│   ├── evaluate.py           # Evaluation + charts
│   ├── detector.py           # Real-time webcam detection
│   ├── App.py                # Flask REST API
│   ├── extract_landmarks.py  # Legacy landmark extractor
│   └── utils.py              # Dependency checker
├── data/
│   ├── raw/
│   │   ├── asl_alphabet_train/   # Training images
│   │   └── asl_alphabet_test/    # Test images
│   └── landmarks/
│       └── landmarks.csv         # Legacy landmark CSV
├── model/
│   ├── sign_cnn_model.keras      # Trained CNN model
│   ├── classes.npy               # Class label array
│   ├── training_history.png      # Accuracy/loss curves
│   ├── confusion_matrix.png      # Confusion matrix heatmap
│   └── classification_report.txt # Per-class metrics
├── PROJECT_REPORT.md             # Full technical report
└── README.md
```

---

## Setup

```bash
# 1. Create and activate virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux

# 2. Install dependencies
pip install tensorflow mediapipe opencv-python flask flask-cors \
            numpy pandas scikit-learn matplotlib seaborn pillow tqdm

# 3. Verify installation
python backend/utils.py
```

---

## How to Run

### Train the CNN
```bash
python backend/train.py
```
Trains on raw images from `data/raw/asl_alphabet_train/`.  
Saves best model to `model/sign_cnn_model.keras`.

### Evaluate the Model
```bash
python backend/evaluate.py
```
Generates confusion matrix, per-class accuracy chart, and classification report in `model/`.

### Real-Time Webcam Detection
```bash
python backend/detector.py
```

| Key | Action |
|---|---|
| `Q` / `ESC` | Quit |
| `SPACE` | Add space to sentence |
| `C` | Clear sentence |
| `ENTER` | Print sentence to terminal |

### Start Flask API Server
```bash
python backend/App.py
```
API available at `http://localhost:5000`

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Health check |
| `/classes` | GET | List all 27 classes |
| `/predict` | POST | Predict sign from base64 image |

### Explore the Dataset
```bash
python backend/explore_data.py
```

---

## API Usage

**POST** `/predict`

```json
// Request
{
  "image": "<base64-encoded webcam frame>"
}

// Response
{
  "hand_found": true,
  "letter": "A",
  "confidence": 0.9712,
  "smoothed": "A",
  "all_probs": {
    "A": 0.9712,
    "S": 0.0183,
    "E": 0.0041
  }
}
```

---

## How the CNN Works

The CNN learns ASL signs hierarchically from pixel data:

```
Block 1 → Edges and outlines (finger contours)
Block 2 → Finger shapes (bent, extended, curled)
Block 3 → Partial hand configurations (fist, V-shape, open palm)
Block 4 → Complete sign-level features
Dense   → Final 27-class classification
```

MediaPipe is used **only for hand localisation** (bounding box). The CNN handles all sign recognition — no manual feature extraction required.

---

## For detailed technical documentation see [PROJECT_REPORT.md](PROJECT_REPORT.md)
