# 🧠 AI Micro-Expression Analyzer

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10+-00897B?style=for-the-badge&logo=google&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8+-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-1.24+-013243?style=for-the-badge&logo=numpy&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

**Real-time facial micro-expression analysis system that estimates stress, hesitation, and emotional leakage — powered by MediaPipe's 478 landmark Face Mesh and OpenCV**

[Features](#-features) • [Installation](#-installation) • [Usage](#-usage) • [How It Works](#-how-it-works) • [Multi-Face Detection](#-multi-face-detection) • [API Reference](#-api-reference)

</div>

---

## 🎯 Overview

This AI-powered system analyzes facial micro-expressions in real-time to detect stress levels and potential indicators of emotional leakage. Using MediaPipe's state-of-the-art Face Mesh technology (478 landmarks including iris tracking), it extracts and analyzes subtle facial movements that are often involuntary and difficult to consciously control.

### Key Applications
- 🎤 **Interview Analysis** — Detect stress patterns during job interviews
- 🔬 **Research** — Study micro-expressions in psychological research
- 🎮 **Gaming/UX** — Real-time emotional feedback for interactive applications
- 📊 **Behavioral Analysis** — Track emotional responses over time

---

## ✨ Features

| Feature | Description | Technical Implementation |
|---------|-------------|-------------------------|
| 👁️ **Eyebrow Movement** | Tracks vertical eyebrow displacement | Distance between brow landmarks and upper eyelid anchor points |
| 👄 **Lip Tension** | Detects clenched or pressed lips | Mouth width/height ratio analysis (relaxed ≈ 2-5, clenched ≈ 40+) |
| 👀 **Blink Rate** | Monitors blink frequency | Eye Aspect Ratio (EAR) per frame with temporal event counting |
| 🔄 **Head Micro-nods** | Captures subtle head movements | Frame-to-frame nose-tip Y delta normalized by head length |
| ⚖️ **Facial Symmetry** | Measures face asymmetry | Left vs right cheek distance to nose tip comparison |
| 👥 **Multi-Face Detection** | Analyze up to 4 faces simultaneously | Independent feature extraction per face with color-coded visualization |

### Stress Level Classification

| Level | Score Range | Indicator | Description |
|-------|------------|-----------|-------------|
| 🟢 **Calm** | < 0.35 | Low stress | Relaxed facial muscles, normal blink rate |
| 🟡 **Slight Stress** | 0.35 - 0.65 | Moderate stress | Some tension detected, elevated indicators |
| 🔴 **High Stress** | ≥ 0.65 | High stress / Possible deception | Multiple elevated indicators, potential emotional leakage |

---

## 🛠️ Tech Stack

<div align="center">

| Technology | Purpose | Version |
|------------|---------|---------|
| <img src="https://raw.githubusercontent.com/devicons/devicon/master/icons/python/python-original.svg" width="20"/> **Python** | Core language | 3.10+ |
| <img src="https://raw.githubusercontent.com/devicons/devicon/master/icons/opencv/opencv-original.svg" width="20"/> **OpenCV** | Camera capture & visualization | 4.8+ |
| 🧠 **MediaPipe** | Face landmark detection (478 points) | 0.10+ |
| <img src="https://raw.githubusercontent.com/devicons/devicon/master/icons/numpy/numpy-original.svg" width="20"/> **NumPy** | Vector math & signal processing | 1.24+ |

</div>

---

## 📦 Installation

### Prerequisites
- Python 3.10 or higher
- Webcam or camera device
- Windows / macOS / Linux

### Quick Setup

```bash
# 1. Clone the repository
git clone https://github.com/your-username/Microexpression-Analyzer.git
cd Microexpression-Analyzer

# 2. Create virtual environment
python -m venv .venv

# 3. Activate virtual environment
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# 4. Install dependencies
pip install -r requirements.txt

# 5. Download the FaceLandmarker model (~4MB)
# Windows (PowerShell):
Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task" -OutFile "AI-MicroExpression-Analyzer/face_landmarker.task"

# macOS/Linux:
curl -L -o AI-MicroExpression-Analyzer/face_landmarker.task \
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
```

---

## 🚀 Usage

### Basic Usage

```bash
# Run with default settings (single face, display enabled)
python -m AI-MicroExpression-Analyzer.main

# Verbose mode with full metric breakdown
python -m AI-MicroExpression-Analyzer.main --verbose

# Headless mode (terminal + CSV logging only)
python -m AI-MicroExpression-Analyzer.main --no-display
```

### Multi-Face Mode

```bash
# Enable multi-face detection (up to 4 faces)
python -m AI-MicroExpression-Analyzer.main --multi-face

# Specify maximum faces to detect
python -m AI-MicroExpression-Analyzer.main --multi-face --max-faces 2
```

### CLI Options

| Flag | Default | Description |
|------|---------|-------------|
| `--camera-index` | `0` | Camera device index |
| `--log-path` | `logs/session.csv` | Path for CSV session log |
| `--no-display` | `false` | Disable OpenCV preview window |
| `--verbose` | `false` | Print full metric breakdown to terminal |
| `--multi-face` | `false` | Enable multi-face detection mode |
| `--max-faces` | `4` | Maximum number of faces to detect |

Press **`q`** in the OpenCV window to quit.

---

## 🔬 How It Works

### Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                        Camera Input                              │
│                     (1280x720 @ 30fps)                          │
└─────────────────────────┬───────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────────┐
│                  MediaPipe FaceLandmarker                        │
│              (478 landmarks per face detected)                   │
│     • Face mesh (468 points) + Iris tracking (10 points)        │
│     • Min detection confidence: 0.7                              │
│     • Min tracking confidence: 0.7                               │
└─────────────────────────┬───────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────────┐
│                   Feature Extraction                             │
│  ┌──────────────┬──────────────┬──────────────┬───────────────┐ │
│  │  Eyebrow     │  Lip         │  Blink       │  Head         │ │
│  │  Raise       │  Tension     │  Rate        │  Nod          │ │
│  └──────────────┴──────────────┴──────────────┴───────────────┘ │
│                            │                                     │
│                   Facial Symmetry Analysis                       │
└─────────────────────────┬───────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────────┐
│                  Stress Estimation Model                         │
│                                                                  │
│   Weighted Sum = Σ (weight_i × min(feature_i / scale_i, 1.5))   │
│                                                                  │
│   Weights: eyebrow(0.3) + lip(0.25) + nod(0.2)                  │
│            + symmetry(0.15) + blink(0.1)                         │
└─────────────────────────┬───────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────────┐
│                      Output                                      │
│  ┌────────────────┬────────────────┬────────────────────────┐   │
│  │  OpenCV        │  Terminal      │  CSV                   │   │
│  │  Dashboard     │  Dashboard     │  Logger                │   │
│  └────────────────┴────────────────┴────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
```

### Feature Extraction Details

1. **Eyebrow Raise Detection**
   - Calculates vertical distance between eyebrow landmarks (55, 107, 46) and upper eyelid anchors
   - Smoothed over 5-frame window to reduce noise
   - Higher values indicate raised eyebrows (surprise, concern)

2. **Lip Tension Analysis**
   - Computes ratio: `mouth_width / mouth_height`
   - Relaxed open mouth ≈ 2-5 ratio
   - Pressed/clenched lips ≈ 40+ ratio
   - Normalized to 0-1 scale for scoring

3. **Blink Rate Monitoring**
   - Uses Eye Aspect Ratio (EAR) algorithm
   - Threshold: 0.23 for blink detection
   - Counts blinks per minute over 60-second sliding window
   - Normal: 15-20/min, Elevated: >25/min

4. **Head Micro-nod Detection**
   - Tracks nose tip (landmark 1) vertical displacement
   - Normalized by head length (nose to chin distance)
   - Smoothed to filter camera shake

5. **Facial Symmetry**
   - Measures left cheek (234) to nose vs right cheek (454) to nose
   - Asymmetry can indicate emotional suppression

---

## 👥 Multi-Face Detection

The analyzer can track and analyze **up to 4 faces simultaneously** in the camera frame.

### How Multi-Face Works

```
┌─────────────────────────────────────────────────────────────┐
│                    Single Frame                              │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐         │
│  │   Face 1    │  │   Face 2    │  │   Face 3    │         │
│  │  (Green)    │  │   (Blue)    │  │  (Yellow)   │         │
│  │  478 pts    │  │  478 pts    │  │  478 pts    │         │
│  └──────┬──────┘  └──────┬──────┘  └──────┬──────┘         │
│         │                │                │                 │
│         ▼                ▼                ▼                 │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐         │
│  │ Extractor 1 │  │ Extractor 2 │  │ Extractor 3 │         │
│  │ (separate   │  │ (separate   │  │ (separate   │         │
│  │  history)   │  │  history)   │  │  history)   │         │
│  └──────┬──────┘  └──────┬──────┘  └──────┬──────┘         │
│         │                │                │                 │
│         ▼                ▼                ▼                 │
│  ┌─────────────────────────────────────────────────────┐   │
│  │     Individual Stress Scores + Combined Display     │   │
│  └─────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
```

### Multi-Face Features

- **Color-coded faces**: Each face gets unique landmark colors (Green, Blue, Yellow, Magenta)
- **Independent tracking**: Each face maintains its own blink history, smoothing buffers, etc.
- **Per-face labels**: Stress level displayed above each detected face
- **Primary focus**: Side panel shows detailed metrics for Face #1 (largest/closest face)
- **CSV logging**: All faces logged with `face_index` column for filtering

---

## 📁 Project Structure

```
AI-MicroExpression-Analyzer/
├── __init__.py              # Package marker
├── main.py                  # Entry point: CLI, main loop, OpenCV visualization
├── face_mesh_module.py      # MediaPipe FaceLandmarker wrapper & camera stream
├── feature_engineering.py   # Extract 5 facial features from 478 landmarks
├── stress_model.py          # Weighted heuristic stress estimator
├── data_logger.py           # CSV session logger with timestamps
├── dashboard.py             # Terminal text dashboard
└── face_landmarker.task     # MediaPipe model (download at setup)

logs/
└── session.csv              # Recorded session data
```

---

## 📊 Data Logging

Session data is automatically logged to CSV with the following columns:

```csv
timestamp,face_index,eyebrow_raise,lip_tension,head_nod_intensity,symmetry_delta,blink_rate,stress_score
```

Use this data for:
- Post-session analysis
- Training custom ML models
- Tracking stress patterns over time
- Research and experimentation

---

## 📐 API Reference

### Core Classes

#### `FaceMeshProcessor`
```python
processor = FaceMeshProcessor(
    max_num_faces=4,           # Up to 4 faces
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7,
)
result = processor.process(frame)       # Single face
result = processor.process_multi(frame) # Multiple faces
```

#### `FeatureExtractor`
```python
extractor = FeatureExtractor(
    smoothing_window=5,     # Frames for smoothing
    blink_threshold=0.23,   # EAR threshold
    blink_window_seconds=60.0,
)
features = extractor.extract(landmark_frame)
```

#### `StressEstimator`
```python
estimator = StressEstimator()
stress_score = estimator.predict(features)
# Returns: StressScore(score=0.42, label="Slight Stress", icon="🟡", level="mild")
```

---

## ⚠️ Limitations & Notes

- **Heuristic-based**: Uses weighted thresholds, not a trained ML classifier
- **Lighting sensitive**: Works best in well-lit environments
- **Frontal face**: Accuracy decreases with profile views
- **Camera quality**: Higher resolution cameras provide better landmark detection
- **macOS users**: May need to grant camera permissions to Terminal/VS Code

---

## 🤝 Contributing

Contributions are welcome! Feel free to:
- Submit bug reports and feature requests
- Fork and submit pull requests
- Improve documentation

---

## 📄 License

This project is open source under the **MIT License** — feel free to use, modify, and distribute.

---

<div align="center">

**Built with ❤️ using MediaPipe, OpenCV, and Python**

</div>
