from __future__ import annotations

import argparse
import pathlib
from typing import Dict, Tuple

import cv2
import numpy as np

from . import data_logger
from .dashboard import Dashboard
from .face_mesh_module import iter_landmarks_from_camera, iter_multi_landmarks_from_camera, LandmarkFrame, MultiFaceFrame
from .feature_engineering import FeatureExtractor
from .stress_model import StressEstimator, StressScore

# ── Colour palette (BGR) ────────────────────────────────────────
COLORS: Dict[str, Tuple[int, int, int]] = {
    "calm": (0, 200, 0),       # green
    "mild": (0, 200, 255),     # amber / yellow
    "high": (0, 0, 230),       # red
}
FACE_COLORS = [
    (0, 255, 0),    # Green - Face 1
    (255, 0, 0),    # Blue - Face 2
    (0, 255, 255),  # Yellow - Face 3
    (255, 0, 255),  # Magenta - Face 4
]
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GRAY = (60, 60, 60)
DARK_BG = (30, 30, 30)
BAR_BG = (50, 50, 50)
LANDMARK_COLOR = (200, 220, 200)
CONTOUR_COLOR = (180, 200, 180)

# Face mesh connection indices for better visualization
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
             397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
             172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]

LEFT_EYE_INDICES = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
RIGHT_EYE_INDICES = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
LEFT_EYEBROW = [276, 283, 282, 295, 285, 300, 293, 334, 296, 336]
RIGHT_EYEBROW = [46, 53, 52, 65, 55, 70, 63, 105, 66, 107]
LIPS_OUTER = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
LIPS_INNER = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]

WINDOW = "AI Micro-Expression Analyzer"
PANEL_W = 320  # width of side panel


# ── Draw face-mesh dots and contours on the camera image ─────────────
def draw_contour(image: np.ndarray, landmarks: np.ndarray, indices: list, color: Tuple[int, int, int], thickness: int = 1) -> None:
    """Draw connected contour lines for facial features."""
    h, w = image.shape[:2]
    points = []
    for idx in indices:
        if idx < len(landmarks):
            x, y = int(landmarks[idx][0] * w), int(landmarks[idx][1] * h)
            points.append((x, y))
    if len(points) > 1:
        for i in range(len(points) - 1):
            cv2.line(image, points[i], points[i + 1], color, thickness, cv2.LINE_AA)
        # Close the loop
        cv2.line(image, points[-1], points[0], color, thickness, cv2.LINE_AA)


def draw_landmarks(image: np.ndarray, landmarks: np.ndarray, face_color: Tuple[int, int, int] = LANDMARK_COLOR, draw_mesh: bool = True) -> None:
    """Draw face landmarks with improved accuracy visualization."""
    h, w = image.shape[:2]
    
    if draw_mesh:
        # Draw facial feature contours for better accuracy visualization
        draw_contour(image, landmarks, FACE_OVAL, (100, 150, 100), 1)
        draw_contour(image, landmarks, LEFT_EYE_INDICES, (150, 200, 150), 1)
        draw_contour(image, landmarks, RIGHT_EYE_INDICES, (150, 200, 150), 1)
        draw_contour(image, landmarks, LEFT_EYEBROW, (120, 170, 120), 1)
        draw_contour(image, landmarks, RIGHT_EYEBROW, (120, 170, 120), 1)
        draw_contour(image, landmarks, LIPS_OUTER, (140, 190, 140), 1)
        draw_contour(image, landmarks, LIPS_INNER, (160, 210, 160), 1)
    
    # Draw key landmark points with better visibility
    key_points = set(FACE_OVAL + LEFT_EYE_INDICES + RIGHT_EYE_INDICES + 
                     LEFT_EYEBROW + RIGHT_EYEBROW + LIPS_OUTER + LIPS_INNER)
    
    for i, lm in enumerate(landmarks):
        x, y = int(lm[0] * w), int(lm[1] * h)
        if i in key_points:
            cv2.circle(image, (x, y), 2, face_color, -1, cv2.LINE_AA)
        else:
            cv2.circle(image, (x, y), 1, (150, 170, 150), -1)


# ── Draw a horizontal progress bar ──────────────────────────────────
def draw_bar(
    panel: np.ndarray,
    x: int,
    y: int,
    bar_w: int,
    bar_h: int,
    ratio: float,
    color: Tuple[int, int, int],
) -> None:
    ratio = float(np.clip(ratio, 0.0, 1.0))
    cv2.rectangle(panel, (x, y), (x + bar_w, y + bar_h), BAR_BG, -1)
    fill_w = int(bar_w * ratio)
    if fill_w > 0:
        cv2.rectangle(panel, (x, y), (x + fill_w, y + bar_h), color, -1)
    cv2.rectangle(panel, (x, y), (x + bar_w, y + bar_h), WHITE, 1)


# ── Build the side panel ────────────────────────────────────────────
def build_panel(
    height: int,
    features: Dict[str, float],
    stress: StressScore,
    num_faces: int = 1,
    face_index: int = 0,
) -> np.ndarray:
    panel = np.full((height, PANEL_W, 3), DARK_BG, dtype=np.uint8)
    color = COLORS.get(stress.level, WHITE)

    # ── Stress banner ───────────────────────────────────────
    banner_h = 80
    cv2.rectangle(panel, (0, 0), (PANEL_W, banner_h), color, -1)
    level_text = stress.label.upper()
    cv2.putText(panel, level_text, (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, BLACK, 2, cv2.LINE_AA)
    cv2.putText(panel, f"Score: {stress.score:.2f}", (15, 65),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, BLACK, 1, cv2.LINE_AA)
    
    # ── Face count indicator ───────────────────────────────
    if num_faces > 0:
        face_text = f"Faces: {num_faces} | Analyzing: #{face_index + 1}"
        cv2.putText(panel, face_text, (PANEL_W - 200, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, BLACK, 1, cv2.LINE_AA)

    # ── Metric bars ─────────────────────────────────────────────
    pretty = {
        "eyebrow_raise": ("Eyebrow Raise", 0.08),
        "lip_tension": ("Lip Tension", 1.0),
        "head_nod_intensity": ("Head Nod", 1.5),
        "symmetry_delta": ("Symmetry", 0.05),
        "blink_rate": ("Blink Rate /min", 30.0),
    }
    y = banner_h + 25
    bar_w = PANEL_W - 40
    bar_h = 18
    for key, (label, scale) in pretty.items():
        val = features.get(key, 0.0)
        ratio = val / scale
        cv2.putText(panel, f"{label}: {val:.3f}", (15, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1, cv2.LINE_AA)
        draw_bar(panel, 15, y + 5, bar_w, bar_h, ratio, color)
        y += bar_h + 30

    # ── Legend ──────────────────────────────────────────────────
    y += 10
    for lvl, (r, g, b) in COLORS.items():
        cv2.circle(panel, (25, y), 8, (r, g, b), -1)
        cv2.putText(panel, lvl.capitalize(), (42, y + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)
        y += 28

    # ── Instructions ───────────────────────────────────────────
    cv2.putText(panel, "Press 'q' to quit", (15, height - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, GRAY, 1, cv2.LINE_AA)
    return panel


# ── Combine camera feed + panel into one window ─────────────────────
def render_frame(
    frame: LandmarkFrame,
    features: Dict[str, float],
    stress: StressScore,
    num_faces: int = 1,
) -> np.ndarray:
    image = frame.image.copy()
    face_color = FACE_COLORS[frame.face_index % len(FACE_COLORS)]
    draw_landmarks(image, frame.landmarks, face_color=face_color)

    # Thin coloured border around the video
    border_color = COLORS.get(stress.level, WHITE)
    cv2.rectangle(image, (0, 0),
                  (image.shape[1] - 1, image.shape[0] - 1), border_color, 3)

    panel = build_panel(image.shape[0], features, stress, num_faces, frame.face_index)
    combined = np.hstack([image, panel])
    return combined


def render_multi_frame(
    multi_frame: MultiFaceFrame,
    all_features: list,
    all_stress: list,
) -> np.ndarray:
    """Render frame with all detected faces."""
    image = multi_frame.image.copy()
    h, w = image.shape[:2]
    
    # Draw landmarks for all faces with different colors
    for i, face in enumerate(multi_frame.faces):
        face_color = FACE_COLORS[i % len(FACE_COLORS)]
        draw_landmarks(image, face.landmarks, face_color=face_color)
        
        # Draw face label with stress level
        if i < len(all_stress):
            stress = all_stress[i]
            # Find center of face (average of landmarks)
            cx = int(np.mean(face.landmarks[:, 0]) * w)
            cy = int(np.min(face.landmarks[:, 1]) * h) - 15
            label = f"Face {i+1}: {stress.label}"
            cv2.putText(image, label, (cx - 50, cy),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, face_color, 2, cv2.LINE_AA)
    
    # Border based on primary face stress
    if all_stress:
        border_color = COLORS.get(all_stress[0].level, WHITE)
    else:
        border_color = WHITE
    cv2.rectangle(image, (0, 0), (w - 1, h - 1), border_color, 3)
    
    # Build panel for primary face
    if all_features and all_stress:
        panel = build_panel(h, all_features[0], all_stress[0], multi_frame.num_faces, 0)
    else:
        panel = np.full((h, PANEL_W, 3), DARK_BG, dtype=np.uint8)
    
    combined = np.hstack([image, panel])
    return combined


# ── Main loop ───────────────────────────────────────────────────────
def run(camera_index: int, log_path: pathlib.Path, display: bool, verbose: bool, multi_face: bool = False, max_faces: int = 4) -> None:
    # Create extractors for each potential face
    extractors = [FeatureExtractor() for _ in range(max_faces)]
    estimator = StressEstimator()
    fields = [
        "face_index",
        "eyebrow_raise",
        "lip_tension",
        "head_nod_intensity",
        "symmetry_delta",
        "blink_rate",
        "stress_score",
    ]
    dashboard = Dashboard(verbose=verbose)

    with data_logger.DataLogger(log_path, fieldnames=fields) as logger:
        if multi_face:
            # Multi-face mode
            for multi_frame in iter_multi_landmarks_from_camera(camera_index, max_faces=max_faces):
                all_features = []
                all_stress = []
                
                for i, face in enumerate(multi_frame.faces):
                    features = extractors[i].extract(face)
                    stress_score = estimator.predict(features)
                    all_features.append(features)
                    all_stress.append(stress_score)
                    
                    metrics = {"face_index": i, **features, "stress_score": stress_score.score}
                    logger.log(metrics)
                
                # Show primary face in terminal
                if all_features and all_stress:
                    dashboard.render(all_features[0], all_stress[0])
                
                if display and multi_frame.image is not None:
                    canvas = render_multi_frame(multi_frame, all_features, all_stress)
                    cv2.imshow(WINDOW, canvas)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
        else:
            # Single face mode (default)
            for frame in iter_landmarks_from_camera(camera_index, max_faces=1):
                features = extractors[0].extract(frame)
                stress_score = estimator.predict(features)
                metrics = {"face_index": 0, **features, "stress_score": stress_score.score}

                dashboard.render(features, stress_score)
                logger.log(metrics)

                if display and frame.image is not None:
                    canvas = render_frame(frame, features, stress_score)
                    cv2.imshow(WINDOW, canvas)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

    cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Real-time micro-expression stress analyzer"
    )
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument(
        "--log-path",
        type=pathlib.Path,
        default=pathlib.Path("logs/session.csv"),
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Disable OpenCV preview window",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print full metric breakdown to terminal",
    )
    parser.add_argument(
        "--multi-face",
        action="store_true",
        help="Enable multi-face detection mode (up to 4 faces)",
    )
    parser.add_argument(
        "--max-faces",
        type=int,
        default=4,
        help="Maximum number of faces to detect (default: 4)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run(
        camera_index=args.camera_index,
        log_path=args.log_path,
        display=not args.no_display,
        verbose=args.verbose,
        multi_face=args.multi_face,
        max_faces=args.max_faces,
    )


if __name__ == "__main__":
    main()
