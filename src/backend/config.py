
import torch
from pathlib import Path


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_ROOT / "models" / "yolo11n-pose.pt"

DATA_PATH = PROJECT_ROOT / "data"

OUTPUT_PATH = PROJECT_ROOT / "outputs" / "backend"

DATA_PATH.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)


# ============================================================
# DEVICE CONFIGURATION
# ============================================================

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


# ============================================================
# VIDEO FILES - ORIGINAL FIVE VIDEOS
# ============================================================

VIDEO_FILES = {
    "walking": DATA_PATH / "test_video_walking.mp4",
    "bending": DATA_PATH / "test_video_bending.mp4",
    "sitting": DATA_PATH / "test_video_sitting.mp4",
    "lying": DATA_PATH / "test_video_lying.mp4",
    "falling": DATA_PATH / "test_video_falling.mp4"
}


# ============================================================
# ADDITIONAL FALLING VIDEO
# ============================================================

NEW_VIDEO_PATH = DATA_PATH / "test_video_falling_2.mp4"


# ============================================================
# MOVEMENT AND SMOOTHING CONFIGURATION
# ============================================================

MOVEMENT_KEYPOINTS = [5, 6, 11, 12, 13, 14, 15, 16]

SMOOTHING_WINDOW = "500ms"

SMOOTHING_COLUMNS = [
    "torso_angle",
    "bbox_aspect_ratio",
    "hip_y",
    "normalized_hip_velocity",
    "keypoint_movement"
]


# ============================================================
# FALL DETECTION THRESHOLDS
# ============================================================

# Posture thresholds
UPRIGHT_ANGLE_THRESHOLD = 30

HORIZONTAL_ANGLE_THRESHOLD = 60

HORIZONTAL_BBOX_RATIO = 1.0


# Potential fall threshold
TRANSITION_TIME_THRESHOLD = 1.0


# Relative inactivity thresholds
HIP_INACTIVITY_THRESHOLD = 0.547

KEYPOINT_INACTIVITY_THRESHOLD = 2.293


# Confirmed fall thresholds
HORIZONTAL_PERSISTENCE_THRESHOLD = 2.0

LOW_MOVEMENT_PROPORTION_THRESHOLD = 0.60

MOVEMENT_OBSERVATION_WINDOW = "1s"


# ============================================================
# OLLAMA CONFIGURATION
# ============================================================

OLLAMA_BASE_URL = "http://172.17.0.2:11434"

OLLAMA_MODEL = "llama3.2:1b"
