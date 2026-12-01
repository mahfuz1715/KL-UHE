import os
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = Path(os.environ.get("KLUHE_ARTIFACT_DIR", APP_DIR / "artifacts"))

IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

CLASS_NAMES = ["KL0", "KL1", "KL2", "KL3", "KL4"]
GATE_CLASS_NAMES = ["KL0", "KL1", "OA (KL2–KL4)"]
SEVERITY_CLASS_NAMES = ["KL2", "KL3", "KL4"]
KL_DESCRIPTIONS = {
    "KL0": "No radiographic features of osteoarthritis",
    "KL1": "Doubtful narrowing, possible osteophytic lipping",
    "KL2": "Definite osteophytes, possible joint-space narrowing",
    "KL3": "Moderate multiple osteophytes, definite narrowing",
    "KL4": "Large osteophytes, marked narrowing, bony deformity",
}

ENSEMBLE_ARCHITECTURES = ["resnet50", "densenet121", "efficientnet_b3"]
SINGLE_ARCHITECTURE = "resnet50"
MODE_ENSEMBLE = "ensemble"
MODE_SINGLE = "single"
MODE_LABELS = {
    MODE_ENSEMBLE: "Full KL-UHE ensemble (3 gate + 3 ordinal models)",
    MODE_SINGLE: "Single ResNet50 gate + ordinal model",
}

CALIBRATION_TEMPERATURE = 1.240386
REFERRAL_THRESHOLD = 0.9398
REFERRAL_COVERAGE_TARGET = 0.80
REFERRAL_REFERENCE = {
    "coverage": 0.7989,
    "error_non_referred": 0.3719,
    "error_referred": 0.6126,
    "test_images": 1656,
    "referred_images": 333,
}

MAX_UPLOAD_MB = 20
MIN_IMAGE_SIDE = 64
SUPPORTED_TYPES = ["png", "jpg", "jpeg", "bmp", "tif", "tiff"]


def gate_checkpoint(arch: str) -> Path:
    return ARTIFACT_DIR / f"gate_{arch}_best.pth"


def ordinal_checkpoint(arch: str) -> Path:
    return ARTIFACT_DIR / f"ordinal_{arch}_best.pth"


def required_files(mode: str):
    archs = ENSEMBLE_ARCHITECTURES if mode == MODE_ENSEMBLE else [SINGLE_ARCHITECTURE]
    files = []
    for arch in archs:
        files += [gate_checkpoint(arch), ordinal_checkpoint(arch)]
    return files
