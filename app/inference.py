from dataclasses import dataclass, field
from typing import Any, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms

from config import (
    CALIBRATION_TEMPERATURE, CLASS_NAMES, ENSEMBLE_ARCHITECTURES, GATE_CLASS_NAMES,
    IMAGENET_MEAN, IMAGENET_STD, MODE_ENSEMBLE, MODE_SINGLE, REFERRAL_THRESHOLD,
    SINGLE_ARCHITECTURE, gate_checkpoint, ordinal_checkpoint, required_files,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

EVAL_TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


def build_gate(arch: str, num_classes: int = 3) -> nn.Module:
    if arch == "resnet50":
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif arch == "densenet121":
        model = models.densenet121(weights=None)
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    elif arch == "efficientnet_b3":
        model = models.efficientnet_b3(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    else:
        raise ValueError(f"Unknown architecture: {arch}")
    return model


class OrdinalHead(nn.Module):
    def __init__(self, in_features: int):
        super().__init__()
        self.fc = nn.Linear(in_features, 2)

    def forward(self, x):
        return self.fc(x)


class OrdinalNet(nn.Module):
    def __init__(self, arch: str):
        super().__init__()
        if arch == "resnet50":
            backbone = models.resnet50(weights=None)
            in_features = backbone.fc.in_features
            backbone.fc = nn.Identity()
        elif arch == "densenet121":
            backbone = models.densenet121(weights=None)
            in_features = backbone.classifier.in_features
            backbone.classifier = nn.Identity()
        elif arch == "efficientnet_b3":
            backbone = models.efficientnet_b3(weights=None)
            in_features = backbone.classifier[1].in_features
            backbone.classifier = nn.Identity()
        else:
            raise ValueError(f"Unknown architecture: {arch}")
        self.backbone = backbone
        self.ordinal_head = OrdinalHead(in_features)

    def forward(self, x):
        return self.ordinal_head(self.backbone(x))


def _extract_state_dict(checkpoint: Any) -> dict:
    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            value = checkpoint.get(key)
            if isinstance(value, dict):
                checkpoint = value
                break
    if not isinstance(checkpoint, dict):
        raise TypeError("Checkpoint must be a state_dict or a dict containing one.")
    keys = list(checkpoint.keys())
    if keys and all(k.startswith("module.") for k in keys):
        checkpoint = {k[len("module."):]: v for k, v in checkpoint.items()}
    return checkpoint


def _load_state(path) -> dict:
    try:
        raw = torch.load(path, map_location=DEVICE, weights_only=True)
    except TypeError:
        raw = torch.load(path, map_location=DEVICE)
    return _extract_state_dict(raw)


@dataclass
class ModelBundle:
    mode: str
    architectures: List[str]
    gate_models: List[nn.Module]
    ordinal_models: List[nn.Module]
    device: str = field(default_factory=lambda: str(DEVICE))


def missing_files(mode: str):
    return [p for p in required_files(mode) if not p.is_file()]


def available_modes():
    return [m for m in (MODE_ENSEMBLE, MODE_SINGLE) if not missing_files(m)]


def load_bundle(mode: str) -> ModelBundle:
    absent = missing_files(mode)
    if absent:
        raise FileNotFoundError("Missing checkpoint file(s):\n" + "\n".join(str(p) for p in absent))
    archs = ENSEMBLE_ARCHITECTURES if mode == MODE_ENSEMBLE else [SINGLE_ARCHITECTURE]
    gate_models, ordinal_models = [], []
    for arch in archs:
        gate = build_gate(arch)
        gate.load_state_dict(_load_state(gate_checkpoint(arch)), strict=True)
        ordinal = OrdinalNet(arch)
        ordinal.load_state_dict(_load_state(ordinal_checkpoint(arch)), strict=True)
        gate_models.append(gate.to(DEVICE).eval())
        ordinal_models.append(ordinal.to(DEVICE).eval())
    return ModelBundle(mode=mode, architectures=list(archs), gate_models=gate_models, ordinal_models=ordinal_models)


def project_cumulative_probabilities(q1: float, q2: float):
    q1 = float(np.clip(q1, 0.0, 1.0))
    q2 = float(np.clip(q2, 0.0, 1.0))
    if q1 < q2:
        midpoint = (q1 + q2) / 2.0
        q1, q2 = midpoint, midpoint
    probs = np.array([1.0 - q1, q1 - q2, q2], dtype=np.float64)
    probs = np.clip(probs, 0.0, 1.0)
    total = float(probs.sum())
    if total <= 1e-12:
        return np.full(3, 1.0 / 3.0)
    return probs / total


def normalized_entropy(probs: np.ndarray) -> float:
    safe = np.clip(np.asarray(probs, dtype=np.float64), 1e-8, 1.0)
    return float(-np.sum(safe * np.log(safe)) / np.log(len(safe)))


def calibrate_probs(probs: np.ndarray, temperature: float) -> np.ndarray:
    logits = np.log(np.clip(np.asarray(probs, dtype=np.float64), 1e-8, 1.0)) / temperature
    logits -= logits.max()
    exp = np.exp(logits)
    return exp / exp.sum()


def image_to_tensor(model_image) -> torch.Tensor:
    return EVAL_TRANSFORM(model_image).unsqueeze(0).to(DEVICE)


@torch.inference_mode()
def predict(bundle: ModelBundle, tensor: torch.Tensor) -> dict:
    member_gate = [torch.softmax(m(tensor), dim=1)[0].cpu().numpy() for m in bundle.gate_models]
    member_thr = [torch.sigmoid(m(tensor))[0].cpu().numpy() for m in bundle.ordinal_models]
    gate_probs = np.mean(member_gate, axis=0)
    threshold_probs = np.mean(member_thr, axis=0)
    severity_probs = project_cumulative_probabilities(threshold_probs[0], threshold_probs[1])

    five_probs = np.array([
        gate_probs[0],
        gate_probs[1],
        gate_probs[2] * severity_probs[0],
        gate_probs[2] * severity_probs[1],
        gate_probs[2] * severity_probs[2],
    ], dtype=np.float64)
    five_probs /= max(float(five_probs.sum()), 1e-12)

    gate_index = int(np.argmax(gate_probs))
    if gate_index == 0:
        grade_index = 0
    elif gate_index == 1:
        grade_index = 1
    else:
        grade_index = int(threshold_probs[0] > 0.5) + int(threshold_probs[1] > 0.5) + 2

    entropy_raw = normalized_entropy(gate_probs)
    referral_available = bundle.mode == MODE_ENSEMBLE
    entropy_cal: Optional[float] = None
    referred: Optional[bool] = None
    if referral_available:
        entropy_cal = normalized_entropy(calibrate_probs(gate_probs, CALIBRATION_TEMPERATURE))
        referred = bool(entropy_cal > REFERRAL_THRESHOLD)

    return {
        "mode": bundle.mode,
        "architectures": list(bundle.architectures),
        "grade_index": grade_index,
        "grade": CLASS_NAMES[grade_index],
        "gate_index": gate_index,
        "gate_label": GATE_CLASS_NAMES[gate_index],
        "gate_probs": gate_probs,
        "threshold_probs": threshold_probs,
        "severity_probs": severity_probs,
        "five_probs": five_probs,
        "member_gate_probs": member_gate,
        "entropy_raw": entropy_raw,
        "entropy_cal": entropy_cal,
        "referral_available": referral_available,
        "referred": referred,
        "device": str(DEVICE),
    }
