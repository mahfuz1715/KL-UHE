
import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision import models, transforms

from config import ARTIFACT_DIR, IMAGENET_MEAN, IMAGENET_STD

DETECTOR_PATH = ARTIFACT_DIR / "knee_xray_detector.pth"


def prepare_detector_image(image):
    image = image.convert("L")
    image = ImageOps.pad(
        image, (224, 224),
        method=Image.Resampling.BILINEAR,
        color=0
    )
    return image.convert("RGB")


DETECTOR_TRANSFORM = transforms.Compose([
    transforms.Lambda(prepare_detector_image),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


def create_detector(pretrained=False):
    weights = (
        models.ResNet18_Weights.DEFAULT
        if pretrained else None
    )
    model = models.resnet18(weights=weights)
    model.fc = torch.nn.Linear(model.fc.in_features, 2)
    return model


def load_detector():
    if not DETECTOR_PATH.is_file():
        raise FileNotFoundError(
            f"Knee validator checkpoint missing: {DETECTOR_PATH}"
        )

    data = torch.load(
        DETECTOR_PATH,
        map_location="cpu",
        weights_only=True
    )

    class_to_idx = data["class_to_idx"]
    knee_idx = class_to_idx["knee"]
    threshold = float(data["threshold"])

    model = create_detector(pretrained=False)
    model.load_state_dict(data["state_dict"], strict=True)
    model.eval()

    return model, knee_idx, threshold


@torch.inference_mode()
def validate_knee_image(gray, detector):
    model, knee_idx, threshold = detector

    image = Image.fromarray(
        np.asarray(gray, dtype=np.uint8)
    )

    tensor = DETECTOR_TRANSFORM(image).unsqueeze(0)
    logits = model(tensor)
    probability = float(
        torch.softmax(logits, dim=1)[0, knee_idx].item()
    )

    accepted = probability >= threshold

    return accepted, probability, threshold
