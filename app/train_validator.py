
from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from knee_validator import (
    DETECTOR_PATH,
    DETECTOR_TRANSFORM,
    create_detector
)

torch.manual_seed(42)

train_ds = ImageFolder(
    "knee_data/train",
    transform=DETECTOR_TRANSFORM
)
val_ds = ImageFolder(
    "knee_data/val",
    transform=DETECTOR_TRANSFORM
)

assert train_ds.class_to_idx == val_ds.class_to_idx
assert set(train_ds.class_to_idx) == {"knee", "non_knee"}

knee_idx = train_ds.class_to_idx["knee"]

train_loader = DataLoader(
    train_ds, batch_size=16, shuffle=True, num_workers=0
)
val_loader = DataLoader(
    val_ds, batch_size=16, shuffle=False, num_workers=0
)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model = create_detector(pretrained=True).to(device)
optimizer = torch.optim.AdamW(
    model.parameters(), lr=0.0001, weight_decay=0.0001
)
criterion = nn.CrossEntropyLoss()


@torch.no_grad()
def evaluate():
    model.eval()
    probabilities, labels = [], []

    for images, targets in val_loader:
        output = model(images.to(device))
        prob = torch.softmax(output, dim=1)[:, knee_idx]
        probabilities.extend(prob.cpu().numpy())
        labels.extend(targets.numpy())

    return np.array(probabilities), np.array(labels)


best_score = -1
best_weights = None

for epoch in range(10):
    model.train()
    running_loss = 0.0

    for images, targets in train_loader:
        images = images.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        output = model(images)
        loss = criterion(output, targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    probabilities, labels = evaluate()

    knee_mask = labels == knee_idx
    other_mask = ~knee_mask

    if not knee_mask.any() or not other_mask.any():
        raise ValueError(
            "Validation requires both knee and non_knee images."
        )

    knee_recall = np.mean(
        probabilities[knee_mask] >= 0.5
    )
    other_recall = np.mean(
        probabilities[other_mask] < 0.5
    )
    balanced_accuracy = (knee_recall + other_recall) / 2

    print(
        f"Epoch {epoch + 1}: "
        f"loss={running_loss / len(train_loader):.4f}, "
        f"balanced_acc={balanced_accuracy:.4f}"
    )

    if balanced_accuracy > best_score:
        best_score = balanced_accuracy
        best_weights = deepcopy(model.state_dict())

model.load_state_dict(best_weights)
probabilities, labels = evaluate()

knee_probs = probabilities[labels == knee_idx]
other_probs = probabilities[labels != knee_idx]

# Choose a threshold that retains at least 95% of
# the validation knee images, when possible.
candidates = []

for threshold in np.linspace(0.01, 0.99, 99):
    knee_acceptance = np.mean(knee_probs >= threshold)
    other_rejection = np.mean(other_probs < threshold)

    if knee_acceptance >= 0.95:
        candidates.append(
            (other_rejection, threshold, knee_acceptance)
        )

if not candidates:
    raise RuntimeError(
        "Unable to meet the knee acceptance target. "
        "Improve the data/model before deployment."
    )

other_rejection, threshold, knee_acceptance = max(
    candidates, key=lambda x: (x[0], x[1])
)

print(f"Knee acceptance: {knee_acceptance:.3f}")
print(f"Non-knee rejection: {other_rejection:.3f}")
print(f"Selected threshold: {threshold:.3f}")

if other_rejection < 0.90:
    raise RuntimeError(
        "Non-knee validation rejection is below 90%. "
        "Improve the detector before deployment."
    )

DETECTOR_PATH.parent.mkdir(parents=True, exist_ok=True)

torch.save({
    "state_dict": {
        k: v.cpu() for k, v in best_weights.items()
    },
    "class_to_idx": train_ds.class_to_idx,
    "threshold": float(threshold),
}, DETECTOR_PATH)

print(f"Saved detector: {DETECTOR_PATH}")
