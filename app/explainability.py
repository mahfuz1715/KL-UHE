import cv2
import numpy as np
import torch
import torch.nn.functional as F

from config import IMG_SIZE


def compute_gradcam(model, tensor, target_class: int) -> np.ndarray:
    store = {}
    layer = model.layer4[-1]

    def forward_hook(module, inputs, output):
        store["activations"] = output.detach()
        output.register_hook(lambda grad: store.__setitem__("gradients", grad.detach()))

    handle = layer.register_forward_hook(forward_hook)
    try:
        with torch.enable_grad():
            model.zero_grad(set_to_none=True)
            output = model(tensor)
            output[0, int(target_class)].backward()
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)

    weights = store["gradients"].mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * store["activations"]).sum(dim=1, keepdim=True))
    cam = cam.squeeze().cpu().numpy()
    cam = cv2.resize(cam, (IMG_SIZE, IMG_SIZE))
    if cam.max() > 0:
        cam = (cam - cam.min()) / (cam.max() - cam.min())
    return cam


def overlay_heatmap(roi_uint8: np.ndarray, cam: np.ndarray):
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    base = cv2.cvtColor(roi_uint8, cv2.COLOR_GRAY2RGB)
    overlay = cv2.addWeighted(base, 0.5, heat, 0.5, 0)
    return heat, overlay
