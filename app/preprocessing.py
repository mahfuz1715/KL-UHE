import math
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from config import IMG_SIZE, MIN_IMAGE_SIDE


COLOR_SATURATION_MIN = 35
COLOR_VALUE_MIN = 40
MAX_COLORED_FRACTION = 0.05
MIN_GRAY_STD = 8.0


class ImageReadError(ValueError):
    pass


class NotRadiographError(ImageReadError):
    pass


@dataclass
class PreprocessResult:
    gray: np.ndarray
    roi: np.ndarray
    model_image: Image.Image
    roi_method: str


def decode_grayscale(file_bytes: bytes) -> np.ndarray:
    if not file_bytes:
        raise ImageReadError("The uploaded file is empty.")
    try:
        gray = cv2.imdecode(np.frombuffer(file_bytes, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    except cv2.error:
        gray = None
    if gray is None or gray.size == 0:
        raise ImageReadError("This file is not a readable image. Please upload a PNG, JPEG, BMP or TIFF radiograph.")
    if min(gray.shape) < MIN_IMAGE_SIDE:
        raise ImageReadError(f"The image is too small ({gray.shape[1]}×{gray.shape[0]} px).")
    return gray


def check_radiograph_like(file_bytes: bytes, gray: np.ndarray) -> None:
    colour = cv2.imdecode(np.frombuffer(file_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if colour is not None and colour.ndim == 3:
        hsv = cv2.cvtColor(colour, cv2.COLOR_BGR2HSV)
        coloured = (hsv[..., 1] > COLOR_SATURATION_MIN) & (hsv[..., 2] > COLOR_VALUE_MIN)
        if float(coloured.mean()) > MAX_COLORED_FRACTION:
            raise NotRadiographError(
                "This looks like a colour photograph, not a knee radiograph. "
                "Please upload a grayscale knee X-ray image."
            )
    if float(gray.std()) < MIN_GRAY_STD:
        raise NotRadiographError(
            "This image is almost uniform and contains no usable radiographic content. "
            "Please upload a knee X-ray image."
        )


def apply_clahe(gray_img: np.ndarray) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray_img)


def crop_knee_roi_using_canny(clahe_img: np.ndarray):
    h, w = clahe_img.shape
    blurred = cv2.GaussianBlur(clahe_img, (5, 5), 0)
    edges = cv2.Canny(blurred, threshold1=30, threshold2=100)
    mask = np.zeros_like(edges)
    mask[int(h * 0.30):int(h * 0.80), :] = 255
    edges_masked = cv2.bitwise_and(edges, mask)
    contours, _ = cv2.findContours(edges_masked, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = (h * w) * 0.005
    max_area = (h * w) * 0.70
    valid_contours = [c for c in contours if min_area < cv2.contourArea(c) < max_area]

    def center_crop(img, crop_ratio=0.55):
        ih, iw = img.shape
        ch = int(ih * crop_ratio)
        cw = int(iw * crop_ratio)
        y1 = max(0, (ih - ch) // 2 - int(ih * 0.05))
        x1 = (iw - cw) // 2
        return cv2.resize(img[y1:y1 + ch, x1:x1 + cw], (IMG_SIZE, IMG_SIZE))

    if not valid_contours:
        return center_crop(clahe_img), "Centre-crop fallback (no valid contour found)"

    img_cx, img_cy = w / 2, h * 0.50
    best_contour, best_dist = None, float("inf")
    for c in valid_contours:
        x, y, bw, bh = cv2.boundingRect(c)
        dist = math.sqrt((x + bw / 2 - img_cx) ** 2 + (y + bh / 2 - img_cy) ** 2)
        if dist < best_dist:
            best_dist, best_contour = dist, c

    x, y, bw, bh = cv2.boundingRect(best_contour)
    side = max(bw, bh)
    padding = int(side * 0.25)
    cx, cy = x + bw // 2, y + bh // 2
    half = side // 2 + padding
    x1, y1 = max(0, cx - half), max(0, cy - half)
    x2, y2 = min(w, cx + half), min(h, cy + half)
    crop = clahe_img[y1:y2, x1:x2]
    if crop.shape[0] < 50 or crop.shape[1] < 50:
        return center_crop(clahe_img), "Centre-crop fallback (contour crop too small)"
    return cv2.resize(crop, (IMG_SIZE, IMG_SIZE)), "Canny contour ROI"


def to_model_image(roi: np.ndarray) -> Image.Image:
    normalized = roi.astype(np.float32) / 255.0
    three_channel = np.stack([normalized, normalized, normalized], axis=-1)
    return Image.fromarray((three_channel * 255).astype(np.uint8))


def preprocess_bytes(file_bytes: bytes) -> PreprocessResult:
    gray = decode_grayscale(file_bytes)
    check_radiograph_like(file_bytes, gray)
    enhanced = apply_clahe(gray)
    roi, method = crop_knee_roi_using_canny(enhanced)
    return PreprocessResult(gray=gray, roi=roi, model_image=to_model_image(roi), roi_method=method)
