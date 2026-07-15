"""
Tight door cropping.

Catalog door images carry white margins plus dimension text / arrows outside
the door body. We threshold away the near-white background, take the largest
connected content region, and crop to it so only the door leaf(s) remain.

Returns a BGRA image (alpha channel) so downstream warping can composite
cleanly. The alpha is derived from the non-white mask, which also drops the
surrounding white paper.
"""
from __future__ import annotations

import cv2
import numpy as np

WHITE_THRESHOLD = 240
MIN_AREA_RATIO = 0.02  # ignore specks / stray dimension text blobs


def _load_bgr(image_path: str) -> np.ndarray:
    img = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read door image: {image_path}")
    return img


def _content_mask(bgr: np.ndarray) -> np.ndarray:
    """Binary mask of non-white pixels (door body vs white paper)."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, WHITE_THRESHOLD, 255, cv2.THRESH_BINARY_INV)
    # Close small gaps (thin outline gridlines) so the door forms one blob.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def _largest_bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    """Bounding box of the largest content contour (the door)."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        # Fallback: bounding box of all non-zero pixels.
        pts = cv2.findNonZero(mask)
        if pts is None:
            h, w = mask.shape[:2]
            return 0, 0, w, h
        return cv2.boundingRect(pts)
    total_area = mask.shape[0] * mask.shape[1]
    best = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(best)
    if (w * h) < (MIN_AREA_RATIO * total_area):
        # Degenerate detection; fall back to full non-white extent.
        pts = cv2.findNonZero(mask)
        if pts is not None:
            x, y, w, h = cv2.boundingRect(pts)
    return x, y, w, h


def crop_door(image_path: str) -> np.ndarray:
    """
    Crop a catalog door image to its tight door body and return BGRA.

    - Dynamic: bounding box comes from image content, no hardcoded pixels.
    - Alpha = non-white mask, removing surrounding paper / dimension text.
    """
    bgr = _load_bgr(image_path)
    mask = _content_mask(bgr)
    x, y, w, h = _largest_bbox(mask)

    door_bgr = bgr[y:y + h, x:x + w]
    door_alpha = mask[y:y + h, x:x + w]

    bgra = cv2.cvtColor(door_bgr, cv2.COLOR_BGR2BGRA)
    bgra[:, :, 3] = door_alpha
    return bgra
